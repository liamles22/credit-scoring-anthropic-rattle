#!/usr/bin/env python3
"""Convert a binary LightGBM or CatBoost model to the Rattle tree CSV format."""
import argparse
import csv
import json
import math
import re
import struct
import tempfile
from pathlib import Path


def finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Non-finite model value")
    return value


def f32(value):
    return struct.unpack("<f", struct.pack("<f", finite(value)))[0]


def signed32(value):
    value = int(value) & 0xFFFFFFFF
    return value - 0x100000000 if value >= 0x80000000 else value


class Model:
    def __init__(self, name, multiplier=1.0, bias=0.0, sigmoid=1.0):
        self.header = ["credit-tree-v1", name, finite(multiplier), finite(bias), finite(sigmoid)]
        self.features = []
        self.feature_ids = {}
        self.ctrs = []
        self.rules = []
        self.rule_ids = {}
        self.trees = []

    def feature(self, name, kind, *params):
        if not name:
            raise ValueError("Require model feature names from the audited input schema")
        definition = (kind, *params)
        if name in self.feature_ids:
            index, previous = self.feature_ids[name]
            if previous != definition:
                raise ValueError(f"Inconsistent representation of feature {name}")
            return index
        index = len(self.features)
        self.feature_ids[name] = (index, definition)
        self.features.append(["feature", index, name, *definition])
        return index

    def rule(self, *args):
        if args not in self.rule_ids:
            self.rule_ids[args] = len(self.rules)
            self.rules.append(["rule", len(self.rules), *args])
        return self.rule_ids[args]

    def tree(self, root, decode):
        nodes = []

        def visit(item):
            i = len(nodes)
            nodes.append(None)
            leaf, payload = decode(item)
            if leaf:
                nodes[i] = ("leaf", i, finite(payload))
            else:
                rule, left, right = payload
                l = visit(left)
                r = visit(right)
                nodes[i] = ("node", i, rule, l, r)
            return i

        visit(root)
        self.trees.append(nodes)

    def write(self, output):
        if not self.trees:
            raise ValueError("Empty model")
        with output.open("x", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(self.header)
            writer.writerows(self.features)
            for records in self.ctrs:
                writer.writerows(records)
            writer.writerows(self.rules)
            for i, nodes in enumerate(self.trees):
                writer.writerow(["tree", i])
                for kind, node, *payload in nodes:
                    writer.writerow([kind, i, node, *payload])


def boolean(value):
    if not isinstance(value, bool):
        raise ValueError("Invalid boolean model field")
    return str(value).lower()


def convert_lightgbm(doc, name, levels):
    if doc.get("num_class") != 1 or doc.get("num_tree_per_iteration") != 1:
        raise ValueError("Only binary LightGBM classifiers are supported")
    objective = re.fullmatch(r"binary(?: sigmoid:([0-9.eE+\-]+))?", doc.get("objective", ""))
    if not objective or doc.get("average_output"):
        raise ValueError("Only ordinary binary LightGBM boosting is supported")
    model = Model(name, sigmoid=float(objective[1] or "1"))
    names = doc["feature_names"]

    def decode(node):
        if "leaf_value" in node:
            if node.get("leaf_features") or node.get("leaf_coeff"):
                raise ValueError("LightGBM linear leaves are unsupported")
            return True, node["leaf_value"]
        feature = names[node["split_feature"]]
        decision = node["decision_type"]
        if decision == "<=":
            index = model.feature(feature, "number")
            rule = model.rule("lgb_num", index, finite(node["threshold"]),
                              node["missing_type"], boolean(node["default_left"]))
        elif decision == "==":
            if feature in levels:
                values = levels[feature]
                if not values or len(set(values)) != len(values):
                    raise ValueError(f"Invalid levels for {feature}")
                index = model.feature(feature, "lgblevels", *values)
            else:
                # The input CSV must use the original integer category codes.
                index = model.feature(feature, "lgbcode")
            codes = tuple(int(code) for code in str(node["threshold"]).split("||"))
            if any(not 0 <= code <= 2**31 - 1 for code in codes):
                raise ValueError("Invalid LightGBM categorical split")
            rule = model.rule("lgb_cat", index, *codes)
        else:
            raise ValueError(f"Unsupported LightGBM split: {decision}")
        return False, (rule, node["left_child"], node["right_child"])

    for tree in doc["tree_info"]:
        model.tree(tree["tree_structure"], decode)
    return model


def convert_catboost(doc, name, missing_category):
    info = doc["features_info"]
    params = doc.get("model_info", {}).get("params", {})
    if isinstance(params, str):
        params = json.loads(params)
    loss = params.get("loss_function", {}).get("type")
    if loss not in ("Logloss", "CrossEntropy"):
        raise ValueError("Only binary CatBoost Logloss/CrossEntropy models are supported")
    class_params = doc.get("model_info", {}).get("class_params", {})
    if isinstance(class_params, str):
        class_params = json.loads(class_params)
    labels = class_params.get("class_names")
    if labels is not None and labels not in ([0, 1], ["0", "1"], ["non_default", "default"]):
        raise ValueError("Expected the positive class to represent default (1)")
    scale, bias = doc["scale_and_bias"]
    if len(bias) != 1:
        raise ValueError("Only one-dimensional CatBoost binary models are supported")
    model = Model(name, multiplier=scale, bias=bias[0])
    floats = {f["feature_index"]: f for f in info.get("float_features", [])}
    cats = {f["feature_index"]: f for f in info.get("categorical_features", [])}
    if info.get("text_features") or info.get("embedding_features"):
        raise ValueError("Text and embedding CatBoost features are unsupported")
    ctrs = info.get("ctrs", [])
    # CatBoost split_index addresses this ordered binarized feature list.
    splits = []
    for i, feature in floats.items():
        splits.extend(("FloatFeature", i, f32(border)) for border in feature["borders"])
    for i, feature in cats.items():
        splits.extend(("OneHotFeature", i, signed32(value)) for value in feature.get("values", []))
    for i, ctr in enumerate(ctrs):
        splits.extend(("OnlineCtr", i, f32(border)) for border in ctr["borders"])

    def float_feature(i):
        feature = floats[i]
        treatment = feature["nan_value_treatment"]
        if treatment not in ("AsIs", "AsFalse", "AsTrue"):
            raise ValueError(f"Unsupported CatBoost NaN treatment: {treatment}")
        return model.feature(feature.get("feature_id") or feature.get("feature_name"), "number"), boolean(treatment == "AsTrue")

    def cat_feature(i):
        feature = cats[i]
        return model.feature(feature.get("feature_id") or feature.get("feature_name"), "cathash", missing_category)

    ctr_ids = {}

    def add_ctr(i):
        if i in ctr_ids:
            return ctr_ids[i]
        ctr = ctrs[i]
        idx = len(model.ctrs)
        ctr_ids[i] = idx
        prior_num, prior_den = f32(ctr["prior_numerator"]), f32(ctr["prior_denomerator"])
        shift, scale = f32(ctr["shift"]), f32(ctr["scale"])
        if prior_den <= 0:
            raise ValueError("CTR prior denominator must be positive")

        def calculate(count, total):
            numerator = f32(f32(count) + prior_num)
            denominator = f32(f32(total) + prior_den)
            return f32(f32(f32(numerator / denominator) + shift) * scale)

        records = [["ctr", idx, calculate(0, 0)]]
        for element in ctr["elements"]:
            kind = element["combination_element"]
            if kind == "cat_feature_value":
                records.append(["projection", idx, "category", cat_feature(element["cat_feature_index"])])
            elif kind == "float_feature":
                feature, nan_true = float_feature(element["float_feature_index"])
                records.append(["projection", idx, "float", feature, f32(element["border"]), nan_true])
            elif kind == "cat_feature_exact_value":
                records.append(["projection", idx, "onehot", cat_feature(element["cat_feature_index"]),
                                signed32(element["value"])])
            else:
                raise ValueError(f"Unsupported CatBoost CTR projection: {kind}")

        table = doc["ctr_data"][ctr["identifier"]]
        stride = table["hash_stride"]
        values = table["hash_map"]
        if stride < 2 or len(values) % stride:
            raise ValueError("Malformed CatBoost CTR table")
        buckets = {}
        for n in range(0, len(values), stride):
            key = int(values[n])
            counts = values[n + 1:n + stride]
            kind = ctr["ctr_type"]
            target = ctr["target_border_idx"]
            if kind in ("BinarizedTargetMeanValue", "FloatTargetMeanValue") and len(counts) == 2:
                count, total = counts
            elif kind in ("Counter", "FeatureFreq") and len(counts) == 1:
                count, total = counts[0], table["counter_denominator"]
            elif kind == "Buckets":
                count, total = counts[target], sum(counts)
            elif kind == "Borders":
                count, total = sum(counts[target + 1:]), sum(counts)
            else:
                raise ValueError(f"Unsupported CatBoost CTR type: {kind}")
            value = calculate(count, total)
            if not 0 <= key < 2**64 or (key in buckets and buckets[key] != value):
                raise ValueError("Invalid or duplicate CTR table key")
            buckets[key] = value
        records.extend(["ctr_value", idx, key, value] for key, value in sorted(buckets.items()))
        model.ctrs.append(records)
        return idx

    def split_rule(split):
        try:
            kind, i, value = splits[split["split_index"]]
        except IndexError as exc:
            raise ValueError("CatBoost split index is out of bounds") from exc
        if kind != split["split_type"]:
            raise ValueError("CatBoost binarized split type mismatch")
        if kind == "FloatFeature":
            if i != split["float_feature_index"] or value != f32(split["border"]):
                raise ValueError("CatBoost float split metadata mismatch")
            feature, nan_true = float_feature(i)
            return model.rule("cat_num", feature, value, nan_true)
        if kind == "OneHotFeature":
            if i != split["cat_feature_index"] or value != signed32(split["value"]):
                raise ValueError("CatBoost one-hot split metadata mismatch")
            return model.rule("cat_onehot", cat_feature(i), value)
        if kind == "OnlineCtr":
            if value != f32(split["border"]) or ctrs[i]["target_border_idx"] != split["ctr_target_border_idx"]:
                raise ValueError("CatBoost CTR split metadata mismatch")
            return model.rule("ctr", add_ctr(i), value)
        raise ValueError(f"Unsupported CatBoost split: {kind}")

    if "oblivious_trees" in doc:
        for tree in doc["oblivious_trees"]:
            rules = [split_rule(s) for s in tree["splits"] or []]
            values = tree["leaf_values"]
            if len(values) != 1 << len(rules):
                raise ValueError("Invalid CatBoost symmetric tree leaf count")

            def decode(item):
                level, leaf = item
                if level == len(rules):
                    return True, values[leaf]
                return False, (rules[level], (level + 1, leaf), (level + 1, leaf | (1 << level)))

            model.tree((0, 0), decode)
    elif "trees" in doc:
        def decode(node):
            if "value" in node:
                return True, node["value"]
            return False, (split_rule(node["split"]), node["left"], node["right"])
        for tree in doc["trees"]:
            model.tree(tree, decode)
    else:
        raise ValueError("CatBoost tree list is missing")
    return model


def load_json(engine, path):
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if engine == "lightgbm":
        import lightgbm
        return lightgbm.Booster(model_file=str(path)).dump_model()
    import catboost
    model = catboost.CatBoostClassifier()
    model.load_model(str(path))
    with tempfile.TemporaryDirectory() as directory:
        exported = Path(directory) / "model.json"
        model.save_model(str(exported), format="json")
        return json.loads(exported.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("lightgbm", "catboost"))
    parser.add_argument("input", type=Path, help="Model JSON or original .txt/.cbm")
    parser.add_argument("output", type=Path)
    parser.add_argument("--name", help="Model name in score CSV")
    parser.add_argument("--levels", type=Path, help="JSON dictionary of train-time LightGBM category levels")
    parser.add_argument("--cat-missing", default="(Missing)", help="Original CatBoost missing category token")
    args = parser.parse_args()
    doc = load_json(args.engine, args.input)
    name = args.name or args.input.stem
    if args.engine == "lightgbm":
        levels = json.loads(args.levels.read_text(encoding="utf-8")) if args.levels else {}
        model = convert_lightgbm(doc, name, levels)
    else:
        model = convert_catboost(doc, name, args.cat_missing)
    model.write(args.output)
    print(f"Exported {name}: {len(model.trees)} trees, {len(model.features)} used features, {len(model.ctrs)} CTRs")


if __name__ == "__main__":
    main()
