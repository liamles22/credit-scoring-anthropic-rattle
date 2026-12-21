// Portable binary GBDT inference. Exporter translates engine-specific models
// into an audited, forward-indexed tree format.
use crate::{cat_hash, csv, data::{self, Dataset}};
use credit_policy::{approve, bounded_pd, risk_band, tree_child};
use std::fs;
use std::io::Write;

enum FeatureKind {
    Number,
    LgbCode,
    LgbLevels(Vec<String>),
    CatHash(String),
}
struct Feature { name: String, kind: FeatureKind }
struct Value { number: Option<f64>, category: Option<i32> }

impl Feature {
    fn encode(&self, input: &str) -> Result<Value, String> {
        let missing = data::missing(input);
        match &self.kind {
            FeatureKind::Number => {
                let number = if missing { None } else {
                    Some(data::numeric(input).ok_or_else(|| format!("Invalid numeric input for {}", self.name))?)
                };
                Ok(Value { number, category: None })
            }
            FeatureKind::LgbCode => {
                let category = if missing { None } else {
                    let n = data::numeric(input).ok_or_else(|| format!("Invalid categorical code for {}", self.name))?;
                    if n < i32::MIN as f64 || n > i32::MAX as f64 {
                        return Err(format!("Categorical code out of range for {}", self.name));
                    }
                    Some(n as i32)
                };
                Ok(Value { number: None, category })
            }
            FeatureKind::LgbLevels(levels) => Ok(Value { number: None,
                category: if missing { None } else { levels.iter().position(|v| v == input).map(|i| i as i32) } }),
            FeatureKind::CatHash(missing_value) => Ok(Value { number: None,
                category: Some(cat_hash::cat_hash(if missing { missing_value } else { input })) }),
        }
    }
}

enum Missing { None, Nan, Zero }
enum Rule {
    LgbNumber { feature: usize, threshold: f64, missing: Missing, default_left: bool },
    LgbCategory { feature: usize, codes: Vec<i32> },
    CatNumber { feature: usize, border: f64, nan_true: bool },
    CatOneHot { feature: usize, hash: i32 },
    Ctr { ctr: usize, border: f64 },
}

fn cat_greater(number: Option<f64>, border: f64, nan_true: bool) -> bool {
    match number {
        Some(number) => (number as f32) > (border as f32),
        None => nan_true,
    }
}

impl Rule {
    fn left(&self, values: &[Value], ctr_values: &[f64]) -> bool {
        match self {
            Rule::LgbNumber { feature, threshold, missing, default_left } => {
                let number = values[*feature].number;
                match missing {
                    Missing::Nan if number.is_none() => *default_left,
                    Missing::Zero if number.unwrap_or(0.0).abs() <= 1e-35_f32 as f64 => *default_left,
                    _ => number.unwrap_or(0.0) <= *threshold,
                }
            }
            Rule::LgbCategory { feature, codes } => values[*feature].category
                .map(|code| code >= 0 && codes.contains(&code)).unwrap_or(false),
            Rule::CatNumber { feature, border, nan_true } => !cat_greater(values[*feature].number, *border, *nan_true),
            Rule::CatOneHot { feature, hash } => values[*feature].category != Some(*hash),
            Rule::Ctr { ctr, border } => (ctr_values[*ctr] as f32) <= (*border as f32),
        }
    }
}

enum Projection {
    Category(usize),
    Float { feature: usize, border: f64, nan_true: bool },
    OneHot { feature: usize, hash: i32 },
}
struct Ctr { default_value: f64, projection: Vec<Projection>, buckets: Vec<(u64, f64)> }

impl Ctr {
    fn value(&self, values: &[Value]) -> f64 {
        let mut hash = 0;
        for element in &self.projection {
            let item = match element {
                // CatBoost sign-extends the signed 32-bit hash before combining.
                Projection::Category(feature) => values[*feature].category.unwrap_or(0) as i64 as u64,
                Projection::Float { feature, border, nan_true } => cat_greater(values[*feature].number, *border, *nan_true) as u64,
                Projection::OneHot { feature, hash } => (values[*feature].category == Some(*hash)) as u64,
            };
            hash = cat_hash::projection_hash(hash, item);
        }
        let mut lo = 0;
        let mut hi = self.buckets.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.buckets[mid].0 < hash { lo = mid + 1; } else { hi = mid; }
        }
        if lo < self.buckets.len() && self.buckets[lo].0 == hash {
            self.buckets[lo].1
        } else { self.default_value }
    }
}

enum Node { Leaf(f64), Split { rule: usize, left: u32, right: u32 } }
struct Tree { nodes: Vec<Node> }

impl Tree {
    fn validate(&self) -> Result<(), String> {
        if self.nodes.is_empty() || self.nodes.len() >= u32::MAX as usize {
            return Err("Invalid tree size".to_string());
        }
        let mut incoming = vec![0_u32; self.nodes.len()];
        let count = self.nodes.len() as u32;
        for (i, node) in self.nodes.iter().enumerate() {
            if let Node::Split { left, right, .. } = node {
                for &child in [left, right] {
                    if tree_child(i as u32, child, child, count, true) == count {
                        return Err("Tree edge must point forward to an existing node".to_string());
                    }
                    incoming[child as usize] += 1;
                    if incoming[child as usize] != 1 {
                        return Err("Repeated tree child".to_string());
                    }
                }
            }
        }
        if incoming[1..].iter().any(|&v| v != 1) { return Err("Unreachable tree node".to_string()); }
        Ok(())
    }

    fn predict(&self, rules: &[Rule], values: &[Value], ctr_values: &[f64]) -> Result<f64, String> {
        let count = self.nodes.len() as u32;
        let mut cursor = 0;
        // A successful step strictly increases the index and stays below count.
        for _ in 0..count {
            match &self.nodes[cursor as usize] {
                Node::Leaf(value) => return Ok(*value),
                Node::Split { rule, left, right } => {
                    let go_left = rules[*rule].left(values, ctr_values);
                    cursor = tree_child(cursor, *left, *right, count, go_left);
                    if cursor == count { return Err("Invalid tree traversal".to_string()); }
                }
            }
        }
        Err("Tree traversal did not reach a leaf".to_string())
    }
}

struct Forest {
    name: String,
    multiplier: f64,
    bias: f64,
    sigmoid: f64,
    features: Vec<Feature>,
    ctrs: Vec<Ctr>,
    rules: Vec<Rule>,
    trees: Vec<Tree>,
}

fn finite(s: &str) -> Result<f64, String> {
    let v = s.parse::<f64>().map_err(|_| "Invalid numeric model value".to_string())?;
    if v.is_finite() { Ok(v) } else { Err("Non-finite model value".to_string()) }
}
fn index(s: &str) -> Result<usize, String> { s.parse::<usize>().map_err(|_| "Invalid model index".to_string()) }
fn signed(s: &str) -> Result<i32, String> { s.parse::<i32>().map_err(|_| "Invalid signed categorical hash".to_string()) }
fn flag(s: &str) -> Result<bool, String> {
    s.parse::<bool>().map_err(|_| "Invalid model boolean".to_string())
}
fn feature_index(features: &[Feature], s: &str, kind: &str) -> Result<usize, String> {
    let i = index(s)?;
    let f = features.get(i).ok_or_else(|| "Feature index out of bounds".to_string())?;
    let valid = match (&f.kind, kind) {
        (FeatureKind::Number, "number") | (FeatureKind::LgbCode, "lgbcat") |
        (FeatureKind::LgbLevels(_), "lgbcat") | (FeatureKind::CatHash(_), "cat") => true,
        _ => false,
    };
    if valid { Ok(i) } else { Err("Split feature type mismatch".to_string()) }
}

impl Forest {
    fn load(path: &str) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("Cannot read tree model: {e}"))?;
        let rows = csv::parse(&text)?;
        let head = rows.first().ok_or_else(|| "Empty tree model".to_string())?;
        if head.len() != 5 || head[0] != "credit-tree-v1" || head[1].is_empty() {
            return Err("Unsupported tree model format".to_string());
        }
        let mut forest = Self { name: head[1].clone(), multiplier: finite(&head[2])?, bias: finite(&head[3])?,
            sigmoid: finite(&head[4])?, features: Vec::new(), ctrs: Vec::new(), rules: Vec::new(), trees: Vec::new() };
        if forest.sigmoid <= 0.0 { return Err("Invalid sigmoid scale".to_string()); }
        for row in &rows[1..] {
            match row.first().map(String::as_str) {
                Some("feature") if row.len() >= 4 && forest.ctrs.is_empty() && forest.rules.is_empty() && forest.trees.is_empty() => {
                    if index(&row[1])? != forest.features.len() || !data::FEATURES.contains(&row[2].as_str()) ||
                        forest.features.iter().any(|f| f.name == row[2]) {
                        return Err("Invalid, duplicate or unapproved model feature".to_string());
                    }
                    let kind = match row[3].as_str() {
                        "number" if row.len() == 4 => FeatureKind::Number,
                        "lgbcode" if row.len() == 4 => FeatureKind::LgbCode,
                        "lgblevels" if row.len() >= 5 => FeatureKind::LgbLevels(row[4..].to_vec()),
                        "cathash" if row.len() == 5 => FeatureKind::CatHash(row[4].clone()),
                        _ => return Err("Invalid feature representation".to_string()),
                    };
                    forest.features.push(Feature { name: row[2].clone(), kind });
                }
                Some("ctr") if row.len() == 3 && forest.rules.is_empty() && forest.trees.is_empty() => {
                    if index(&row[1])? != forest.ctrs.len() { return Err("Invalid CTR index".to_string()); }
                    forest.ctrs.push(Ctr { default_value: finite(&row[2])?, projection: Vec::new(), buckets: Vec::new() });
                }
                Some("projection") if row.len() >= 4 && forest.rules.is_empty() && forest.trees.is_empty() => {
                    let projection = match row[2].as_str() {
                        "category" if row.len() == 4 => Projection::Category(feature_index(&forest.features, &row[3], "cat")?),
                        "float" if row.len() == 6 => Projection::Float { feature: feature_index(&forest.features, &row[3], "number")?,
                            border: finite(&row[4])?, nan_true: flag(&row[5])? },
                        "onehot" if row.len() == 5 => Projection::OneHot { feature: feature_index(&forest.features, &row[3], "cat")?,
                            hash: signed(&row[4])? },
                        _ => return Err("Unsupported CTR projection".to_string()),
                    };
                    let ctr = forest.ctrs.get_mut(index(&row[1])?).ok_or_else(|| "Invalid CTR reference".to_string())?;
                    ctr.projection.push(projection);
                }
                Some("ctr_value") if row.len() == 4 && forest.rules.is_empty() && forest.trees.is_empty() => {
                    let ctr = forest.ctrs.get_mut(index(&row[1])?).ok_or_else(|| "Invalid CTR reference".to_string())?;
                    let hash = row[2].parse::<u64>().map_err(|_| "Invalid CTR hash".to_string())?;
                    if ctr.buckets.last().map(|b| b.0 >= hash).unwrap_or(false) {
                        return Err("CTR buckets must have unique increasing hashes".to_string());
                    }
                    ctr.buckets.push((hash, finite(&row[3])?));
                }
                Some("rule") if row.len() >= 5 && forest.trees.is_empty() => {
                    if index(&row[1])? != forest.rules.len() { return Err("Invalid rule index".to_string()); }
                    let rule = match row[2].as_str() {
                        "lgb_num" if row.len() == 7 => Rule::LgbNumber { feature: feature_index(&forest.features, &row[3], "number")?,
                            threshold: finite(&row[4])?, missing: match row[5].as_str() {
                                "None" => Missing::None, "NaN" => Missing::Nan, "Zero" => Missing::Zero,
                                _ => return Err("Unknown LightGBM missing mode".to_string()),
                            }, default_left: flag(&row[6])? },
                        "lgb_cat" => Rule::LgbCategory { feature: feature_index(&forest.features, &row[3], "lgbcat")?,
                            codes: row[4..].iter().map(|v| signed(v)).collect::<Result<Vec<i32>, String>>()? },
                        "cat_num" if row.len() == 6 => Rule::CatNumber { feature: feature_index(&forest.features, &row[3], "number")?,
                            border: finite(&row[4])?, nan_true: flag(&row[5])? },
                        "cat_onehot" if row.len() == 5 => Rule::CatOneHot { feature: feature_index(&forest.features, &row[3], "cat")?,
                            hash: signed(&row[4])? },
                        "ctr" if row.len() == 5 => {
                            let ctr = index(&row[3])?;
                            if ctr >= forest.ctrs.len() { return Err("CTR index out of bounds".to_string()); }
                            Rule::Ctr { ctr, border: finite(&row[4])? }
                        }
                        _ => return Err("Unknown tree split rule".to_string()),
                    };
                    forest.rules.push(rule);
                }
                Some("tree") if row.len() == 2 => {
                    if index(&row[1])? != forest.trees.len() { return Err("Invalid tree index".to_string()); }
                    forest.trees.push(Tree { nodes: Vec::new() });
                }
                Some("leaf") | Some("node") => {
                    if row.len() < 4 { return Err("Malformed tree node".to_string()); }
                    let tree_index = index(&row[1])?;
                    if forest.trees.len().checked_sub(1) != Some(tree_index) { return Err("Nodes must follow their tree header".to_string()); }
                    let tree = forest.trees.get_mut(tree_index).ok_or_else(|| "Missing tree header".to_string())?;
                    if index(&row[2])? != tree.nodes.len() { return Err("Invalid node index".to_string()); }
                    let node = if row[0] == "leaf" && row.len() == 4 { Node::Leaf(finite(&row[3])?) }
                    else if row[0] == "node" && row.len() == 6 {
                        let rule = index(&row[3])?;
                        if rule >= forest.rules.len() { return Err("Rule index out of bounds".to_string()); }
                        Node::Split { rule, left: row[4].parse().map_err(|_| "Invalid child index".to_string())?,
                            right: row[5].parse().map_err(|_| "Invalid child index".to_string())? }
                    } else { return Err("Malformed tree node".to_string()); };
                    tree.nodes.push(node);
                }
                _ => return Err("Unexpected model record".to_string()),
            }
        }
        if forest.trees.is_empty() || forest.ctrs.iter().any(|c| c.projection.is_empty()) {
            return Err("Empty forest or CTR projection".to_string());
        }
        for tree in &forest.trees { tree.validate()?; }
        Ok(forest)
    }

    fn predictions(&self, input: &Dataset) -> Result<Vec<(f64, f64)>, String> {
        let mut columns = Vec::new();
        for feature in &self.features {
            columns.push(input.index(&feature.name).ok_or_else(|| format!("Missing required feature: {}", feature.name))?);
        }
        let mut predictions = Vec::new();
        for row in &input.rows {
            let mut values = Vec::new();
            for (feature, column) in self.features.iter().zip(&columns) { values.push(feature.encode(&row[*column])?); }
            let ctrs: Vec<f64> = self.ctrs.iter().map(|ctr| ctr.value(&values)).collect();
            let mut sum = 0.0;
            for tree in &self.trees { sum += tree.predict(&self.rules, &values, &ctrs)?; }
            let margin = sum * self.multiplier + self.bias;
            let logit = margin * self.sigmoid;
            if !logit.is_finite() { return Err("Non-finite model margin".to_string()); }
            let pd = if logit >= 0.0 { 1.0 / (1.0 + (-logit).exp()) }
                else { let exp = logit.exp(); exp / (1.0 + exp) };
            predictions.push((margin, pd));
        }
        Ok(predictions)
    }

    fn score(&self, input: &Dataset, cutoff: u32) -> Result<String, String> {
        let predictions = self.predictions(input)?;
        let mut output = String::from("row,model,raw_margin,pd,pd_bps,score,risk_band,approved\n");
        for (i, (margin, pd)) in predictions.into_iter().enumerate() {
            let bps = bounded_pd((pd * 10000.0).round() as u32);
            let logit = margin * self.sigmoid;
            let score = 600.0 - 20.0 / 2.0_f64.ln() * (50.0_f64.ln() + logit);
            output.push_str(&csv::line(&[(i + 1).to_string(), self.name.clone(), margin.to_string(),
                pd.to_string(), bps.to_string(), score.to_string(), risk_band(bps).to_string(), approve(bps, cutoff).to_string()]));
        }
        Ok(output)
    }
}

pub fn score_file(model: &str, input: &str, output: &str, cutoff: &str) -> Result<(), String> {
    let cutoff = cutoff.parse::<u32>().map_err(|_| "Invalid PD cutoff".to_string())?;
    if cutoff > 10000 { return Err("PD cutoff must be 0..10000".to_string()); }
    let forest = Forest::load(model)?;
    let data = data::load(input, false)?;
    let predictions = forest.score(&data, cutoff)?;
    let mut file = fs::OpenOptions::new().write(true).create_new(true).open(output)
        .map_err(|e| format!("Cannot create tree score CSV: {e}"))?;
    file.write_all(predictions.as_bytes()).map_err(|e| format!("Cannot write tree predictions: {e}"))
}

pub fn validate_file(model: &str, train: &str, test: &str, oot: &str, output: &str) -> Result<(), String> {
    let forest = Forest::load(model)?;
    let train = data::load(train, true)?;
    let test = data::load(test, true)?;
    let oot = data::load(oot, true)?;
    data::validate_splits(&train, &test, &oot)?;
    let mut reports = crate::validation::Reports::new();
    for (name, sample) in [("train", &train), ("test", &test), ("oot", &oot)] {
        let predictions: Vec<[f64; 1]> = forest.predictions(sample)?.into_iter().map(|(_, p)| [p]).collect();
        reports.add_predictions(name, sample, &[forest.name.as_str()], &predictions)?;
    }
    fs::create_dir(output).map_err(|e| format!("Cannot create new validation directory: {e}"))?;
    reports.save(output)?;
    println!("Completed imported-model validation: {output}");
    Ok(())
}
