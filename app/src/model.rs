use crate::{csv, data::{self, Dataset}};
use credit_policy::{approve, bounded_pd, risk_band};
use std::fs;

pub const NAMES: [&str; 3] = ["Scorecard", "NativeBoost", "NativeBoostMonotoneWoE"];

struct Feature {
    name: String,
    numeric: bool,
    edges: Vec<f64>,
    keys: Vec<String>,
    woes: Vec<f64>,
    iv: f64,
    weight: f64,
}

impl Feature {
    fn key(&self, text: &str) -> Option<usize> {
        if data::missing(text) { return Some(0); }
        if self.numeric {
            let Some(value) = data::numeric(text) else { return Some(0); };
            return Some(1 + self.edges.iter().filter(|edge| value > **edge).count());
        }
        self.keys.iter().position(|v| v == text).map(|i| i + 1)
    }

    fn woe(&self, text: &str) -> f64 {
        self.key(text).and_then(|i| self.woes.get(i).copied()).unwrap_or(0.0)
    }
}

fn feature(sample: &Dataset, index: usize, labels: &[u32]) -> Feature {
    let name = sample.header[index].clone();
    let numeric = !["purpose", "initial_list_status", "disbursement_method", "emp_length",
        "home_ownership", "verification_status"].contains(&name.as_str());
    let mut edges = Vec::new();
    let mut keys = Vec::new();
    if numeric {
        let mut values: Vec<f64> = sample.rows.iter().filter_map(|r| data::numeric(&r[index])).collect();
        values.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for k in 1..5 {
            if !values.is_empty() {
                let edge = values[values.len() * k / 5];
                if edge < values[values.len() - 1] && edges.last() != Some(&edge) {
                    edges.push(edge);
                }
            }
        }
    } else {
        for row in &sample.rows {
            let value = &row[index];
            if !data::missing(value) && !keys.contains(value) { keys.push(value.clone()); }
        }
        keys.sort();
    }
    let n = if numeric { edges.len() + 2 } else { keys.len() + 1 };
    let mut fitted = Feature { name, numeric, edges, keys, woes: vec![0.0; n], iv: 0.0, weight: 0.0 };
    let mut good = vec![0.5; n];
    let mut bad = vec![0.5; n];
    for (row, label) in sample.rows.iter().zip(labels) {
        let bin = fitted.key(&row[index]).unwrap_or(0);
        if *label == 1 { bad[bin] += 1.0; } else { good[bin] += 1.0; }
    }
    let total_good: f64 = good.iter().sum();
    let total_bad: f64 = bad.iter().sum();
    for i in 0..n {
        let g = good[i] / total_good;
        let b = bad[i] / total_bad;
        let woe = (b / g).ln();
        fitted.woes[i] = woe;
        fitted.iv += (b - g) * woe;
    }
    fitted
}

fn sigmoid(x: f64) -> f64 {
    let x = x.clamp(-30.0, 30.0);
    if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn fit_logistic(x: &[Vec<f64>], y: &[u32], base: f64) -> (f64, Vec<f64>) {
    let mut intercept = base;
    let mut beta = vec![0.0; x[0].len()];
    let n = x.len() as f64;
    for _ in 0..350 {
        let mut gradient = vec![0.0; beta.len()];
        let mut bias = 0.0;
        for (row, label) in x.iter().zip(y) {
            let error = sigmoid(intercept + dot(row, &beta)) - *label as f64;
            bias += error;
            for (g, value) in gradient.iter_mut().zip(row) { *g += error * value; }
        }
        intercept -= 0.15 * bias / n;
        for (weight, grad) in beta.iter_mut().zip(&gradient) {
            *weight -= 0.15 * (grad / n + 0.005 * *weight);
        }
    }
    (intercept, beta)
}

struct Stump {
    feature: usize,
    threshold: f64,
    left: f64,
    right: f64,
}

impl Stump {
    fn predict(&self, x: &[f64]) -> f64 {
        if x[self.feature] <= self.threshold { self.left } else { self.right }
    }
}

fn fit_boost(x: &[Vec<f64>], y: &[u32], base: f64, monotone: bool) -> Vec<Stump> {
    let n = x.len();
    let features = x[0].len();
    let mut candidates = Vec::new();
    for col in 0..features {
        let mut values: Vec<f64> = x.iter().map(|row| row[col]).collect();
        values.sort_by(|a, b| a.partial_cmp(b).unwrap());
        values.dedup();
        let mut thresholds = Vec::new();
        if values.len() > 1 {
            let stride = (values.len() / 8).max(1);
            for i in (0..values.len() - 1).step_by(stride) {
                thresholds.push((values[i] + values[i + 1]) / 2.0);
            }
        }
        candidates.push(thresholds);
    }
    let mut logits = vec![base; n];
    let mut stumps = Vec::new();
    for _ in 0..36 {
        let mut gradient = Vec::new();
        let mut hessian = Vec::new();
        for (z, label) in logits.iter().zip(y) {
            let p = sigmoid(*z);
            gradient.push(*label as f64 - p);
            hessian.push(p * (1.0 - p));
        }
        let total_g: f64 = gradient.iter().sum();
        let total_h: f64 = hessian.iter().sum();
        let mut best = None;
        let mut best_gain = 0.0;
        for (col, thresholds) in candidates.iter().enumerate() {
            for &threshold in thresholds {
                let mut left_count = 0;
                let mut g = 0.0;
                let mut h = 0.0;
                for i in 0..n {
                    if x[i][col] <= threshold {
                        left_count += 1;
                        g += gradient[i];
                        h += hessian[i];
                    }
                }
                if left_count < 10 || n - left_count < 10 { continue; }
                let right_g = total_g - g;
                let right_h = total_h - h;
                let left = g / (h + 1.0);
                let right = right_g / (right_h + 1.0);
                if monotone && left > right { continue; }
                let gain = g * left + right_g * right - total_g * total_g / (total_h + 1.0);
                if gain > best_gain {
                    best_gain = gain;
                    best = Some(Stump { feature: col, threshold, left: 0.12 * left.clamp(-3.0, 3.0),
                        right: 0.12 * right.clamp(-3.0, 3.0) });
                }
            }
        }
        let Some(stump) = best else { break; };
        for (z, row) in logits.iter_mut().zip(x) { *z += stump.predict(row); }
        stumps.push(stump);
    }
    stumps
}

pub struct Model {
    features: Vec<Feature>,
    intercept: f64,
    base: f64,
    boost: Vec<Stump>,
    monotone: Vec<Stump>,
}

impl Model {
    pub fn fit(train: &Dataset) -> Result<Self, String> {
        let y = train.labels()?;
        let mut features = Vec::new();
        for name in data::FEATURES {
            if let Some(i) = train.index(name) {
                let fitted = feature(train, i, y);
                if fitted.iv >= 0.01 { features.push(fitted); }
            }
        }
        features.sort_by(|a, b| b.iv.partial_cmp(&a.iv).unwrap());
        features.truncate(24);
        if features.is_empty() { return Err("No approved origination feature has IV >= 0.01".to_string()); }
        let mut model = Self { features, intercept: 0.0, base: 0.0, boost: Vec::new(), monotone: Vec::new() };
        let x = model.matrix(train)?;
        let bad: f64 = y.iter().map(|&y| y as f64).sum();
        let base = (bad / (y.len() as f64 - bad)).ln();
        let (intercept, beta) = fit_logistic(&x, y, base);
        for (f, weight) in model.features.iter_mut().zip(beta) { f.weight = weight; }
        model.intercept = intercept;
        model.base = base;
        model.boost = fit_boost(&x, y, base, false);
        model.monotone = fit_boost(&x, y, base, true);
        Ok(model)
    }

    fn matrix(&self, sample: &Dataset) -> Result<Vec<Vec<f64>>, String> {
        let mut indices = Vec::new();
        for f in &self.features {
            indices.push(sample.index(&f.name).ok_or_else(|| format!("Missing required feature: {}", f.name))?);
        }
        Ok(sample.rows.iter().map(|row| self.features.iter().zip(&indices)
            .map(|(f, i)| f.woe(&row[*i])).collect()).collect())
    }

    pub fn predictions(&self, sample: &Dataset) -> Result<Vec<[f64; 3]>, String> {
        let x = self.matrix(sample)?;
        let weights: Vec<f64> = self.features.iter().map(|f| f.weight).collect();
        Ok(x.iter().map(|row| {
            [sigmoid(self.intercept + dot(row, &weights)),
             sigmoid(self.base + self.boost.iter().map(|s| s.predict(row)).sum::<f64>()),
             sigmoid(self.base + self.monotone.iter().map(|s| s.predict(row)).sum::<f64>())]
        }).collect())
    }

    pub fn score_csv(&self, sample: &Dataset, cutoff: u32) -> Result<String, String> {
        let predictions = self.predictions(sample)?;
        let mut out = String::from("row,model,pd,pd_bps,score,risk_band,approved\n");
        for (i, row) in predictions.iter().enumerate() {
            for (m, name) in NAMES.iter().enumerate() {
                let p = row[m];
                let bps = bounded_pd((p * 10000.0).round() as u32);
                let score = 600.0 - 20.0 / 2.0_f64.ln() * (50.0_f64.ln() + (p / (1.0 - p)).ln());
                out.push_str(&format!("{},{},{},{},{},{},{}\n", i + 1, name, p, bps, score,
                    risk_band(bps), approve(bps, cutoff)));
            }
        }
        Ok(out)
    }

    pub fn feature_report(&self) -> String {
        let mut out = String::from("feature,iv,coefficient,bin,woe\n");
        for f in &self.features {
            for (i, woe) in f.woes.iter().enumerate() {
                let label = if i == 0 { "Missing".to_string() } else if f.numeric {
                    if i <= f.edges.len() { format!("<= {}", f.edges[i - 1]) } else { "Upper".to_string() }
                } else { f.keys[i - 1].clone() };
                out.push_str(&csv::line(&[f.name.clone(), f.iv.to_string(), f.weight.to_string(), label, woe.to_string()]));
            }
        }
        out
    }

    pub fn save(&self, path: &str) -> Result<(), String> {
        let mut out = csv::line(&["credit-scoring-v1".to_string(), self.intercept.to_string(), self.base.to_string()]);
        for f in &self.features {
            let mut row = vec!["feature".to_string(), f.name.clone(), f.numeric.to_string(), f.iv.to_string(),
                f.weight.to_string(), f.edges.len().to_string()];
            row.extend(f.edges.iter().map(|v| v.to_string()));
            row.push(f.keys.len().to_string());
            row.extend(f.keys.iter().cloned());
            row.extend(f.woes.iter().map(|v| v.to_string()));
            out.push_str(&csv::line(&row));
        }
        for (name, stumps) in [("boost", &self.boost), ("mono", &self.monotone)] {
            for s in stumps {
                out.push_str(&csv::line(&[name.to_string(), s.feature.to_string(), s.threshold.to_string(),
                    s.left.to_string(), s.right.to_string()]));
            }
        }
        fs::write(path, out).map_err(|e| format!("Cannot save model: {e}"))
    }

    pub fn load(path: &str) -> Result<Self, String> {
        fn number(s: &str) -> Result<f64, String> {
            data::numeric(s).filter(|x| x.abs() <= 10000.0).ok_or_else(|| "Invalid model number".to_string())
        }
        fn count(s: &str) -> Result<usize, String> {
            s.parse::<usize>().map_err(|_| "Invalid model count".to_string())
        }
        let text = fs::read_to_string(path).map_err(|e| format!("Cannot load model: {e}"))?;
        let all = csv::parse(&text)?;
        let head = all.first().ok_or_else(|| "Empty model".to_string())?;
        if head.len() != 3 || head[0] != "credit-scoring-v1" { return Err("Unsupported model format".to_string()); }
        let mut model = Self { features: Vec::new(), intercept: number(&head[1])?, base: number(&head[2])?,
            boost: Vec::new(), monotone: Vec::new() };
        for row in &all[1..] {
            match row.first().map(String::as_str) {
                Some("feature") if row.len() >= 7 && model.boost.is_empty() && model.monotone.is_empty() => {
                    let name = row[1].clone();
                    if !data::FEATURES.contains(&name.as_str()) || model.features.iter().any(|f| f.name == name) || model.features.len() >= 24 {
                        return Err("Model contains unknown or duplicate feature".to_string());
                    }
                    let numeric = row[2].parse::<bool>().map_err(|_| "Invalid model feature kind".to_string())?;
                    let edge_count = count(&row[5])?;
                    if edge_count > 4 || row.len() < 7 + edge_count { return Err("Invalid model edges".to_string()); }
                    let mut edges = Vec::new();
                    for value in &row[6..6 + edge_count] {
                        let edge = data::numeric(value).ok_or_else(|| "Invalid edge".to_string())?;
                        if edges.last().map(|prev| *prev >= edge).unwrap_or(false) { return Err("Unordered edges".to_string()); }
                        edges.push(edge);
                    }
                    let key_count = count(&row[6 + edge_count])?;
                    let from = 7 + edge_count;
                    if key_count > row.len() - from || (numeric && key_count > 0) || (!numeric && edge_count > 0) {
                        return Err("Invalid model keys".to_string());
                    }
                    let keys = row[from..from + key_count].to_vec();
                    let woes = row[from + key_count..].iter().map(|v| number(v)).collect::<Result<Vec<f64>, String>>()?;
                    let expected = if numeric { edge_count + 2 } else { key_count + 1 };
                    if woes.len() != expected { return Err("Invalid model bin count".to_string()); }
                    model.features.push(Feature { name, numeric, edges, keys, woes,
                        iv: number(&row[3])?, weight: number(&row[4])? });
                }
                Some("boost") | Some("mono") if row.len() == 5 => {
                    let feature = count(&row[1])?;
                    if feature >= model.features.len() { return Err("Invalid stump feature".to_string()); }
                    let stump = Stump { feature, threshold: number(&row[2])?, left: number(&row[3])?, right: number(&row[4])? };
                    if row[0] == "mono" {
                        if stump.left > stump.right { return Err("Nonmonotone stump in monotone model".to_string()); }
                        model.monotone.push(stump);
                    } else { model.boost.push(stump); }
                }
                _ => return Err("Malformed model record".to_string()),
            }
        }
        if model.features.is_empty() || model.boost.len() > 36 || model.monotone.len() > 36 {
            return Err("Invalid model dimensions".to_string());
        }
        Ok(model)
    }
}
