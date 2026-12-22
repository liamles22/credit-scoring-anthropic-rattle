use crate::{csv, data::{self, Dataset}, model::{Model, NAMES}};
use credit_policy::{approve, bounded_pd, probability};

pub struct Reports {
    metrics: String,
    calibration: String,
    stability: String,
    business: String,
    fairness: String,
    benchmark: String,
    recalibration: String,
    calibration_shift: Option<Vec<f64>>,
    train_histograms: Option<Vec<[usize; 10]>>,
}

fn pd_bin(p: f64) -> usize { ((p * 10.0) as usize).min(9) }

fn discrimination(y: &[u32], p: &[f64]) -> (f64, f64) {
    let mut order: Vec<usize> = (0..y.len()).collect();
    order.sort_by(|a, b| p[*b].partial_cmp(&p[*a]).unwrap());
    let bad: f64 = y.iter().map(|v| *v as f64).sum();
    let good = y.len() as f64 - bad;
    let mut tpr = 0.0;
    let mut fpr = 0.0;
    let mut auc = 0.0;
    let mut ks: f64 = 0.0;
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        let mut events = 0.0;
        while j < order.len() && p[order[i]] == p[order[j]] {
            events += y[order[j]] as f64;
            j += 1;
        }
        let next_tpr = tpr + events / bad;
        let next_fpr = fpr + (j - i) as f64 / good - events / good;
        auc += (next_fpr - fpr) * (next_tpr + tpr) / 2.0;
        ks = ks.max(next_tpr - next_fpr);
        tpr = next_tpr;
        fpr = next_fpr;
        i = j;
    }
    (auc, ks)
}

fn psi(train: &[usize; 10], other: &[usize; 10]) -> f64 {
    let n: usize = train.iter().sum();
    let m: usize = other.iter().sum();
    let mut value = 0.0;
    for i in 0..10 {
        let a = (train[i] as f64 / n as f64).max(0.0001);
        let b = (other[i] as f64 / m as f64).max(0.0001);
        value += (b - a) * (b / a).ln();
    }
    value
}

fn shift_pd(p: f64, offset: f64) -> f64 {
    let p = p.clamp(1e-15, 1.0 - 1e-15);
    let logit = (p / (1.0 - p)).ln() + offset;
    probability(logit.clamp(-30.0, 30.0)).expect("Invalid recalibrated probability")
}

fn calibration_offset(p: &[f64], y: &[u32]) -> f64 {
    let observed: f64 = y.iter().map(|y| *y as f64).sum();
    let mut lo = -30.0;
    let mut hi = 30.0;
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        let expected: f64 = p.iter().map(|p| shift_pd(*p, mid)).sum();
        if expected < observed { lo = mid; } else { hi = mid; }
    }
    (lo + hi) / 2.0
}

fn grade_rank(value: &str) -> Option<f64> {
    let text = value.as_bytes();
    if text.len() != 2 || text[0] < b'A' || text[0] > b'G' || text[1] < b'1' || text[1] > b'5' {
        return None;
    }
    Some(((text[0] - b'A') * 5 + text[1] - b'1') as f64)
}

fn ratio(num: f64, denom: f64) -> String {
    if denom == 0.0 { String::new() } else { (num / denom).to_string() }
}

impl Reports {
    pub fn new() -> Self {
        Self {
            metrics: String::from("model,sample,loans,defaults,auc,gini,ks,brier,observed_over_predicted\n"),
            calibration: String::from("model,sample,pd_from,pd_to,loans,defaults,mean_pd,default_rate\n"),
            stability: String::from("model,sample,score_psi_vs_train\n"),
            business: String::from("model,sample,cutoff_bps,approved,approval_rate,approved_defaults,approved_default_rate,good_loans_rejected_share,illustrative_profit\n"),
            fairness: String::from("model,sample,group,loans,defaults,mean_pd,observed_over_predicted\n"),
            benchmark: String::from("model,sample,loans,model_gini,sub_grade_gini,gini_uplift\n"),
            recalibration: String::from("model,sample,test_fitted_logit_shift,brier_before,brier_after,observed_over_predicted_before,observed_over_predicted_after\n"),
            calibration_shift: None,
            train_histograms: None,
        }
    }

    pub fn add(&mut self, name: &str, sample: &Dataset, model: &Model) -> Result<(), String> {
        let predictions = model.predictions(sample)?;
        self.add_predictions(name, sample, &NAMES, &predictions)
    }

    pub fn add_predictions<const N: usize>(&mut self, name: &str, sample: &Dataset,
        names: &[&str; N], predictions: &[[f64; N]]) -> Result<(), String> {
        let y = sample.labels()?;
        if y.len() != predictions.len() || predictions.iter().any(|row| row.iter().any(|p| !p.is_finite() || *p < 0.0 || *p > 1.0)) {
            return Err("Invalid validation probabilities".to_string());
        }
        let mut histograms = [[0; 10]; N];
        let mut shifts = [0.0; N];
        for (m, model_name) in names.iter().enumerate() {
            let p: Vec<f64> = predictions.iter().map(|v| v[m]).collect();
            let n = y.len() as f64;
            let defaults: u32 = y.iter().sum();
            let predicted: f64 = p.iter().sum();
            let brier: f64 = p.iter().zip(y).map(|(p, y)| (*p - *y as f64) * (*p - *y as f64)).sum::<f64>() / n;
            let (auc, ks) = discrimination(y, &p);
            self.metrics.push_str(&format!("{model_name},{name},{},{defaults},{auc},{},{ks},{brier},{}\n",
                y.len(), 2.0 * auc - 1.0, ratio(defaults as f64, predicted)));
            if name == "test" {
                shifts[m] = calibration_offset(&p, y);
            }
            if let Some(offsets) = &self.calibration_shift {
                let adjusted: Vec<f64> = p.iter().map(|p| shift_pd(*p, offsets[m])).collect();
                let adjusted_brier: f64 = adjusted.iter().zip(y)
                    .map(|(pd, target)| (*pd - *target as f64) * (*pd - *target as f64)).sum::<f64>() / n;
                let adjusted_mean: f64 = adjusted.iter().sum();
                self.recalibration.push_str(&format!("{model_name},{name},{},{brier},{adjusted_brier},{},{}\n",
                    offsets[m], ratio(defaults as f64, predicted), ratio(defaults as f64, adjusted_mean)));
            }
            if let Some(col) = sample.index("sub_grade") {
                let mut grades = Vec::new();
                let mut pm = Vec::new();
                let mut actual = Vec::new();
                for (i, row) in sample.rows.iter().enumerate() {
                    if let Some(grade) = grade_rank(&row[col]) {
                        grades.push(grade);
                        pm.push(p[i]);
                        actual.push(y[i]);
                    }
                }
                if actual.contains(&0) && actual.contains(&1) {
                    let gm = 2.0 * discrimination(&actual, &pm).0 - 1.0;
                    let gb = 2.0 * discrimination(&actual, &grades).0 - 1.0;
                    self.benchmark.push_str(&format!("{model_name},{name},{},{gm},{gb},{}\n", actual.len(), gm - gb));
                }
            }
            let mut events = [0; 10];
            let mut means = [0.0; 10];
            for (i, &probability) in p.iter().enumerate() {
                let bin = pd_bin(probability);
                histograms[m][bin] += 1;
                events[bin] += y[i];
                means[bin] += probability;
            }
            for i in 0..10 {
                let count = histograms[m][i];
                self.calibration.push_str(&format!("{model_name},{name},{},{},{count},{},{},{}\n",
                    i as f64 / 10.0, (i + 1) as f64 / 10.0, events[i],
                    ratio(means[i], count as f64), ratio(events[i] as f64, count as f64)));
            }
            if let Some(training) = &self.train_histograms {
                self.stability.push_str(&format!("{model_name},{name},{}\n", psi(&training[m], &histograms[m])));
            }
            for cutoff in [500, 1000, 1500, 2000, 3000] {
                let mut accepted = 0;
                let mut bad = 0;
                let mut good_rejected = 0;
                let mut profit = 0.0;
                let amount = sample.index("loan_amnt");
                let rate = sample.index("int_rate");
                let mut complete_economics = amount.is_some() && rate.is_some();
                for (i, &probability) in p.iter().enumerate() {
                    if approve(bounded_pd((probability * 10000.0).round() as u32), cutoff) {
                        accepted += 1;
                        bad += y[i];
                        if let (Some(a), Some(r)) = (amount, rate) {
                            if let (Some(a), Some(r)) = (data::numeric(&sample.rows[i][a]), data::numeric(&sample.rows[i][r])) {
                                if a <= 0.0 || r < 0.0 { complete_economics = false; }
                                profit += if y[i] == 1 { -a * 0.8 * 0.85 } else { a * r / 100.0 * 0.85 };
                            } else { complete_economics = false; }
                        }
                    } else if y[i] == 0 { good_rejected += 1; }
                }
                self.business.push_str(&format!("{model_name},{name},{cutoff},{accepted},{},{bad},{},{},{}\n",
                    ratio(accepted as f64, n), ratio(bad as f64, accepted as f64),
                    ratio(good_rejected as f64, n - defaults as f64),
                    if complete_economics { profit.to_string() } else { String::new() }));
            }
            if let Some(group_index) = sample.index("addr_state") {
                let mut groups: Vec<String> = sample.rows.iter().map(|r| r[group_index].clone()).collect();
                groups.sort();
                groups.dedup();
                for group in groups {
                    let mut count = 0;
                    let mut defaults = 0;
                    let mut total = 0.0;
                    for (i, r) in sample.rows.iter().enumerate() {
                        if r[group_index] == group {
                            count += 1;
                            defaults += y[i];
                            total += p[i];
                        }
                    }
                    self.fairness.push_str(&csv::line(&[model_name.to_string(), name.to_string(), group,
                        count.to_string(), defaults.to_string(), ratio(total, count as f64),
                        ratio(defaults as f64, total)]));
                }
            }
        }
        if name == "train" { self.train_histograms = Some(histograms.to_vec()); }
        if name == "test" { self.calibration_shift = Some(shifts.to_vec()); }
        Ok(())
    }

    pub fn save(&self, directory: &str) -> Result<(), String> {
        for (name, contents) in [
            ("metrics.csv", &self.metrics), ("calibration.csv", &self.calibration),
            ("stability.csv", &self.stability), ("business.csv", &self.business),
            ("fairness.csv", &self.fairness), ("benchmark.csv", &self.benchmark),
            ("recalibration.csv", &self.recalibration),
        ] {
            std::fs::write(format!("{directory}/{name}"), contents).map_err(|e| format!("Cannot write {name}: {e}"))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ties_and_order() {
        assert_eq!(discrimination(&[0, 1], &[0.2, 0.2]), (0.5, 0.0));
        let (auc, ks) = discrimination(&[0, 1], &[0.1, 0.9]);
        assert!((auc - 1.0).abs() < 1e-10 && (ks - 1.0).abs() < 1e-10);
    }
}
