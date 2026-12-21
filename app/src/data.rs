use crate::csv;
use std::fs;

// Origination-time data only. Lender grades, rate, payment history, location
// and post-origination outcomes are never passed into model fitting.
pub const FEATURES: &[&str] = &[
    "loan_amnt", "purpose", "initial_list_status", "disbursement_method", "emp_length",
    "home_ownership", "annual_inc", "verification_status", "dti", "fico_range_low",
    "fico_range_high", "delinq_2yrs", "inq_last_6mths", "mths_since_last_delinq",
    "mths_since_last_record", "mths_since_last_major_derog", "open_acc", "pub_rec",
    "pub_rec_bankruptcies", "tax_liens", "revol_bal", "revol_util", "total_acc",
    "collections_12_mths_ex_med", "acc_now_delinq", "tot_coll_amt", "tot_cur_bal",
    "total_rev_hi_lim", "acc_open_past_24mths", "avg_cur_bal", "bc_open_to_buy",
    "bc_util", "chargeoff_within_12_mths", "delinq_amnt", "mo_sin_old_il_acct",
    "mo_sin_old_rev_tl_op", "mo_sin_rcnt_rev_tl_op", "mo_sin_rcnt_tl", "mort_acc",
    "mths_since_recent_bc", "mths_since_recent_bc_dlq", "mths_since_recent_inq",
    "mths_since_recent_revol_delinq", "num_accts_ever_120_pd", "num_actv_bc_tl",
    "num_actv_rev_tl", "num_bc_sats", "num_bc_tl", "num_il_tl", "num_op_rev_tl",
    "num_rev_accts", "num_rev_tl_bal_gt_0", "num_sats", "num_tl_120dpd_2m",
    "num_tl_30dpd", "num_tl_90g_dpd_24m", "num_tl_op_past_12m",
    "pct_tl_nvr_dlq", "percent_bc_gt_75", "tot_hi_cred_lim", "total_bal_ex_mort",
    "total_bc_limit", "total_il_high_credit_limit", "credit_hist_months", "all_util",
    "il_util", "inq_fi", "inq_last_12m", "max_bal_bc", "mths_since_rcnt_il",
    "open_acc_6m", "open_act_il", "open_il_12m", "open_il_24m", "open_rv_12m",
    "open_rv_24m", "total_bal_il", "total_cu_tl",
];

pub const CATEGORICAL: &[&str] = &["purpose", "initial_list_status", "disbursement_method",
    "emp_length", "home_ownership", "verification_status"];

pub fn training_schema(train: &Dataset, test: &Dataset, oot: &Dataset) -> Result<String, String> {
    validate_splits(train, test, oot)?;
    let mut schema = String::from("feature,kind\n");
    let mut count = 0;
    for name in FEATURES {
        if train.index(name).is_some() {
            if test.index(name).is_none() || oot.index(name).is_none() {
                return Err(format!("Missing validation feature: {name}"));
            }
            let kind = if CATEGORICAL.contains(name) { "categorical" } else { "number" };
            schema.push_str(&format!("{name},{kind}\n"));
            count += 1;
        }
    }
    if count == 0 { return Err("No audited origination-time features".to_string()); }
    Ok(schema)
}

pub fn save_demo(directory: &str) -> Result<(), String> {
    fs::create_dir(directory).map_err(|e| format!("Cannot create demo directory: {e}"))?;
    let (train, test, oot) = demo();
    for (name, sample) in [("train", train), ("test", test), ("oot", oot)] {
        let mut output = csv::line(&sample.header);
        for row in &sample.rows { output.push_str(&csv::line(row)); }
        fs::write(format!("{directory}/{name}.csv"), output).map_err(|e| format!("Cannot save cohort: {e}"))?;
    }
    Ok(())
}

pub struct Dataset {
    pub header: Vec<String>,
    pub rows: Vec<Vec<String>>,
    pub target: Option<Vec<u32>>,
}

impl Dataset {
    pub fn index(&self, name: &str) -> Option<usize> {
        self.header.iter().position(|v| v == name)
    }
    pub fn labels(&self) -> Result<&[u32], String> {
        self.target.as_deref().ok_or_else(|| "Missing target column".to_string())
    }
}

pub fn numeric(text: &str) -> Option<f64> {
    let value = text.trim().trim_end_matches('%').parse::<f64>().ok()?;
    if value.is_finite() { Some(value) } else { None }
}

pub fn missing(value: &str) -> bool {
    let value = value.trim();
    value.is_empty() || value == "NA" || value == "NaN" || value == "NULL"
}

pub fn load(path: &str, labels: bool) -> Result<Dataset, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("Cannot read {path}: {e}"))?;
    let mut all = csv::parse(&text)?.into_iter();
    let header = all.next().ok_or_else(|| "Empty dataset".to_string())?;
    for (i, name) in header.iter().enumerate() {
        if name.is_empty() || header[..i].contains(name) {
            return Err(format!("Empty or duplicate column: {name}"));
        }
    }
    let rows: Vec<Vec<String>> = all.collect();
    if rows.is_empty() || rows.iter().any(|row| row.len() != header.len()) {
        return Err("Dataset is empty or has inconsistent column counts".to_string());
    }
    let target = if labels {
        let index = header.iter().position(|v| v == "target")
            .ok_or_else(|| "Training and validation require binary target".to_string())?;
        let mut target = Vec::new();
        for row in &rows {
            match row[index].as_str() {
                "0" | "non_default" => target.push(0),
                "1" | "default" => target.push(1),
                _ => return Err("Targets must be 0/1 or non_default/default".to_string()),
            }
        }
        Some(target)
    } else { None };
    Ok(Dataset { header, rows, target })
}

// The supplied split files must be disjoint at the source. When dates are
// present, enforce strict OOT chronology as well.
pub fn validate_splits(train: &Dataset, test: &Dataset, oot: &Dataset) -> Result<(), String> {
    for sample in [train, test, oot] {
        let labels = sample.labels()?;
        if !labels.contains(&0) || !labels.contains(&1) {
            return Err("Each cohort needs both default and non-default loans".to_string());
        }
    }
    // Check unique loan IDs across all cohorts when the export provides IDs.
    let ids = [train.index("id"), test.index("id"), oot.index("id")];
    if ids.iter().all(|x| x.is_some()) {
        let mut observed: Vec<&str> = Vec::new();
        for (sample, col) in [train, test, oot].iter().zip(ids.iter()) {
            let idx = col.unwrap();
            for row in &sample.rows {
                if !missing(&row[idx]) { observed.push(row[idx].as_str()); }
            }
        }
        observed.sort_unstable();
        if observed.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err("Duplicate loan ID across or within cohorts".to_string());
        }
    }
    let dates = [train.index("issue_d"), test.index("issue_d"), oot.index("issue_d")];
    if dates.iter().all(|x| x.is_some()) {
        let mut extrema = Vec::new();
        for (sample, col) in [train, test, oot].iter().zip(dates.iter()) {
            let idx = col.unwrap();
            let mut first = 999999;
            let mut last = 0;
            for row in &sample.rows {
                let date = row[idx].as_bytes();
                if date.len() < 7 || date[4] != b'-' || !date[..4].iter().all(|v| v.is_ascii_digit()) ||
                    !date[5..7].iter().all(|v| v.is_ascii_digit()) {
                    return Err("issue_d must have ISO YYYY-MM format".to_string());
                }
                let year = row[idx][..4].parse::<u32>().map_err(|_| "Invalid year".to_string())?;
                let month = row[idx][5..7].parse::<u32>().map_err(|_| "Invalid month".to_string())?;
                if month == 0 || month > 12 { return Err("Invalid month".to_string()); }
                let key = year * 100 + month;
                first = first.min(key);
                last = last.max(key);
            }
            extrema.push((first, last));
        }
        if extrema[2].0 <= extrema[0].1.max(extrema[1].1) {
            return Err("OOT dates overlap development dates".to_string());
        }
    } else if dates.iter().any(|x| x.is_some()) {
        return Err("issue_d must be supplied for every cohort or none".to_string());
    } else {
        println!("Warning: issue_d absent; temporal separation is supplied by the caller.");
    }
    Ok(())
}

fn random(state: &mut u64) -> f64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*state >> 32) as f64 / 4294967296.0
}

fn synthetic(state: &mut u64, count: usize, year: u32) -> Dataset {
    let header = ["issue_d", "loan_amnt", "annual_inc", "dti", "fico_range_low", "purpose", "target"]
        .iter().map(|s| s.to_string()).collect();
    let mut rows = Vec::new();
    let mut labels = Vec::new();
    for i in 0..count {
        let fico = 620.0 + random(state) * 190.0;
        let dti = random(state) * 45.0;
        let amount = 1000.0 + random(state) * 34000.0;
        let income = 18000.0 + random(state) * 140000.0;
        let logit = -2.0 + (700.0 - fico) / 40.0 + (dti - 20.0) / 15.0 + amount / income;
        let pd = 1.0 / (1.0 + (-logit).exp());
        let target = if random(state) < pd { 1 } else { 0 };
        let purpose = if i % 3 == 0 { "credit_card" } else { "debt_consolidation" };
        rows.push(vec![format!("{year}-{:02}", i % 12 + 1), amount.to_string(), income.to_string(),
            dti.to_string(), fico.to_string(), purpose.to_string(), target.to_string()]);
        labels.push(target);
    }
    Dataset { header, rows, target: Some(labels) }
}

pub fn demo() -> (Dataset, Dataset, Dataset) {
    let mut state = 42;
    (synthetic(&mut state, 3000, 2015), synthetic(&mut state, 1000, 2016), synthetic(&mut state, 1200, 2017))
}
