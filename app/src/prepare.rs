// Lending Club raw-data preparation. Only matured individual 36-month loans
// enter the 2013-07..2016-12 development window and the 2017 OOT cohort.
use crate::{csv, data};
use credit_policy::default_12m;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};

type Reader = BufReader<File>;

fn open(path: &str) -> Result<Reader, String> {
    File::open(path).map(BufReader::new).map_err(|e| format!("Cannot open {path}: {e}"))
}

fn record(reader: &mut Reader) -> Result<Option<Vec<String>>, String> {
    let mut text = String::new();
    loop {
        let count = reader.read_line(&mut text).map_err(|e| format!("Read error: {e}"))?;
        if count == 0 && text.is_empty() { return Ok(None); }
        match csv::parse(&text) {
            Ok(mut rows) if rows.len() == 1 => return Ok(rows.pop()),
            Ok(_) => return Err("Unexpected CSV record boundary".to_string()),
            Err(e) if e == "Unclosed CSV quote" && count > 0 => continue,
            Err(e) => return Err(e),
        }
    }
}

fn index(header: &[String], name: &str) -> Result<usize, String> {
    header.iter().position(|v| v == name).ok_or_else(|| format!("Missing raw column: {name}"))
}

fn month(value: &str) -> Option<u32> {
    let s = value.trim();
    let months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let pieces: Vec<&str> = s.split('-').collect();
    let (year, month) = if pieces.len() >= 2 && pieces[0].len() == 4 {
        (pieces[0].parse::<u32>().ok()?, pieces[1].parse::<u32>().ok()?)
    } else if pieces.len() == 2 {
        (pieces[1].parse::<u32>().ok()?, months.iter().position(|v| *v == pieces[0])? as u32 + 1)
    } else { return None; };
    if year < 1900 || year > 2100 || month == 0 || month > 12 { return None; }
    Some(year * 12 + month - 1)
}

fn bad_status(status: &str) -> bool {
    ["Charged Off", "Default", "Late (31-120 days)", "Does not meet the credit policy. Status:Charged Off"].contains(&status)
}

fn accepted_status(status: &str) -> bool {
    bad_status(status) || ["Fully Paid", "Does not meet the credit policy. Status:Fully Paid",
        "Current", "In Grace Period", "Late (16-30 days)"].contains(&status)
}

fn write(writer: &mut BufWriter<File>, values: &[String]) -> Result<(), String> {
    writer.write_all(csv::line(values).as_bytes()).map_err(|e| format!("Write error: {e}"))
}

fn create(path: &str) -> Result<BufWriter<File>, String> {
    File::create(path).map(BufWriter::new).map_err(|e| format!("Cannot create {path}: {e}"))
}

pub fn run(raw: &str, directory: &str) -> Result<(), String> {
    let mut reader = open(raw)?;
    let header = record(&mut reader)?.ok_or_else(|| "Raw file is empty".to_string())?;
    for (i, name) in header.iter().enumerate() {
        if name.is_empty() || header[..i].contains(name) { return Err("Invalid raw CSV header".to_string()); }
    }
    let term = index(&header, "term")?;
    let payment_date = index(&header, "last_pymnt_d")?;
    let issue = index(&header, "issue_d")?;
    let amount = index(&header, "loan_amnt")?;
    let scope = index(&header, "application_type")?;
    let status = index(&header, "loan_status")?;
    let principal = index(&header, "total_rec_prncp")?;
    let interest = index(&header, "total_rec_int")?;
    let installment = index(&header, "installment")?;
    let credit_line = header.iter().position(|v| v == "earliest_cr_line");

    let mut snapshot = 0;
    while let Some(row) = record(&mut reader)? {
        if row.len() != header.len() {
            if row.first().map(|s| s.starts_with("Total amount funded") || s.starts_with("Total amount")).unwrap_or(false) { continue; }
            return Err("Inconsistent raw CSV column count".to_string());
        }
        if data::numeric(&row[amount]).is_none() || row[term].trim() != "36 months" { continue; }
        if let Some(date) = month(&row[payment_date]) { snapshot = snapshot.max(date); }
    }
    if snapshot == 0 { return Err("No valid payment date found".to_string()); }

    fs::create_dir(directory).map_err(|e| format!("Cannot create new output directory: {e}"))?;
    let mut train = create(&format!("{directory}/train.csv"))?;
    let mut test = create(&format!("{directory}/test.csv"))?;
    let mut oot = create(&format!("{directory}/oot.csv"))?;
    let mut fields = vec!["issue_d".to_string()];
    let mut columns = Vec::new();
    for name in data::FEATURES.iter().chain(["id", "int_rate", "addr_state", "sub_grade"].iter()) {
        if let Some(col) = header.iter().position(|v| v == name) {
            fields.push(name.to_string());
            columns.push(col);
        }
    }
    let derive_credit_history = !fields.iter().any(|v| v == "credit_hist_months") && credit_line.is_some();
    if derive_credit_history { fields.push("credit_hist_months".to_string()); }
    fields.push("target".to_string());
    for writer in [&mut train, &mut test, &mut oot] { write(writer, &fields)?; }

    let mut reader = open(raw)?;
    record(&mut reader)?;
    let start = 2013 * 12 + 6;
    let end = 2016 * 12 + 11;
    let oot_end = 2017 * 12 + 11;
    let mut state = 42_u64;
    let mut counts = [0_u64; 3];
    let mut invalid = 0_u64;
    while let Some(row) = record(&mut reader)? {
        if row.len() != header.len() {
            if row.first().map(|s| s.starts_with("Total amount funded") || s.starts_with("Total amount")).unwrap_or(false) { continue; }
            return Err("Inconsistent raw CSV column count".to_string());
        }
        if data::numeric(&row[amount]).is_none() || row[term].trim() != "36 months" || row[scope] != "Individual" { continue; }
        let Some(issued) = month(&row[issue]) else { invalid += 1; continue; };
        if issued < start || issued > oot_end || issued + 15 > snapshot { continue; }
        let Some(payment) = data::numeric(&row[installment]) else { invalid += 1; continue; };
        if payment <= 0.0 || !accepted_status(&row[status]) { invalid += 1; continue; }
        let paid = data::numeric(&row[principal]).unwrap_or(0.0) + data::numeric(&row[interest]).unwrap_or(0.0);
        if paid < 0.0 || !paid.is_finite() { invalid += 1; continue; }
        let target = default_12m(bad_status(&row[status]), (paid / payment + 1e-6).floor() as u32);
        let mut values = vec![format!("{:04}-{:02}", issued / 12, issued % 12 + 1)];
        values.extend(columns.iter().map(|col| row[*col].clone()));
        if derive_credit_history {
            let history = month(&row[credit_line.unwrap()]).and_then(|opened| issued.checked_sub(opened))
                .map(|value| value.to_string()).unwrap_or_default();
            values.push(history);
        }
        values.push(if target { "1".to_string() } else { "0".to_string() });
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let i = if issued > end { 2 } else if (state >> 32) % 5 == 0 { 1 } else { 0 };
        match i {
            0 => write(&mut train, &values)?,
            1 => write(&mut test, &values)?,
            _ => write(&mut oot, &values)?,
        }
        counts[i] += 1;
    }
    for writer in [&mut train, &mut test, &mut oot] {
        writer.flush().map_err(|e| format!("Cannot finish output: {e}"))?;
    }
    fs::write(format!("{directory}/preparation.csv"),
        format!("train,test,oot,invalid_rows,snapshot\n{},{},{},{},{}-{:02}\n",
            counts[0], counts[1], counts[2], invalid, snapshot / 12, snapshot % 12 + 1))
        .map_err(|e| format!("Cannot write preparation summary: {e}"))?;
    println!("Prepared train/test/OOT: {}/{}/{}", counts[0], counts[1], counts[2]);
    Ok(())
}
