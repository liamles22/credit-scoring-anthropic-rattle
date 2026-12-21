// Read RFC-style quoted CSV, including doubled quotes and multiline fields.
pub fn parse(text: &str) -> Result<Vec<Vec<String>>, String> {
    let mut rows = Vec::new();
    let mut row = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut closed = false;
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if quoted {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    quoted = false;
                    closed = true;
                }
            } else {
                field.push(ch);
            }
        } else if ch == ',' || ch == '\n' || ch == '\r' {
            row.push(std::mem::take(&mut field));
            closed = false;
            if ch != ',' {
                if ch == '\r' && chars.peek() == Some(&'\n') { chars.next(); }
                rows.push(std::mem::take(&mut row));
            }
        } else if ch == '"' && field.is_empty() && !closed {
            quoted = true;
        } else if ch == '"' || closed {
            return Err("Malformed CSV quoting".to_string());
        } else {
            field.push(ch);
        }
    }
    if quoted { return Err("Unclosed CSV quote".to_string()); }
    if !row.is_empty() || !field.is_empty() || closed {
        row.push(field);
        rows.push(row);
    }
    Ok(rows)
}

pub fn line(fields: &[String]) -> String {
    let mut result = String::new();
    for (i, field) in fields.iter().enumerate() {
        if i > 0 { result.push(','); }
        result.push('"');
        for ch in field.chars() {
            if ch == '"' { result.push('"'); }
            result.push(ch);
        }
        result.push('"');
    }
    result.push('\n');
    result
}
