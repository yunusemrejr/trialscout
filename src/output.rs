//! What a run shows and writes: the plain-text summary for the terminal, the
//! suggestions CSV, the optional append of suggested rows to the input file,
//! and the paths of the files written.
//!
//! The CSV repeats the input file's own header, in its own column order and
//! delimiter, so a suggested row can be typed into the same table. Only the
//! setting cells are filled; the result cell and every other cell stay empty.

use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use plantbench::table::{read_raw, Decimal, Encoding, RawOptions};

use crate::analysis::Analysis;

/// Byte order mark at the start of the new CSV, so Excel reads accented
/// column names correctly.
const BOM: &str = "\u{feff}";

/// The layout of the input file that the suggested rows must follow.
struct Layout {
    headers: Vec<String>,
    delimiter: char,
    decimal: Decimal,
    encoding: Encoding,
}

fn read_layout(input: &Path) -> Result<Layout, String> {
    let raw = read_raw(input, &RawOptions::default()).map_err(|error| error.to_string())?;
    Ok(Layout {
        headers: raw.headers,
        delimiter: raw.delimiter.as_char(),
        decimal: raw.decimal,
        encoding: raw.encoding,
    })
}

/// The column names of the input file, for the question in guided mode.
pub fn input_headers(input: &Path) -> Result<Vec<String>, String> {
    Ok(read_layout(input)?.headers)
}

/// Where the report and the suggestions CSV go. The report is `out` when
/// given, else `<input-stem>.trialscout.html` next to the input. The CSV is
/// `<input-stem>.trialscout-next.csv` next to the report.
pub fn out_paths(input: &Path, out: Option<&Path>) -> (PathBuf, PathBuf) {
    let stem = input.file_stem().map_or_else(
        || "trialscout".to_string(),
        |s| s.to_string_lossy().into_owned(),
    );
    let html = match out {
        Some(path) => path.to_path_buf(),
        None => input.with_file_name(format!("{stem}.trialscout.html")),
    };
    let csv = html.with_file_name(format!("{stem}.trialscout-next.csv"));
    (html, csv)
}

/// The two file paths, one line each, for the user to find them.
pub fn written_files(html: &Path, csv: &Path) -> String {
    format!(
        "Report (open in a browser): {}\nSuggested rows (CSV): {}\n",
        html.display(),
        csv.display()
    )
}

/// The summary printed after a run: the verdict, the suggested settings, the
/// best trial so far and how far the model can be trusted. Plain text only.
pub fn terminal_summary(a: &Analysis) -> String {
    let mut lines = vec![a.verdict.clone(), String::new()];
    if !a.suggestions.is_empty() {
        lines.push("Suggested settings:".to_string());
        lines.extend(suggestion_table(a));
        lines.push(String::new());
    }
    lines.extend(best_lines(a));
    lines.push(String::new());
    lines.push(a.confidence.clone());
    let mut text = lines.join("\n");
    text.push('\n');
    text
}

/// The suggestions CSV: the input header, then one row per suggestion.
pub fn suggestions_csv(input: &Path, a: &Analysis) -> Result<String, String> {
    let layout = read_layout(input)?;
    let rows = suggestion_rows(&layout, a)?;
    let mut text = String::from(BOM);
    text.push_str(&csv_line(&layout.headers, layout.delimiter));
    text.push('\n');
    for cells in &rows {
        text.push_str(&csv_line(cells, layout.delimiter));
        text.push('\n');
    }
    Ok(text)
}

/// Adds the suggested rows to the end of the input file, with an empty
/// result cell. Existing bytes are never rewritten: the file is opened in
/// append mode, and the rows use the file's delimiter, decimal mark, line
/// ending and text encoding.
pub fn append_suggestions(input: &Path, a: &Analysis) -> Result<(), String> {
    let layout = read_layout(input)?;
    let rows = suggestion_rows(&layout, a)?;
    let bytes = fs_read(input)?;
    let eol = if contains(&bytes, &encode("\r\n", layout.encoding)) {
        "\r\n"
    } else {
        "\n"
    };
    let mut text = String::new();
    if !bytes.ends_with(&encode("\n", layout.encoding)) {
        text.push_str(eol);
    }
    for cells in &rows {
        text.push_str(&csv_line(cells, layout.delimiter));
        text.push_str(eol);
    }
    let mut file = OpenOptions::new()
        .append(true)
        .open(input)
        .map_err(|error| write_message(input, &error))?;
    file.write_all(&encode(&text, layout.encoding))
        .map_err(|error| write_message(input, &error))
}

fn fs_read(input: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(input).map_err(|error| format!("could not read {}: {error}", input.display()))
}

fn write_message(path: &Path, error: &io::Error) -> String {
    format!("could not write {}: {error}", path.display())
}

/// The column of the input file for each setting, in the order of
/// `a.settings`. A setting that is not a column is an error, not a guess.
fn setting_columns(layout: &Layout, a: &Analysis) -> Result<Vec<usize>, String> {
    a.settings
        .iter()
        .map(|setting| {
            layout
                .headers
                .iter()
                .position(|header| *header == setting.name)
                .ok_or_else(|| {
                    format!(
                        "the setting \"{}\" is not a column of the input file",
                        setting.name
                    )
                })
        })
        .collect()
}

/// One row of cells per suggestion, in the input file's column order.
fn suggestion_rows(layout: &Layout, a: &Analysis) -> Result<Vec<Vec<String>>, String> {
    let columns = setting_columns(layout, a)?;
    let mut rows = Vec::with_capacity(a.suggestions.len());
    for suggestion in &a.suggestions {
        let mut cells = vec![String::new(); layout.headers.len()];
        for (&column, &value) in columns.iter().zip(&suggestion.values) {
            if !value.is_finite() {
                return Err("a suggested setting value is not a number".to_string());
            }
            let cell = cells
                .get_mut(column)
                .ok_or_else(|| "a setting column is outside the header".to_string())?;
            *cell = number_cell(value, layout.decimal);
        }
        rows.push(cells);
    }
    Ok(rows)
}

/// A number written with the file's own decimal mark.
fn number_cell(value: f64, decimal: Decimal) -> String {
    let text = value.to_string();
    match decimal {
        Decimal::Dot => text,
        Decimal::Comma => text.replace('.', ","),
    }
}

fn csv_line(cells: &[String], delimiter: char) -> String {
    let mut line = String::new();
    for (index, cell) in cells.iter().enumerate() {
        if index > 0 {
            line.push(delimiter);
        }
        line.push_str(&csv_field(cell, delimiter));
    }
    line
}

/// Quotes a field that holds the delimiter, a quote or a line break.
fn csv_field(text: &str, delimiter: char) -> String {
    if text.contains([delimiter, '"', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_string()
    }
}

/// The bytes of `text` in the file's encoding. The appended text is always
/// ASCII (numbers, delimiters and line endings), so the single-byte case is
/// exact.
fn encode(text: &str, encoding: Encoding) -> Vec<u8> {
    match encoding {
        Encoding::Utf16Le => text.encode_utf16().flat_map(u16::to_le_bytes).collect(),
        Encoding::Utf16Be => text.encode_utf16().flat_map(u16::to_be_bytes).collect(),
        Encoding::Utf8 | Encoding::Cp1252 => text.as_bytes().to_vec(),
    }
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

/// The suggestion table: a number, one column per setting, the predicted
/// result and its 90 % range, or "no prediction".
fn suggestion_table(a: &Analysis) -> Vec<String> {
    let mut header = vec!["No.".to_string()];
    header.extend(a.settings.iter().map(|setting| setting.name.clone()));
    header.push(format!("Predicted {}", a.result_column));
    header.push("90 % range".to_string());

    let mut rows = vec![header];
    for (number, suggestion) in a.suggestions.iter().enumerate() {
        let mut row = vec![(number + 1).to_string()];
        row.extend((0..a.settings.len()).map(|index| {
            suggestion
                .values
                .get(index)
                .map_or_else(String::new, |value| value.to_string())
        }));
        row.push(match suggestion.predicted {
            Some(predicted) => sig3(predicted),
            None => "no prediction".to_string(),
        });
        row.push(match (suggestion.low, suggestion.high) {
            (Some(low), Some(high)) => format!("{} to {}", sig3(low), sig3(high)),
            _ => String::new(),
        });
        rows.push(row);
    }
    align(&rows)
}

/// Pads each column to its widest cell, two spaces apart, and drops trailing
/// spaces.
fn align(rows: &[Vec<String>]) -> Vec<String> {
    let columns = rows.iter().map(Vec::len).max().unwrap_or(0);
    let mut widths = vec![0_usize; columns];
    for row in rows {
        for (width, cell) in widths.iter_mut().zip(row) {
            *width = (*width).max(cell.chars().count());
        }
    }
    rows.iter()
        .map(|row| {
            row.iter()
                .zip(&widths)
                .map(|(cell, &width)| format!("{cell:<width$}"))
                .collect::<Vec<_>>()
                .join("  ")
                .trim_end()
                .to_string()
        })
        .collect()
}

/// The best trial so far, with its settings, or a note that none exists yet.
fn best_lines(a: &Analysis) -> Vec<String> {
    let Some(best) = &a.best else {
        return vec!["Best trial so far: none yet, because no trial has a result.".to_string()];
    };
    let mut lines = vec![format!(
        "Best trial so far: trial {}, {} {}, with these settings:",
        best.trial,
        a.result_column,
        sig3(best.result)
    )];
    lines.extend(
        a.settings
            .iter()
            .zip(&best.values)
            .map(|(setting, value)| format!("  {}: {value}", setting.name)),
    );
    lines
}

/// Three significant digits, without scientific notation: 247, 22.5, 0.0123.
fn sig3(value: f64) -> String {
    if !value.is_finite() {
        return "n/a".to_string();
    }
    if value == 0.0 {
        return "0".to_string();
    }
    let magnitude = value.abs().log10().floor() as i32;
    let decimals = if magnitude >= 2 {
        0
    } else {
        (2 - magnitude).min(12) as usize
    };
    format!("{value:.decimals$}")
}
