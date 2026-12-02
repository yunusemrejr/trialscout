//! Turns a trials CSV into an [`Analysis`]: read the table, pick the columns,
//! scale the settings onto 0..1, run the Gaussian-process job and convert
//! every answer back into the machine's own units.
//!
//! The FFI calls live in [`crate::ffi`]; the plain data model lives in
//! [`crate::analysis`]. This module is the only one that decides what the
//! numbers mean.

use std::path::Path;

use plantbench::launch::sha256_hex;
use plantbench::table::{read_raw, Decimal, RawOptions};

use crate::analysis::{
    Analysis, Answer, Best, Goal, Kind, LooPoint, ModelFigures, Setting, Slice, Suggestion, Trial,
    Trust,
};
use crate::ffi;

/// One slice line per free setting.
const SLICE_POINTS: usize = 60;
/// Column names that are row labels, not machine settings.
const SKIP_NAMES: [&str; 11] = [
    "trial", "trial no", "run", "no", "nr", "id", "index", "number", "date", "time", "#",
];

/// What the user asked for. Defaults: last numeric column, minimise, one
/// suggestion, seed 1, no explicit ranges, steps or fixes.
#[derive(Clone, Debug)]
pub struct Options {
    pub result: Option<String>,
    pub goal: Goal,
    pub ranges: Vec<(String, f64, f64)>,
    pub steps: Vec<(String, f64)>,
    pub fixes: Vec<(String, f64)>,
    pub suggest: usize,
    pub seed: u64,
    pub synthetic: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            result: None,
            goal: Goal::Minimise,
            ranges: Vec::new(),
            steps: Vec::new(),
            fixes: Vec::new(),
            suggest: 1,
            seed: 1,
            synthetic: false,
        }
    }
}

/// Why an analysis did not finish. The variant decides the exit code.
#[derive(Clone, Debug)]
pub enum AnalyseError {
    /// A command-line or option mistake: exit 2, say what was expected.
    Usage(String),
    /// The file or the data cannot be used: exit 2.
    Data(String),
    /// The analysis ran but has no answer to give: exit 1.
    NoAnswer(String),
}

impl std::fmt::Display for AnalyseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Usage(text) | Self::Data(text) | Self::NoAnswer(text) => f.write_str(text),
        }
    }
}

impl std::error::Error for AnalyseError {}

fn err<T>(text: impl Into<String>) -> Result<T, AnalyseError> {
    Err(AnalyseError::Data(text.into()))
}

/// One setting column with its real-unit range, grid and hold state.
#[derive(Clone, Debug)]
struct Dim {
    name: String,
    /// Value of every data row, `None` where the cell was not a number.
    values: Vec<Option<f64>>,
    lo: f64,
    hi: f64,
    /// Range as reported in `Setting`: for a held setting lo = hi = value,
    /// while `lo`/`hi` above carry the padded scaling range.
    rep_lo: f64,
    rep_hi: f64,
    /// Allowed grid in real units; the grid starts at `lo`.
    step: Option<f64>,
    /// Held setting: suggestions and slices use this value unchanged.
    fixed: Option<f64>,
}

/// Runs one complete analysis of `path`.
pub fn analyse(path: &Path, opts: &Options) -> Result<Analysis, AnalyseError> {
    if opts.suggest == 0 || opts.suggest > ffi::MAX_SUGGEST {
        return Err(AnalyseError::Usage(format!(
            "--suggest must be a whole number from 1 to {}, it was {}",
            ffi::MAX_SUGGEST,
            opts.suggest
        )));
    }
    let sha = sha256_hex(path)
        .map_err(|e| AnalyseError::Data(format!("cannot read {}: {e}", path.display())))?;
    let raw =
        read_raw(path, &RawOptions::default()).map_err(|e| AnalyseError::Data(e.to_string()))?;
    let mut notes: Vec<String> = raw.notes.clone();

    let n_rows = raw.rows.len();
    if n_rows == 0 {
        return err(
            "the file has a header but no trials: add at least one row, or see `trialscout demo`",
        );
    }
    let result_col = pick_result_column(&raw, opts)?;
    let result_values: Vec<Option<f64>> = raw
        .rows
        .iter()
        .map(|row| {
            parse_cell(
                row.get(result_col).map(String::as_str),
                raw.decimal == Decimal::Comma,
            )
        })
        .collect();

    let mut dims: Vec<Dim> = Vec::new();
    let comma = raw.decimal == Decimal::Comma;
    for (index, header) in raw.headers.iter().enumerate() {
        if index == result_col {
            continue;
        }
        let values: Vec<Option<f64>> = raw
            .rows
            .iter()
            .map(|row| parse_cell(row.get(index).map(String::as_str), comma))
            .collect();
        if values.iter().all(|v| v.is_none()) {
            if SKIP_NAMES.contains(&header.trim().to_lowercase().as_str()) {
                notes.push(format!(
                    "Column \"{header}\" looks like a row label, not a machine setting, so it was \
                     skipped."
                ));
            } else {
                notes.push(format!(
                    "Column \"{header}\" holds no numbers, so it was skipped as a setting."
                ));
            }
            continue;
        }
        if SKIP_NAMES.contains(&header.trim().to_lowercase().as_str()) {
            notes.push(format!(
                "Column \"{header}\" looks like a row label, not a machine setting, so it was \
                 skipped."
            ));
            continue;
        }
        dims.push(Dim {
            name: header.clone(),
            values,
            lo: 0.0,
            hi: 0.0,
            rep_lo: f64::NAN,
            rep_hi: f64::NAN,
            step: None,
            fixed: None,
        });
    }
    if dims.is_empty() {
        return err(format!(
            "no setting columns were found in {}; the file needs numbers besides the result \
             column",
            raw.headers.len()
        ));
    }
    let found = dim_names(&dims).join(", ");

    apply_user_overrides(&mut dims, opts, &found)?;
    set_ranges(&mut dims, opts, &found, &mut notes)?;
    if dims.iter().all(|dim| dim.fixed.is_some()) {
        return err("every setting has the same value in all trials: give a range for the settings you are willing to change with --range NAME=lo:hi");
    }
    check_values_inside_ranges(&dims, &result_values, n_rows)?;

    let d = dims.len();
    let mut trials: Vec<Trial> = Vec::new();
    let mut x: Vec<f64> = Vec::new();
    let mut y: Vec<f64> = Vec::new();
    let mut x_planned: Vec<f64> = Vec::new();
    let mut n_planned = 0usize;
    for (i, &result) in result_values.iter().enumerate().take(n_rows) {
        let numbers: Vec<Option<f64>> = dims.iter().map(|dim| dim.values[i]).collect();
        let complete = numbers.iter().all(Option::is_some);
        let cell = raw
            .rows
            .get(i)
            .and_then(|row| row.get(result_col))
            .map(|c| c.trim().to_string())
            .unwrap_or_default();
        match (result, complete) {
            (Some(value), true) => {
                let values: Vec<f64> = numbers.iter().copied().flatten().collect();
                for (k, v) in values.iter().enumerate() {
                    x.push(scale(*v, dims[k].lo, dims[k].hi));
                }
                trials.push(Trial {
                    number: i + 1,
                    values,
                    result: Some(value),
                });
                y.push(value);
            }
            (Some(_), false) => {
                let name = missing_setting(&dims, i);
                notes.push(format!(
                    "Row {} has no value for {name}, so it was skipped.",
                    i + 1
                ));
            }
            (None, true) if cell.is_empty() => {
                n_planned += 1;
                let values: Vec<f64> = numbers.iter().copied().flatten().collect();
                for (k, v) in values.iter().enumerate() {
                    x_planned.push(scale(*v, dims[k].lo, dims[k].hi));
                }
                trials.push(Trial {
                    number: i + 1,
                    values,
                    result: None,
                });
            }
            (None, false) if cell.is_empty() => {
                let name = missing_setting(&dims, i);
                notes.push(format!(
                    "Row {} is a planned row without a result but has no value for {name}, so it \
                     was skipped.",
                    i + 1
                ));
            }
            (None, _) => {
                notes.push(format!(
                    "Row {} holds \"{cell}\" where a number was expected, so it was skipped.",
                    i + 1
                ));
            }
        }
    }
    let n_measured = y.len();
    if n_measured > ffi::MAX_TRIALS {
        return err(format!(
            "at most {} measured trials are supported, the file has {n_measured}",
            ffi::MAX_TRIALS
        ));
    }

    let goal_code = goal_code(opts.goal);
    let target = match opts.goal {
        Goal::Target(v) => v,
        _ => 0.0,
    };
    let step_units: Vec<f64> = dims
        .iter()
        .map(|dim| match dim.step {
            Some(step) if dim.fixed.is_none() => step / (dim.hi - dim.lo),
            _ => 0.0,
        })
        .collect();
    let fixed_units: Vec<f64> = dims
        .iter()
        .map(|dim| match dim.fixed {
            Some(v) => scale(v, dim.lo, dim.hi),
            None => f64::NAN,
        })
        .collect();

    let outcome = ffi::run(
        opts.seed,
        goal_code,
        target,
        d,
        opts.suggest,
        &x,
        &y,
        &x_planned,
        &step_units,
        &fixed_units,
    )
    .map_err(|e| {
        ffi_error(
            &e,
            result_col_name(&raw, result_col),
            n_measured,
            y.first().copied(),
        )
    })?;

    let summary = outcome.summary;
    let answer = match summary.mode {
        ffi::MODE_FEW_TRIALS => Answer::ExploreFirst,
        ffi::MODE_NO_SIGNAL => Answer::NoRelation,
        _ => Answer::TrySettings,
    };
    let trust = match summary.trust {
        ffi::TRUST_GOOD => Trust::Good,
        ffi::TRUST_LIMITED => Trust::Limited,
        _ => Trust::None,
    };

    let mut settings: Vec<Setting> = Vec::with_capacity(d);
    for (k, dim) in dims.iter().enumerate() {
        let flags = outcome.dim_flags[k];
        let lengthscale = finite(summary_scale(outcome.lengthscale[k], dim));
        let importance = finite(outcome.importance[k]);
        if flags & ffi::DIM_UNTESTED != 0 {
            notes.push(format!(
                "{} was never changed between trials, so the effect of changing it is unknown.",
                dim.name
            ));
        }
        if flags & (ffi::DIM_SHORT_BOUND | ffi::DIM_LONG_BOUND) != 0 {
            notes.push(format!(
                "{}: the model could not place its length-scale, so its effect is only roughly \
                 known.",
                dim.name
            ));
        }
        settings.push(Setting {
            name: dim.name.clone(),
            lo: dim.rep_lo,
            hi: dim.rep_hi,
            step: dim.step,
            fixed: dim.fixed,
            lengthscale,
            importance,
            untested: flags & ffi::DIM_UNTESTED != 0,
        });
    }

    let suggestions: Vec<Suggestion> = outcome
        .suggestions
        .iter()
        .map(|s| to_suggestion(s, &dims))
        .collect();

    let best = best_trial(&trials, opts.goal);
    let best_so_far = running_best(&trials, opts.goal);
    // The loo arrays follow measured order, not file row order.
    let loo: Vec<LooPoint> = if summary.fit_done == 1 {
        trials
            .iter()
            .filter(|t| t.result.is_some())
            .enumerate()
            .filter_map(|(i, t)| {
                let measured = t.result?;
                Some(LooPoint {
                    trial: t.number,
                    measured,
                    predicted: outcome.loo_mean[i],
                    sd: outcome.loo_sd[i],
                    z: outcome.loo_z[i],
                })
            })
            .collect()
    } else {
        Vec::new()
    };

    let slices = if trust != Trust::None {
        best.as_ref()
            .map(|b| build_slices(&outcome.model, &dims, b))
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    if summary.kappa > 1.3 {
        notes.push(format!(
            "The model's 90 % ranges were widened by {} because it mispredicted held-back trials.",
            fmt3(summary.kappa)
        ));
    }
    if opts.synthetic {
        notes.push(
            "These trials came from the built-in synthetic demo plant, not from a real file."
                .to_string(),
        );
    }

    let col = raw.headers[result_col].clone();
    let verdict = verdict_sentence(
        answer,
        &col,
        opts.goal,
        &suggestions,
        best.as_ref(),
        &summary,
        d,
        n_measured,
        &dims,
    );
    let confidence = confidence_sentence(answer, trust, &col, &summary);

    Ok(Analysis {
        tool_version: env!("CARGO_PKG_VERSION").to_string(),
        input_name: input_name(path),
        sha256: sha.chars().take(12).collect(),
        result_column: col,
        goal: opts.goal,
        seed: opts.seed,
        settings,
        trials,
        n_measured,
        n_planned,
        answer,
        trust,
        verdict,
        confidence,
        suggestions,
        best,
        best_so_far,
        loo,
        slices,
        model: ModelFigures {
            loo_r2: finite(summary.loo_r2),
            loo_rmse: finite(summary.loo_rmse),
            loo_coverage90: finite(summary.loo_coverage90),
            kappa: finite(summary.kappa),
            noise_fraction: finite(summary.noise_fraction),
            evidence: finite(summary.evidence),
            evidence_needed: finite(summary.evidence_needed),
            n_distinct: summary.n_distinct,
            min_trials: summary.min_trials,
            restarts_ok: summary.restarts_ok,
            restarts: summary.restarts,
        },
        notes,
    })
}

/// Name of the first setting missing from row `i`, for a skip note.
fn missing_setting(dims: &[Dim], i: usize) -> String {
    dims.iter()
        .find(|dim| dim.values[i].is_none())
        .map(|dim| dim.name.clone())
        .unwrap_or_else(|| "a setting".to_string())
}

fn dim_names(dims: &[Dim]) -> Vec<String> {
    dims.iter().map(|dim| dim.name.clone()).collect()
}

fn result_col_name(raw: &plantbench::table::Raw, index: usize) -> &str {
    &raw.headers[index]
}

fn pick_result_column(raw: &plantbench::table::Raw, opts: &Options) -> Result<usize, AnalyseError> {
    if let Some(want) = &opts.result {
        return find_column(&raw.headers, want).ok_or_else(|| {
            AnalyseError::Usage(format!(
                "--result \"{want}\" is not a column of this file; the columns are: {}",
                raw.headers.join(", ")
            ))
        });
    }
    let last = raw.headers.len() - 1;
    let comma = raw.decimal == Decimal::Comma;
    let any_number = raw
        .rows
        .iter()
        .any(|row| parse_cell(row.get(last).map(String::as_str), comma).is_some());
    if !any_number {
        return Err(AnalyseError::Data(format!(
            "the last column \"{}\" holds no numbers; name a result column with --result",
            raw.headers[last]
        )));
    }
    Ok(last)
}

fn find_column(headers: &[String], want: &str) -> Option<usize> {
    let want = want.trim();
    headers
        .iter()
        .position(|h| h == want)
        .or_else(|| headers.iter().position(|h| h.eq_ignore_ascii_case(want)))
}

fn parse_cell(cell: Option<&str>, comma: bool) -> Option<f64> {
    plantbench::table::parse_number(cell?, comma).filter(|v| v.is_finite())
}

/// Applies --range, --step and --fix, rejecting unknown names and bad values.
fn apply_user_overrides(dims: &mut [Dim], opts: &Options, found: &str) -> Result<(), AnalyseError> {
    for (name, lo, hi) in &opts.ranges {
        let dim = find_dim(dims, name, "range", found)?;
        if !(lo.is_finite() && hi.is_finite() && lo < hi) {
            return Err(AnalyseError::Usage(format!(
                "the range for {name} must run low to high with finite numbers, it was {lo}:{hi}"
            )));
        }
        dim.lo = *lo;
        dim.hi = *hi;
        dim.rep_lo = *lo;
        dim.rep_hi = *hi;
    }
    for (name, step) in &opts.steps {
        let dim = find_dim(dims, name, "step", found)?;
        if !step.is_finite() || *step <= 0.0 {
            return Err(AnalyseError::Usage(format!(
                "the step for {name} must be a positive number, it was {step}"
            )));
        }
        dim.step = Some(*step);
    }
    for (name, value) in &opts.fixes {
        let dim = find_dim(dims, name, "fix", found)?;
        dim.fixed = Some(*value);
    }
    Ok(())
}

fn find_dim<'a>(
    dims: &'a mut [Dim],
    name: &str,
    flag: &str,
    found: &str,
) -> Result<&'a mut Dim, AnalyseError> {
    let index = find_column(&dim_names(dims), name).ok_or_else(|| {
        AnalyseError::Usage(format!(
            "--{flag} names \"{name}\", which is not a setting column; the settings found are: \
             {found}"
        ))
    })?;
    Ok(&mut dims[index])
}

/// Fills in observed ranges and holds settings the trials never moved.
fn set_ranges(
    dims: &mut [Dim],
    opts: &Options,
    found: &str,
    notes: &mut Vec<String>,
) -> Result<(), AnalyseError> {
    let named_ranges: Vec<&str> = opts.ranges.iter().map(|(n, _, _)| n.as_str()).collect();
    for dim in dims.iter_mut() {
        if dim.lo == 0.0 && dim.hi == 0.0 {
            let (lo, hi) = widen(&dim.values);
            dim.lo = lo;
            dim.hi = hi;
            dim.rep_lo = lo;
            dim.rep_hi = hi;
        }
        let has_range = dim.hi > dim.lo;
        let user_gave_range = named_ranges
            .iter()
            .any(|n| n.eq_ignore_ascii_case(&dim.name));
        if !has_range && !user_gave_range {
            let value = match dim.values.iter().find_map(|v| *v) {
                Some(v) => v,
                None => {
                    return Err(AnalyseError::Data(format!(
                        "the column {} holds no numbers; it cannot be a setting",
                        dim.name
                    )))
                }
            };
            // Scale on a padded window so the held value maps to 0.5 instead
            // of NaN; the reported range stays lo = hi = value.
            let pad = 0.5 * value.abs().max(1.0);
            dim.lo = value - pad;
            dim.hi = value + pad;
            dim.rep_lo = value;
            dim.rep_hi = value;
            dim.fixed = Some(value);
            notes.push(format!(
                "{} never changed between trials, so it is held at {}.",
                dim.name,
                fmt3(value)
            ));
            continue;
        }
        if !has_range {
            return Err(AnalyseError::Usage(format!(
                "{name} has a --range where the low and high are equal; the settings found are: \
                 {found}",
                name = dim.name
            )));
        }
        if let Some(step) = dim.step {
            if step > dim.hi - dim.lo {
                return Err(AnalyseError::Usage(format!(
                    "the step {} for {} is wider than its range {}",
                    fmt3(step),
                    dim.name,
                    fmt3(dim.hi - dim.lo)
                )));
            }
        }
        if let Some(value) = dim.fixed {
            if value < dim.lo || value > dim.hi {
                return Err(AnalyseError::Usage(format!(
                    "the fixed value {value} for {} is outside its range {}:{}",
                    dim.name,
                    fmt3(dim.lo),
                    fmt3(dim.hi)
                )));
            }
        }
    }
    Ok(())
}

/// The range observed in the file, widened 10 % of the spread each side.
fn widen(values: &[Option<f64>]) -> (f64, f64) {
    let nums: Vec<f64> = values.iter().filter_map(|v| *v).collect();
    let lo = nums.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    let hi = nums.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    if hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
        return (lo, lo);
    }
    let pad = 0.1 * (hi - lo);
    (lo - pad, hi + pad)
}

fn check_values_inside_ranges(
    dims: &[Dim],
    result_values: &[Option<f64>],
    n_rows: usize,
) -> Result<(), AnalyseError> {
    for (i, result) in result_values.iter().enumerate().take(n_rows) {
        if result.is_none() {
            continue;
        }
        for dim in dims {
            if let Some(v) = dim.values[i] {
                if v < dim.lo - 1e-9 || v > dim.hi + 1e-9 {
                    return Err(AnalyseError::Data(format!(
                        "{} is {} in trial {}, outside the range {}:{}",
                        dim.name,
                        fmt3(v),
                        i + 1,
                        fmt3(dim.lo),
                        fmt3(dim.hi)
                    )));
                }
            }
        }
    }
    Ok(())
}

fn goal_code(goal: Goal) -> i32 {
    match goal {
        Goal::Minimise => ffi::GOAL_MINIMISE,
        Goal::Maximise => ffi::GOAL_MAXIMISE,
        Goal::Target(_) => ffi::GOAL_TARGET,
    }
}

fn scale(v: f64, lo: f64, hi: f64) -> f64 {
    (v - lo) / (hi - lo)
}

fn unscale(u: f64, lo: f64, hi: f64) -> f64 {
    lo + u * (hi - lo)
}

fn finite(v: f64) -> Option<f64> {
    if v.is_finite() {
        Some(v)
    } else {
        None
    }
}

/// A model length-scale is a share of the range; the Setting keeps that share.
fn summary_scale(lengthscale: f64, _dim: &Dim) -> f64 {
    lengthscale
}

/// Rounds a scaled suggestion back to a real value a machine can dial in.
fn to_suggestion(s: &ffi::Suggested, dims: &[Dim]) -> Suggestion {
    let kind = match s.kind {
        ffi::KIND_UNCERTAINTY => Kind::Uncertainty,
        ffi::KIND_SPACE_FILLING => Kind::SpaceFilling,
        _ => Kind::Improvement,
    };
    let values =
        s.x.iter()
            .zip(dims)
            .map(|(u, dim)| back_to_setting(*u, dim))
            .collect();
    Suggestion {
        values,
        kind,
        predicted: finite(s.mean),
        low: finite(s.lo),
        high: finite(s.hi),
        expected_improvement: finite(s.ei),
    }
}

fn back_to_setting(u: f64, dim: &Dim) -> f64 {
    if let Some(value) = dim.fixed {
        return value;
    }
    let v = unscale(u, dim.lo, dim.hi);
    let snapped = match dim.step {
        Some(step) => round_to_grid(v, dim.lo, step),
        None => round_sig(v, 4).clamp(dim.lo, dim.hi),
    };
    snapped.clamp(dim.lo, dim.hi)
}

/// Nearest value on the grid lo + k*step.
fn round_to_grid(v: f64, lo: f64, step: f64) -> f64 {
    let k = ((v - lo) / step).round();
    lo + k * step
}

/// Rounds to `sig` significant digits.
fn round_sig(v: f64, sig: i32) -> f64 {
    if v == 0.0 || !v.is_finite() {
        return v;
    }
    let exp = v.abs().log10().floor();
    let scale = 10f64.powf(f64::from(sig - 1) - exp);
    (v * scale).round() / scale
}

/// Three significant digits, never scientific notation.
fn fmt3(v: f64) -> String {
    if !v.is_finite() {
        return "not available".to_string();
    }
    if v == 0.0 {
        return "0".to_string();
    }
    let exp = v.abs().log10().floor().clamp(-300.0, 300.0);
    let scale = 10f64.powf(2.0 - exp);
    let rounded = (v * scale).round() / scale;
    let decimals = (2.0 - exp).max(0.0) as usize;
    let mut text = format!("{rounded:.decimals$}");
    if text.contains('.') {
        while text.ends_with('0') {
            text.pop();
        }
        if text.ends_with('.') {
            text.pop();
        }
    }
    text
}

/// Digits after the point in the step, so stepped values print as dialled.
fn step_decimals(step: f64) -> usize {
    let text = format!("{step}");
    match text.split_once('.') {
        Some((_, rest)) if !rest.is_empty() && !rest.contains('e') => rest.len(),
        _ => 0,
    }
}

/// One setting value as the technician would write it.
fn fmt_setting_value(dim: &Dim, v: f64) -> String {
    match dim.step {
        Some(step) => format!("{v:.dec$}", dec = step_decimals(step)),
        None => fmt3(v),
    }
}

fn best_trial(trials: &[Trial], goal: Goal) -> Option<Best> {
    let mut best: Option<(usize, &Vec<f64>, f64)> = None;
    for t in trials.iter().filter(|t| t.result.is_some()) {
        let value = t.result.expect("filtered");
        let better = match &best {
            None => true,
            Some((_, _, b)) => match goal {
                Goal::Minimise => value < *b,
                Goal::Maximise => value > *b,
                Goal::Target(v) => (value - v).abs() < (*b - v).abs(),
            },
        };
        if better {
            best = Some((t.number, &t.values, value));
        }
    }
    best.map(|(number, values, value)| Best {
        trial: number,
        values: values.clone(),
        result: value,
    })
}

fn running_best(trials: &[Trial], goal: Goal) -> Vec<(usize, f64)> {
    let mut out: Vec<(usize, f64)> = Vec::new();
    for t in trials.iter().filter(|t| t.result.is_some()) {
        let value = t.result.expect("filtered");
        let previous = out.last().map(|(_, b)| *b);
        let keep = match previous {
            None => true,
            Some(b) => match goal {
                Goal::Minimise => value < b,
                Goal::Maximise => value > b,
                Goal::Target(v) => (value - v).abs() < (b - v).abs(),
            },
        };
        out.push((
            t.number,
            if keep {
                value
            } else {
                previous.expect("previous best")
            },
        ));
    }
    out
}

fn build_slices(model: &[f64], dims: &[Dim], best: &Best) -> Vec<Slice> {
    let d = dims.len();
    let base: Vec<f64> = dims
        .iter()
        .enumerate()
        .map(|(k, dim)| scale(best.values[k], dim.lo, dim.hi))
        .collect();
    let mut slices = Vec::new();
    for (j, dim) in dims.iter().enumerate() {
        if dim.fixed.is_some() {
            continue;
        }
        let mut points = Vec::with_capacity(SLICE_POINTS * d);
        let mut xs = Vec::with_capacity(SLICE_POINTS);
        for p in 0..SLICE_POINTS {
            let u = p as f64 / (SLICE_POINTS - 1) as f64;
            xs.push(unscale(u, dim.lo, dim.hi));
            for (k, &value) in base.iter().enumerate() {
                points.push(if k == j { u } else { value });
            }
        }
        let Ok(pred) = ffi::predict(model, d, &points) else {
            continue;
        };
        slices.push(Slice {
            setting: j,
            xs,
            mean: pred.mean,
            low: pred.latent_lo,
            high: pred.latent_hi,
        });
    }
    slices
}

fn setting_list(dims: &[Dim], values: &[f64]) -> String {
    dims.iter()
        .zip(values)
        .map(|(dim, v)| format!("{} {}", dim.name, fmt_setting_value(dim, *v)))
        .collect::<Vec<_>>()
        .join(", ")
}

#[allow(clippy::too_many_arguments)]
fn verdict_sentence(
    answer: Answer,
    col: &str,
    goal: Goal,
    suggestions: &[Suggestion],
    best: Option<&Best>,
    summary: &ffi::Summary,
    d: usize,
    n_measured: usize,
    dims: &[Dim],
) -> String {
    let k = suggestions.len();
    match answer {
        Answer::ExploreFirst => format!(
            "Explore first: {} different trials are too few to model {d} settings, at least {} are \
             needed. Try these {k} spread-out settings; no result is predicted for them.",
            summary.n_distinct, summary.min_trials
        ),
        Answer::NoRelation => format!(
            "No relation found between the settings and {col}: the {n_measured} trials look like \
             random scatter, so no prediction is made. Try these {k} spread-out settings to learn \
             more."
        ),
        Answer::TrySettings => {
            let Some(first) = suggestions.first() else {
                return "The model returned no settings this time.".to_string();
            };
            let best_text = best
                .map(|b| fmt3(b.result))
                .unwrap_or_else(|| "not available".to_string());
            if first.kind == Kind::Uncertainty {
                return format!(
                    "No setting is expected to beat {best_text} by much; this trial tests where \
                     the model is least sure."
                );
            }
            let list = setting_list(dims, &first.values);
            match first.predicted {
                Some(p) => {
                    let range = match (first.low, first.high) {
                        (Some(low), Some(high)) => {
                            format!(" (90 % range {} to {})", fmt3(low), fmt3(high))
                        }
                        _ => String::new(),
                    };
                    let aim = match goal {
                        Goal::Target(t) => format!(
                            "aiming at {}; closest trial so far gave {best_text}.",
                            fmt3(t)
                        ),
                        _ => format!("against {best_text} at the best trial so far."),
                    };
                    if k == 1 {
                        format!(
                            "Try these settings next: {list}, expected {col} {}{range}, {aim}",
                            fmt3(p)
                        )
                    } else {
                        format!(
                            "Try these {k} settings next, best first: the first is expected to \
                             give {col} {}{range} {aim}",
                            fmt3(p)
                        )
                    }
                }
                None => format!("Try these settings next: {list}."),
            }
        }
    }
}

fn confidence_sentence(answer: Answer, trust: Trust, col: &str, s: &ffi::Summary) -> String {
    match trust {
        Trust::Good => format!(
            "The model predicted held-back trials well (R2 {}, typical error {rmse} {col}), so \
             its predictions near the tried settings can be relied on.",
            fmt3(s.loo_r2),
            rmse = fmt3(s.loo_rmse)
        ),
        Trust::Limited => format!(
            "The model is only a rough guide (R2 {}, typical error {rmse} {col}): treat predicted \
             values as indications and keep the 90 % ranges in mind.",
            fmt3(s.loo_r2),
            rmse = fmt3(s.loo_rmse)
        ),
        Trust::None if answer == Answer::ExploreFirst => format!(
            "There is no model yet: it needs at least {} different trials.",
            s.min_trials
        ),
        Trust::None => format!(
            "The trials show no relation the model could use (evidence {} against {} needed), so \
             it makes no prediction.",
            fmt3(s.evidence),
            fmt3(s.evidence_needed)
        ),
    }
}

/// File name only, never the whole path.
fn input_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string())
}

fn ffi_error(e: &ffi::Error, col: &str, n_measured: usize, constant: Option<f64>) -> AnalyseError {
    match e {
        ffi::Error::Status { code, .. } if *code == ffi::ERR_CONSTANT => {
            let value = constant.map_or_else(|| "the same value".to_string(), fmt3);
            AnalyseError::NoAnswer(format!(
                "All {n_measured} measured results of {col} are {value}, so nothing can be \
                 learned about the settings. Vary the settings between trials and measure again."
            ))
        }
        ffi::Error::Status { code, .. } if *code == ffi::ERR_NO_CANDIDATE => {
            AnalyseError::NoAnswer(
                "Every allowed setting combination has already been tried. Widen a range, choose \
                 a finer step or free a held setting, then run again."
                    .to_string(),
            )
        }
        ffi::Error::Status { code, text } => {
            AnalyseError::Data(format!("the model library answered {code}: {text}"))
        }
        ffi::Error::LengthMismatch { .. } | ffi::Error::Invalid(_) => {
            AnalyseError::Data(e.to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn tmp_csv(name: &str, content: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!("trialscut-test-{name}-{}", std::process::id()));
        std::fs::write(&path, content).expect("write test csv");
        path
    }

    #[test]
    fn observed_range_widens_by_ten_percent() {
        let (lo, hi) = widen(&[Some(10.0), Some(20.0), None, Some(15.0)]);
        assert!((lo - 9.0).abs() < 1e-9, "lo {lo}");
        assert!((hi - 21.0).abs() < 1e-9, "hi {hi}");
        let (lo, hi) = widen(&[Some(5.0), Some(5.0)]);
        assert_eq!((lo, hi), (5.0, 5.0));
    }

    #[test]
    fn step_rounding_lands_on_the_grid() {
        assert!((round_to_grid(442.4, 300.0, 5.0) - 440.0).abs() < 1e-9);
        assert!((round_to_grid(442.6, 300.0, 5.0) - 445.0).abs() < 1e-9);
        assert!((round_to_grid(22.24, 8.0, 0.5) - 22.0).abs() < 1e-9);
        assert_eq!(step_decimals(0.5), 1);
        assert_eq!(step_decimals(5.0), 0);
        assert_eq!(step_decimals(0.25), 2);
    }

    #[test]
    fn scaling_round_trips() {
        let (lo, hi) = (210.0, 270.0);
        for v in [210.0, 247.0, 270.0, 213.7] {
            let back = unscale(scale(v, lo, hi), lo, hi);
            assert!((back - v).abs() < 1e-9, "{v} -> {back}");
        }
        assert!((round_sig(247.345, 4) - 247.3).abs() < 1e-9);
        assert_eq!(fmt3(1234.5), "1230");
        assert_eq!(fmt3(0.004567), "0.00457");
        assert_eq!(fmt3(440.0), "440");
        assert_eq!(fmt3(f64::NAN), "not available");
    }

    #[test]
    fn unknown_setting_name_is_a_usage_error() {
        let path = tmp_csv(
            "usage.csv",
            "temp (C),scrap (%)\n200,1.0\n210,0.9\n220,0.8\n230,0.7\n240,0.6\n",
        );
        let opts = Options {
            steps: vec![("nope".to_string(), 1.0)],
            ..Options::default()
        };
        let e = analyse(&path, &opts).expect_err("unknown name");
        assert!(matches!(e, AnalyseError::Usage(_)), "{e}");
        assert!(e.to_string().contains("temp (C)"), "{e}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn planned_rows_are_counted_and_not_measured() {
        let path = tmp_csv(
            "planned.csv",
            "temp (C),pressure (bar),scrap (%)\n200,300,1.0\n210,400,0.9\n220,500,0.8\n230,600,\n\
             240,700,\n",
        );
        let opts = Options {
            suggest: 1,
            ..Options::default()
        };
        let a = analyse(&path, &opts).expect("analyse");
        assert_eq!(a.n_measured, 3);
        assert_eq!(a.n_planned, 2);
        assert_eq!(a.trials.len(), 5);
        assert_eq!(a.suggestions.len(), 1);
        // (g) a planned row is never suggested: the planned grid rows are kept
        // away inside the C++ layer, so no suggestion repeats one.
        for s in &a.suggestions {
            for t in a.trials.iter().filter(|t| t.result.is_none()) {
                assert_ne!(
                    planned_key(s, &a.settings),
                    planned_key_trial(t, &a.settings)
                );
            }
        }
        let _ = std::fs::remove_file(&path);
    }

    fn planned_key(s: &Suggestion, settings: &[Setting]) -> Vec<String> {
        s.values
            .iter()
            .zip(settings)
            .map(|(v, _dim)| fmt3(*v))
            .collect()
    }

    fn planned_key_trial(t: &Trial, settings: &[Setting]) -> Vec<String> {
        let _ = settings;
        t.values.iter().map(|v| fmt3(*v)).collect()
    }

    #[test]
    fn text_and_label_columns_are_skipped_with_notes() {
        let path = tmp_csv(
            "skip.csv",
            "trial,note,temp (C),scrap (%)\n1,bad,200,1.0\n2,bad,210,0.9\n3,bad,220,0.8\n",
        );
        let a = analyse(&path, &Options::default()).expect("analyse");
        assert_eq!(a.settings.len(), 1);
        assert_eq!(a.settings[0].name, "temp (C)");
        assert!(
            a.notes
                .iter()
                .any(|n| n.contains("note") && n.contains("no numbers")),
            "{:?}",
            a.notes
        );
        assert!(
            a.notes
                .iter()
                .any(|n| n.contains("trial") && n.contains("row label")),
            "{:?}",
            a.notes
        );
        let _ = std::fs::remove_file(&path);
    }
}
