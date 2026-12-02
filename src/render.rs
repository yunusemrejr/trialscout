//! The HTML report of one trialscout run.
//!
//! [`build_report`] turns the finished [`Analysis`] into a
//! `plantbench::report::Report`; nothing here writes HTML by hand, escapes
//! strings or reads a file. The same analysis always builds the same report
//! except for the "Generated" cell, the one value allowed to differ between
//! two runs.

use crate::analysis::{Analysis, Answer, Goal, Kind, Setting, Trust};
use plantbench::report::{
    Band, Bar, BarChart, Block, Cell, Chart, Finding, LineChart, LineSeries, Marker, Report,
    ScatterChart, ScatterGroup, Section, Severity, Table, XAxis,
};
use plantbench::table::format_timestamp;
use std::path::Path;

/// Findings printed above the sections. The report never needs more.
const MAX_FINDINGS: usize = 8;

/// The safety sentence every report must carry, word for word.
const SAFETY: &str = "A suggestion is a proposal. Check every setting against \
    the safety and machine limits of your machine before you run it.";

/// Formats a number with 3 significant digits, plain decimal, never in
/// scientific notation. Non-finite values say so in words instead.
pub(crate) fn num3(value: f64) -> String {
    if !value.is_finite() {
        return "not known".to_string();
    }
    if value == 0.0 {
        return "0".to_string();
    }
    let magnitude = value.abs().log10().floor();
    let scale = 10f64.powf(magnitude - 2.0);
    let rounded = (value / scale).round() * scale;
    let decimals = (2.0 - magnitude).clamp(0.0, 15.0) as usize;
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

/// A share (0..1) as a percentage with the same 3 significant digits.
fn pct(share: f64) -> String {
    if share.is_finite() {
        format!("{} %", num3(share * 100.0))
    } else {
        "not known".to_string()
    }
}

/// How strong the answer is: colour only for the two abnormal answers.
fn verdict_severity(answer: Answer) -> Severity {
    match answer {
        Answer::TrySettings => Severity::Normal,
        Answer::ExploreFirst => Severity::Note,
        Answer::NoRelation => Severity::Warning,
    }
}

/// The finding title that states the answer in one line.
fn answer_title(a: &Analysis) -> String {
    match a.answer {
        Answer::TrySettings => {
            let first_uncertain = a
                .suggestions
                .first()
                .is_some_and(|s| s.kind == Kind::Uncertainty);
            if first_uncertain {
                "Next trial tests where the model is least sure".to_string()
            } else if a.suggestions.len() > 1 {
                format!(
                    "Try these {} settings next, best first",
                    a.suggestions.len()
                )
            } else {
                "Try these settings next".to_string()
            }
        }
        Answer::ExploreFirst => "Explore first: too few different trials".to_string(),
        Answer::NoRelation => {
            format!("No relation found between settings and {}", a.result_column)
        }
    }
}

/// What each kind of suggestion means for the reader, in plain words.
fn why_chosen(kind: Kind) -> &'static str {
    match kind {
        Kind::Improvement => "Largest expected gain",
        Kind::Uncertainty => "Tests the least-known settings",
        Kind::SpaceFilling => "Spreads the next trials across the range",
    }
}

/// The goal as a short phrase a technician writes on a set-up sheet.
fn goal_words(goal: Goal) -> String {
    match goal {
        Goal::Minimise => "as low as possible".to_string(),
        Goal::Maximise => "as high as possible".to_string(),
        Goal::Target(v) => format!("closest to {}", num3(v)),
    }
}

/// Local time of the run, formatted by the kit's timestamp writer.
fn generated_stamp() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as f64)
        .unwrap_or(f64::NAN);
    format_timestamp(now)
}

/// The file name without its path, used in the title and the Input cell.
fn file_name(input: &str) -> String {
    Path::new(input)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| "the input file".to_string())
}

/// The first finding: the answer itself, with best-so-far as its evidence.
fn answer_finding(a: &Analysis) -> Finding {
    let mut facts = Vec::new();
    if let Some(best) = &a.best {
        facts.push((
            format!("Best {}", a.result_column),
            format!("{} at trial {}", num3(best.result), best.trial),
        ));
    }
    if let Some(first) = a.suggestions.first() {
        if let Some(pred) = first.predicted {
            let low = first.low.map(num3).unwrap_or_else(|| "?".to_string());
            let high = first.high.map(num3).unwrap_or_else(|| "?".to_string());
            facts.push((
                "Predicted for suggestion 1, 90 % range".to_string(),
                format!("{} ({} to {})", num3(pred), low, high),
            ));
        }
        if let Some(ei) = first.expected_improvement {
            facts.push(("Expected improvement".to_string(), num3(ei)));
        }
    }
    let meaning = match a.answer {
        Answer::TrySettings => {
            let best_word = a
                .best
                .as_ref()
                .map(|b| num3(b.result))
                .unwrap_or_else(|| "the best result".to_string());
            let uncertain = a
                .suggestions
                .first()
                .is_some_and(|s| s.kind == Kind::Uncertainty);
            if uncertain {
                format!(
                    "The model found no setting clearly better than the {} already achieved, \
                     so it points at the settings whose result it is least sure about. Learning \
                     there is the fastest way to a better prediction next time.",
                    best_word
                )
            } else {
                format!(
                    "The model believes these settings are the best chance of a better {} than \
                     the {} already achieved. Run one of them, write its result into the file \
                     and analyse again.",
                    a.result_column, best_word
                )
            }
        }
        Answer::ExploreFirst => format!(
            "{} different trials cannot describe {} settings yet. The model needs at least {} \
             different trials. The suggestions below spread trials across the whole range, so \
             the next analysis has something to work with.",
            a.model.n_distinct,
            a.settings.len(),
            a.model.min_trials
        ),
        Answer::NoRelation => format!(
            "The model did not find a usable relationship between the settings and {} in these \
             trials. The spread-out suggestions can help gather more evidence; they do not \
             predict an improvement.",
            a.result_column
        ),
    };
    Finding {
        severity: verdict_severity(a.answer),
        title: answer_title(a),
        facts,
        meaning,
        charts: vec![Chart::Line(best_so_far_chart(a))],
    }
}

/// The running best result against trial number.
fn best_so_far_chart(a: &Analysis) -> LineChart {
    let mut markers = Vec::new();
    if let Some(best) = &a.best {
        markers.push(Marker {
            x: best.trial as f64,
            label: "Best trial".to_string(),
            severity: Severity::Note,
        });
    }
    LineChart {
        title: format!("Best {} so far, trial by trial", a.result_column),
        y_label: a.result_column.clone(),
        x_axis: XAxis::Number("Trial".to_string()),
        series: vec![LineSeries {
            name: "Best so far".to_string(),
            x: a.best_so_far.iter().map(|(n, _)| *n as f64).collect(),
            y: a.best_so_far.iter().map(|(_, v)| *v).collect(),
            step: true,
            emphasis: Severity::Normal,
        }],
        markers,
        ..Default::default()
    }
}

/// The importance ranking, with untested settings named in the text.
fn importance_finding(a: &Analysis) -> Finding {
    let mut bars: Vec<Bar> = Vec::new();
    let mut untested: Vec<&str> = Vec::new();
    for s in &a.settings {
        if s.untested {
            untested.push(&s.name);
            continue;
        }
        if let Some(share) = s.importance {
            bars.push(Bar {
                label: s.name.clone(),
                value: share * 100.0,
                emphasis: Severity::Normal,
            });
        }
    }
    bars.sort_by(|x, y| y.value.total_cmp(&x.value));
    let top = bars.first().map(|b| b.label.clone());
    let mut meaning = match &top {
        Some(name) => format!(
            "The bars compare the model's estimated sensitivity to each setting across its \
             range. {} ranks highest; this is a guide, not proof of cause and effect.",
            name
        ),
        None => format!(
            "The model could not rank the settings against each other, so it measured only \
             how much each one on its own moves {}.",
            a.result_column
        ),
    };
    if !untested.is_empty() {
        meaning.push_str(&format!(
            " {} never changed between trials, so the model knows nothing about {}.",
            untested.join(", "),
            if untested.len() == 1 {
                "changing it"
            } else {
                "changing them"
            }
        ));
    }
    let mut facts = vec![
        (
            "Settings ranked".to_string(),
            a.settings
                .iter()
                .filter(|s| s.importance.is_some())
                .count()
                .to_string(),
        ),
        ("Scale".to_string(), "relative sensitivity, %".to_string()),
    ];
    if let Some(best) = &a.best {
        facts.push((
            "At the best trial".to_string(),
            format!("{} at trial {}", num3(best.result), best.trial),
        ));
    }
    Finding {
        severity: Severity::Normal,
        title: "Which settings matter most".to_string(),
        facts,
        meaning,
        charts: vec![Chart::Bars(BarChart {
            title: "Relative sensitivity of settings".to_string(),
            value_label: "Relative sensitivity (%)".to_string(),
            bars,
        })],
    }
}

/// The leave-one-out scatter: predicted against measured, with the diagonal.
fn loo_finding(a: &Analysis) -> Finding {
    let mut facts = Vec::new();
    if let Some(r2) = a.model.loo_r2 {
        facts.push(("R2".to_string(), num3(r2)));
    }
    if let Some(rmse) = a.model.loo_rmse {
        facts.push((format!("Typical error ({})", a.result_column), num3(rmse)));
    }
    if let Some(cov) = a.model.loo_coverage90 {
        facts.push(("Inside own 90 % range".to_string(), pct(cov)));
    }
    let mut meaning =
        "Each trial was hidden in turn and predicted from the others, keeping the model \
         parameters fitted on all trials. This makes the check somewhat optimistic. A point on \
         the diagonal means the prediction matched the measurement."
            .to_string();
    if a.answer == Answer::NoRelation {
        if let (Some(e), Some(needed)) = (a.model.evidence, a.model.evidence_needed) {
            meaning.push_str(&format!(
                " The trials gave a relation strength of {} against the {} the model needs, so \
                 the points sit scattered instead of along the line, and no better setting can \
                 be promised.",
                num3(e),
                num3(needed)
            ));
        }
    }
    let groups = vec![ScatterGroup {
        name: "Held-back trials".to_string(),
        x: a.loo.iter().map(|p| p.measured).collect(),
        y: a.loo.iter().map(|p| p.predicted).collect(),
        emphasis: Severity::Normal,
    }];
    Finding {
        severity: if a.answer == Answer::NoRelation {
            Severity::Warning
        } else {
            Severity::Normal
        },
        title: "How well the model predicted held-back trials".to_string(),
        facts,
        meaning,
        charts: vec![Chart::Scatter(ScatterChart {
            title: format!("Predicted against measured {}", a.result_column),
            x_label: format!("Measured {}", a.result_column),
            y_label: format!("Predicted {}", a.result_column),
            x_axis: XAxis::Number(String::new()),
            groups,
            lines: vec![(1.0, 0.0, "Predicted = measured".to_string())],
            levels: Vec::new(),
        })],
    }
}

/// One slice: predicted result through the best trial, band and tried points.
fn slice_chart(
    a: &Analysis,
    setting: &Setting,
    xs: Vec<f64>,
    mean: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
) -> LineChart {
    let markers = a
        .trials
        .iter()
        .filter(|t| t.result.is_some())
        .filter_map(|t| {
            t.values
                .get(setting_index(a, setting))
                .filter(|v| v.is_finite())
                .map(|v| Marker {
                    x: *v,
                    label: String::new(),
                    severity: Severity::Normal,
                })
        })
        .collect();
    LineChart {
        title: format!("Effect of {} on {}", setting.name, a.result_column),
        y_label: a.result_column.clone(),
        x_axis: XAxis::Number(setting.name.clone()),
        series: vec![LineSeries {
            name: format!("Predicted {}", a.result_column),
            x: xs.clone(),
            y: mean,
            step: false,
            emphasis: Severity::Normal,
        }],
        bands: vec![Band {
            name: "90 % range".to_string(),
            x: xs,
            lo,
            hi,
        }],
        markers,
        spans: Vec::new(),
        levels: Vec::new(),
    }
}

fn setting_index(a: &Analysis, setting: &Setting) -> usize {
    a.settings
        .iter()
        .position(|s| s.name == setting.name)
        .unwrap_or(usize::MAX)
}

/// The suggestion table: one row per suggestion, settings filled in.
fn suggestions_section(a: &Analysis) -> Section {
    let mut headers: Vec<String> = vec!["#".to_string()];
    headers.extend(a.settings.iter().map(|s| s.name.clone()));
    headers.push(format!("Predicted {}", a.result_column));
    headers.push("90 % range".to_string());
    headers.push("Why chosen".to_string());
    let rows = a
        .suggestions
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let mut row = vec![Cell::Num((i + 1) as f64, 0)];
            for v in &s.values {
                row.push(Cell::Text(num3(*v)));
            }
            row.push(match s.predicted {
                Some(p) => Cell::Text(num3(p)),
                None => Cell::Text("not predicted".to_string()),
            });
            row.push(match (s.low, s.high) {
                (Some(lo), Some(hi)) => Cell::Text(format!("{} to {}", num3(lo), num3(hi))),
                _ => Cell::Text(String::new()),
            });
            row.push(Cell::Text(why_chosen(s.kind).to_string()));
            row
        })
        .collect();
    let mut blocks = vec![Block::Text(format!(
        "Run one of these rows, measure {}, add the row to your file and analyse again. \
         Values are already rounded to the allowed steps.",
        a.result_column
    ))];
    if a.answer == Answer::ExploreFirst || a.answer == Answer::NoRelation {
        blocks.push(Block::Text(
            "No result is predicted for these rows: their job is to teach the model, not to \
             claim a win."
                .to_string(),
        ));
    }
    blocks.push(Block::Table(Table { headers, rows }));
    Section {
        title: "Suggested settings".to_string(),
        blocks,
    }
}

/// The slices section, one figure per free setting.
fn slices_section(a: &Analysis) -> Section {
    let mut blocks = vec![Block::Text(format!(
        "Each curve shows the predicted {} when only that setting changes, all others held at \
         the best trial. The shaded band is the model's 90 % range, where the true curve is \
         expected to lie. Thin vertical lines mark settings a trial actually tested, so a flat \
         or band-only stretch is the model guessing between tried points.",
        a.result_column
    ))];
    for slice in &a.slices {
        if let Some(setting) = a.settings.get(slice.setting) {
            let n = slice.xs.len().min(slice.mean.len());
            let xs: Vec<f64> = slice.xs.iter().copied().take(n).collect();
            let mean: Vec<f64> = slice.mean.iter().copied().take(n).collect();
            let lo: Vec<f64> = slice.low.iter().copied().take(n).collect();
            let hi: Vec<f64> = slice.high.iter().copied().take(n).collect();
            blocks.push(Block::Chart(Chart::Line(slice_chart(
                a, setting, xs, mean, lo, hi,
            ))));
        }
    }
    Section {
        title: "How each setting moves the result".to_string(),
        blocks,
    }
}

/// The full trial table, with the best trial marked.
fn trials_section(a: &Analysis) -> Section {
    let mut headers: Vec<String> = vec!["Trial".to_string()];
    headers.extend(a.settings.iter().map(|s| s.name.clone()));
    headers.push(a.result_column.clone());
    headers.push("Note".to_string());
    let rows = a
        .trials
        .iter()
        .map(|t| {
            let mut row = vec![Cell::Num(t.number as f64, 0)];
            for v in &t.values {
                row.push(Cell::Text(num3(*v)));
            }
            row.push(match t.result {
                Some(r) => Cell::Text(num3(r)),
                None => Cell::Text("planned, not run".to_string()),
            });
            row.push(match &a.best {
                Some(b) if b.trial == t.number => {
                    Cell::Mark(Severity::Normal, "best so far".to_string())
                }
                _ => Cell::Text(String::new()),
            });
            row
        })
        .collect();
    Section {
        title: "All trials in the file".to_string(),
        blocks: vec![Block::Table(Table { headers, rows })],
    }
}

/// "How this was worked out": plain method sentences plus the parameters.
fn method_section(a: &Analysis) -> Section {
    let mut sentences = vec![format!(
        "The tool read {} measured trials from {} and treated {} as the result to make {}.",
        a.n_measured,
        file_name(&a.input_name),
        a.result_column,
        goal_words(a.goal)
    )];
    sentences.push(
        "It fitted a Gaussian process model over the settings, a smooth surface that passes \
         near every trial and widens where trials are far apart, then ranked possible settings \
         by expected improvement, the gain each one is likely to bring over the best trial so \
         far."
            .to_string(),
    );
    if !a.loo.is_empty() {
        sentences.push(
            "The scatter compares each trial with a prediction made without that trial, using \
             model parameters fitted on all trials. This check can be optimistic."
                .to_string(),
        );
    }
    if a.answer == Answer::ExploreFirst || a.answer == Answer::NoRelation {
        sentences.push(
            "This run answers with spread-out trials instead of a prediction: they are chosen \
             to cover the ranges evenly, where a future model learns the most."
                .to_string(),
        );
    }
    sentences.push(format!(
        "The random seed was {}, so the same file always gives the same answer.",
        a.seed
    ));
    let mut parameters = vec![
        ("Kernel".to_string(), "Matern 5/2".to_string()),
        ("Seed".to_string(), a.seed.to_string()),
        (
            "Fitting restarts".to_string(),
            format!("{} of {}", a.model.restarts_ok, a.model.restarts),
        ),
    ];
    if let Some(kappa) = a.model.kappa {
        parameters.push(("90 % widening factor".to_string(), num3(kappa)));
    }
    if let Some(nf) = a.model.noise_fraction {
        parameters.push(("Measured noise share".to_string(), pct(nf)));
    }
    let mut blocks: Vec<Block> = sentences.into_iter().map(Block::Text).collect();
    blocks.push(Block::Facts(parameters));
    Section {
        title: "How this was worked out".to_string(),
        blocks,
    }
}

/// "What this means": the confidence sentence, the reader's next move and
/// the safety sentence.
fn meaning_section(a: &Analysis) -> Section {
    let mut blocks = vec![
        Block::Text(a.confidence.clone()),
        Block::Text(
            "Write the result of the trial you run into the same file and analyse it again. \
             Each new trial makes the next suggestion better."
                .to_string(),
        ),
        Block::Text(SAFETY.to_string()),
    ];
    blocks.retain(|b| match b {
        Block::Text(t) => !t.is_empty(),
        _ => true,
    });
    Section {
        title: "What this means".to_string(),
        blocks,
    }
}

/// "What the tool could not judge": the notes from the run.
fn notes_section(a: &Analysis) -> Section {
    let mut blocks: Vec<Block> = a.notes.iter().cloned().map(Block::Text).collect();
    if blocks.is_empty() {
        blocks.push(Block::Text(
            "Nothing was skipped or left out of this analysis.".to_string(),
        ));
    }
    Section {
        title: "What the tool could not judge".to_string(),
        blocks,
    }
}

/// Every technical term the report uses, explained for a first-time reader.
fn add_glossary(report: Report) -> Report {
    let terms = [
        (
            "Gaussian process model",
            "A smooth guess of how the result depends on the settings. It passes near the \
             trials you ran and admits its uncertainty where you did not.",
        ),
        (
            "Expected improvement",
            "How much better than the best trial so far the model thinks a setting can give, \
             counted with how unsure the model is.",
        ),
        (
            "90 % range",
            "The span of results the model expects to be right about nine times out of ten \
             for one new trial. A wide range means the model is guessing.",
        ),
        (
            "Length-scale",
            "How far a setting must move before the result changes noticeably. A short \
             length-scale means small setting changes already matter.",
        ),
        (
            "Leave-one-out",
            "A honesty check for the model: each trial is hidden, the model is fitted on the \
             rest and asked to predict the hidden one.",
        ),
        (
            "Exploration points",
            "Trials chosen to teach the model where it knows least or to cover the range, \
             not to win on the spot.",
        ),
        (
            "Noise",
            "The part of the result that changes between repeated identical trials, from \
             measurement scatter and small disturbances.",
        ),
        (
            "R2",
            "How well the model's held-back predictions match the real trials. 1 is perfect, \
             0 is no better than always guessing the average, below 0 is worse than guessing.",
        ),
        (
            "Importance",
            "The model's relative sensitivity to a setting across its range, compared with \
             the other settings. This is not proof of causation.",
        ),
    ];
    let mut report = report;
    for (term, meaning) in terms {
        report = report.glossary(term, meaning);
    }
    report
}

/// Builds the complete report object from a finished analysis. Pure except
/// for the Generated timestamp.
pub fn build_report(a: &Analysis) -> Report {
    let subject = file_name(&a.input_name);
    let version = if a.tool_version.is_empty() {
        env!("CARGO_PKG_VERSION").to_string()
    } else {
        a.tool_version.clone()
    };
    let mut report = Report::new("trialscout", &version)
        .title(&format!("Trial analysis of {subject}"))
        .meta("Input", &subject)
        .meta(
            "Rows",
            &format!("{} measured, {} planned", a.n_measured, a.n_planned),
        )
        .meta("Generated", &generated_stamp())
        .meta("SHA-256", &a.sha256)
        .verdict(verdict_severity(a.answer), &a.verdict);

    let mut findings = vec![answer_finding(a)];
    if a.trust != Trust::None && a.settings.iter().any(|s| s.importance.is_some()) {
        findings.push(importance_finding(a));
    }
    if !a.loo.is_empty() {
        findings.push(loo_finding(a));
    }
    for finding in findings.into_iter().take(MAX_FINDINGS) {
        report = report.finding(finding);
    }

    report = report.section(suggestions_section(a));
    if a.trust != Trust::None && !a.slices.is_empty() {
        report = report.section(slices_section(a));
    }
    report = report.section(trials_section(a));
    report = report.section(method_section(a));
    report = report.section(meaning_section(a));
    report = report.section(notes_section(a));
    add_glossary(report)
}

/// Renders the report and writes it to `path`.
pub fn write_report(a: &Analysis, path: &Path) -> Result<(), String> {
    build_report(a)
        .write(path)
        .map_err(|e| format!("could not write the report to {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{Best, LooPoint, ModelFigures, Slice, Suggestion, Trial};

    fn settings() -> Vec<Setting> {
        vec![
            Setting {
                name: "Melt temperature (C)".to_string(),
                lo: 210.0,
                hi: 270.0,
                step: Some(1.0),
                fixed: None,
                lengthscale: Some(0.4),
                importance: Some(0.62),
                untested: false,
            },
            Setting {
                name: "Holding pressure (bar)".to_string(),
                lo: 300.0,
                hi: 700.0,
                step: Some(5.0),
                fixed: None,
                lengthscale: Some(0.9),
                importance: Some(0.38),
                untested: false,
            },
        ]
    }

    fn model(n_distinct: usize, min_trials: usize) -> ModelFigures {
        ModelFigures {
            loo_r2: Some(0.74),
            loo_rmse: Some(0.31),
            loo_coverage90: Some(0.86),
            kappa: Some(1.0),
            noise_fraction: Some(0.12),
            evidence: Some(4.1),
            evidence_needed: Some(3.0),
            n_distinct,
            min_trials,
            restarts_ok: 4,
            restarts: 4,
        }
    }

    fn make(answer: Answer) -> Analysis {
        let (verdict, confidence, trust) = match answer {
            Answer::TrySettings => (
                "Try these settings next: Melt temperature (C) 246 (90 % range 2.4 to 3.1), \
                 expected Scrap (%) 2.7 (90 % range 2.4 to 3.1), against 3.4 at the best trial \
                 so far."
                    .to_string(),
                "The model predicted held-back trials well (R2 0.74, typical error 0.31 Scrap \
                 (%)), so its predictions near the tried settings can be relied on."
                    .to_string(),
                Trust::Good,
            ),
            Answer::ExploreFirst => (
                "Explore first: 4 different trials are too few to model 2 settings, at least \
                 10 are needed. Try these 2 spread-out settings; no result is predicted for \
                 them."
                    .to_string(),
                "There is no model yet: it needs at least 10 different trials.".to_string(),
                Trust::None,
            ),
            Answer::NoRelation => (
                "No relation found between the settings and Scrap (%): the 14 trials look like \
                 random scatter, so no prediction is made. Try these 2 spread-out settings to \
                 learn more."
                    .to_string(),
                "The trials show no relation the model could use (evidence 1.2 against 3.0 \
                 needed), so it makes no prediction."
                    .to_string(),
                Trust::None,
            ),
        };
        let trials = vec![
            Trial {
                number: 1,
                values: vec![220.0, 350.0],
                result: Some(9.4),
            },
            Trial {
                number: 2,
                values: vec![240.0, 450.0],
                result: Some(3.4),
            },
            Trial {
                number: 3,
                values: vec![260.0, 640.0],
                result: Some(6.1),
            },
        ];
        let measured: Vec<(usize, f64)> = trials
            .iter()
            .filter_map(|t| t.result.map(|r| (t.number, r)))
            .collect();
        let mut best_so_far: Vec<(usize, f64)> = Vec::new();
        let mut running = f64::INFINITY;
        for (n, r) in measured {
            running = running.min(r);
            best_so_far.push((n, running));
        }
        let suggestion = Suggestion {
            values: vec![246.0, 440.0],
            kind: if answer == Answer::TrySettings {
                Kind::Improvement
            } else {
                Kind::SpaceFilling
            },
            predicted: if answer == Answer::TrySettings {
                Some(2.7)
            } else {
                None
            },
            low: if answer == Answer::TrySettings {
                Some(2.4)
            } else {
                None
            },
            high: if answer == Answer::TrySettings {
                Some(3.1)
            } else {
                None
            },
            expected_improvement: if answer == Answer::TrySettings {
                Some(0.6)
            } else {
                None
            },
        };
        let loo = if answer == Answer::TrySettings || answer == Answer::NoRelation {
            vec![
                LooPoint {
                    trial: 1,
                    measured: 9.4,
                    predicted: 8.8,
                    sd: 0.5,
                    z: -1.1,
                },
                LooPoint {
                    trial: 2,
                    measured: 3.4,
                    predicted: 4.0,
                    sd: 0.5,
                    z: 1.3,
                },
                LooPoint {
                    trial: 3,
                    measured: 6.1,
                    predicted: 5.6,
                    sd: 0.5,
                    z: -0.9,
                },
            ]
        } else {
            Vec::new()
        };
        let slices = if trust != Trust::None {
            vec![Slice {
                setting: 0,
                xs: (0..60).map(|i| 210.0 + i as f64).collect(),
                mean: (0..60).map(|i| 9.0 - i as f64 * 0.1).collect(),
                low: (0..60).map(|i| 8.5 - i as f64 * 0.1).collect(),
                high: (0..60).map(|i| 9.5 - i as f64 * 0.1).collect(),
            }]
        } else {
            Vec::new()
        };
        Analysis {
            tool_version: "0.1.0".to_string(),
            input_name: "/data/trials.csv".to_string(),
            sha256: "a1b2c3d4e5f6".to_string(),
            result_column: "Scrap (%)".to_string(),
            goal: Goal::Minimise,
            seed: 7,
            settings: settings(),
            trials,
            n_measured: 3,
            n_planned: 0,
            answer,
            trust,
            verdict,
            confidence,
            suggestions: vec![suggestion],
            best: Some(Best {
                trial: 2,
                values: vec![240.0, 450.0],
                result: 3.4,
            }),
            best_so_far,
            loo,
            slices,
            model: model(
                if answer == Answer::ExploreFirst {
                    4
                } else {
                    14
                },
                10,
            ),
            notes: vec!["Date column was skipped: it is not a setting.".to_string()],
        }
    }

    /// Every report must show the verdict, the safety sentence and the terms.
    fn check(answer: Answer) -> String {
        let a = make(answer);
        let html = build_report(&a).render();
        assert!(html.contains(&a.verdict), "verdict missing for {answer:?}");
        assert!(
            html.contains(SAFETY),
            "safety sentence missing for {answer:?}"
        );
        assert!(
            html.contains(&a.confidence),
            "confidence sentence missing for {answer:?}"
        );
        for (term, _) in [
            ("Gaussian process model", ""),
            ("Expected improvement", ""),
            ("90 % range", ""),
            ("Length-scale", ""),
            ("Leave-one-out", ""),
            ("Exploration points", ""),
            ("Noise", ""),
        ] {
            assert!(html.contains(term), "glossary term {term} missing");
        }
        assert!(!html.contains("<script>"));
        assert!(html.contains("a1b2c3d4e5f6"));
        assert!(html.contains("Trial analysis of trials.csv"));
        html
    }

    #[test]
    fn try_settings_verdict_is_plain() {
        let html = check(Answer::TrySettings);
        assert!(html.contains("<section class='verdict normal'"));
        assert!(html.contains("Try these settings next"));
        assert!(html.contains("Best Scrap (%) so far, trial by trial"));
        assert!(html.contains("Relative sensitivity of settings"));
        assert!(html.contains("Predicted = measured"));
        assert!(html.contains("Effect of Melt temperature (C) on Scrap (%)"));
        assert!(html.contains("best so far"));
    }

    #[test]
    fn explore_first_is_noted_and_titled_differently() {
        let html = check(Answer::ExploreFirst);
        assert!(html.contains("<section class='verdict note'"));
        assert!(html.contains("Explore first: too few different trials"));
        assert!(
            html.contains("no result is predicted for these rows")
                || html.contains("No result is predicted for these rows")
        );
        assert!(!html.contains("Predicted = measured"));
    }

    #[test]
    fn no_relation_is_warned_and_titled_differently() {
        let html = check(Answer::NoRelation);
        assert!(html.contains("<section class='verdict warning'"));
        assert!(html.contains("No relation found between settings and Scrap (%)"));
        assert!(html.contains("Predicted = measured"));
    }

    #[test]
    fn three_answers_look_different() {
        let a = build_report(&make(Answer::TrySettings)).render();
        let b = build_report(&make(Answer::ExploreFirst)).render();
        let c = build_report(&make(Answer::NoRelation)).render();
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_ne!(b, c);
    }

    #[test]
    fn numbers_are_three_significant_digits_no_exponent() {
        assert_eq!(num3(123_456.0), "123000");
        assert_eq!(num3(1.2345), "1.23");
        assert_eq!(num3(0.0004567), "0.000457");
        assert_eq!(num3(3.0), "3");
        assert_eq!(num3(0.0), "0");
        assert_eq!(num3(-2.514e-4), "-0.000251");
        assert_eq!(num3(f64::NAN), "not known");
        assert!(!num3(1e21).contains('e'));
        assert_eq!(pct(0.86), "86 %");
    }

    #[test]
    fn empty_analysis_still_renders() {
        let mut a = make(Answer::ExploreFirst);
        a.best_so_far.clear();
        a.best = None;
        a.notes.clear();
        let html = build_report(&a).render();
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.ends_with("</html>"));
        assert!(html.contains("Nothing was skipped or left out"));
        assert!(html.contains(SAFETY));
    }
}
