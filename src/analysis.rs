//! The data model of one run: everything the terminal summary, the JSON and the
//! HTML report are built from. Plain data, no behaviour that needs the library.

use serde::Serialize;

/// What the tool should do with the result column.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(tag = "kind", content = "value", rename_all = "lowercase")]
pub enum Goal {
    Minimise,
    Maximise,
    Target(f64),
}

/// The three answers the tool can give. The verdict sentence says which one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Answer {
    /// A fitted model proposes the settings most likely to beat the best so far.
    TrySettings,
    /// Too few different trials for a model: spread-out exploration points.
    ExploreFirst,
    /// Enough trials, but they show no relation between settings and result.
    NoRelation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Trust {
    None,
    Limited,
    Good,
}

/// Why one suggestion was chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Improvement,
    Uncertainty,
    SpaceFilling,
}

#[derive(Clone, Debug, Serialize)]
pub struct Setting {
    pub name: String,
    /// Range the search may use, in the column's own units.
    pub lo: f64,
    pub hi: f64,
    pub step: Option<f64>,
    /// Value held by `--fix`.
    pub fixed: Option<f64>,
    /// Length-scale as a share of the range; None when the model is not trusted.
    pub lengthscale: Option<f64>,
    /// Share of the total sensitivity, 0..1; None when the model is not trusted.
    pub importance: Option<f64>,
    /// No two trials differ in this setting, so the tool knows nothing about it.
    pub untested: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Trial {
    /// 1-based position among the data rows of the file.
    pub number: usize,
    pub values: Vec<f64>,
    /// None for a planned row without a result.
    pub result: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Suggestion {
    pub values: Vec<f64>,
    pub kind: Kind,
    /// Predicted result and its 90 % interval for one measurement; None for exploration points.
    pub predicted: Option<f64>,
    pub low: Option<f64>,
    pub high: Option<f64>,
    /// Expected improvement over the best so far, in result units.
    pub expected_improvement: Option<f64>,
}

/// One leave-one-out prediction for a measured trial.
#[derive(Clone, Debug, Serialize)]
pub struct LooPoint {
    pub trial: usize,
    pub measured: f64,
    pub predicted: f64,
    pub sd: f64,
    pub z: f64,
}

/// The predicted result along one setting through the best point.
#[derive(Clone, Debug, Serialize)]
pub struct Slice {
    pub setting: usize,
    pub xs: Vec<f64>,
    pub mean: Vec<f64>,
    /// 90 % band of the underlying response (without measurement scatter).
    pub low: Vec<f64>,
    pub high: Vec<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Best {
    pub trial: usize,
    pub values: Vec<f64>,
    pub result: f64,
}

/// Figures about the fitted model; None fields are not available when no model was fitted.
#[derive(Clone, Debug, Serialize)]
pub struct ModelFigures {
    pub loo_r2: Option<f64>,
    pub loo_rmse: Option<f64>,
    pub loo_coverage90: Option<f64>,
    pub kappa: Option<f64>,
    pub noise_fraction: Option<f64>,
    pub evidence: Option<f64>,
    pub evidence_needed: Option<f64>,
    pub n_distinct: usize,
    pub min_trials: usize,
    pub restarts_ok: i32,
    pub restarts: i32,
}

#[derive(Clone, Debug, Serialize)]
pub struct Analysis {
    pub tool_version: String,
    pub input_name: String,
    /// First 12 hex digits of the SHA-256 of the input file.
    pub sha256: String,
    pub result_column: String,
    pub goal: Goal,
    pub seed: u64,
    pub settings: Vec<Setting>,
    pub trials: Vec<Trial>,
    pub n_measured: usize,
    pub n_planned: usize,
    pub answer: Answer,
    pub trust: Trust,
    /// The one verdict sentence, identical in the terminal and in the report.
    pub verdict: String,
    /// One plain sentence on how far the model can be relied on.
    pub confidence: String,
    pub suggestions: Vec<Suggestion>,
    pub best: Option<Best>,
    /// Best measured result so far after each trial that has a result: (trial number, value).
    pub best_so_far: Vec<(usize, f64)>,
    pub loo: Vec<LooPoint>,
    pub slices: Vec<Slice>,
    pub model: ModelFigures,
    /// Plain-language notes: skipped rows, untested settings, flags from the fit.
    pub notes: Vec<String>,
}
