//! Safe Rust wrappers for the C++ learning layer in `ml/trialscout_ml.h`.
//!
//! This module is the only place in the crate that uses `unsafe`. Every
//! pointer handed to the kernels addresses a checked, contiguous slice, and
//! every output buffer is allocated and zeroed by the wrapper before the
//! call, so a rejected input never lets Rust read uninitialised memory.
//! All length relations (x against n by d, y against n, planned rows against
//! d, step and fixed against d, output sizes from `ts_model_len`) are
//! verified in Rust BEFORE the FFI call.
//!
//! The structs mirror `ml/trialscout_ml.h` field for field; the C types map
//! as size_t -> usize, int32_t -> i32, uint64_t -> u64, pointers to doubles
//! -> `*const/*mut f64`, int32_t pointers -> `*mut i32`.

use std::ffi::{c_char, CStr};

/// `TS_GOAL_MINIMISE`.
pub(crate) const GOAL_MINIMISE: i32 = 0;
/// `TS_GOAL_MAXIMISE`.
pub(crate) const GOAL_MAXIMISE: i32 = 1;
/// `TS_GOAL_TARGET`.
pub(crate) const GOAL_TARGET: i32 = 2;

/// `TS_MODE_FEW_TRIALS`: space-filling points, too few distinct trials.
pub(crate) const MODE_FEW_TRIALS: i32 = 1;
/// `TS_MODE_NO_SIGNAL`: space-filling points, no relation found.
pub(crate) const MODE_NO_SIGNAL: i32 = 2;

/// `TS_TRUST_LIMITED`.
pub(crate) const TRUST_LIMITED: i32 = 1;
/// `TS_TRUST_GOOD: i32 = 2`.
pub(crate) const TRUST_GOOD: i32 = 2;

/// `TS_KIND_UNCERTAINTY`.
pub(crate) const KIND_UNCERTAINTY: i32 = 1;
/// `TS_KIND_SPACE_FILLING`.
pub(crate) const KIND_SPACE_FILLING: i32 = 2;

/// Bit of `dim_flags`: never varied among the trials.
pub(crate) const DIM_UNTESTED: i32 = 2;
/// Bit of `dim_flags`: length-scale at its lower bound.
pub(crate) const DIM_SHORT_BOUND: i32 = 4;
/// Bit of `dim_flags`: length-scale at its upper bound.
pub(crate) const DIM_LONG_BOUND: i32 = 8;

/// `TS_ERR_CONSTANT`: every measured result is identical.
pub(crate) const ERR_CONSTANT: i32 = 3;
/// `TS_ERR_NO_CANDIDATE`: every admissible setting has been tried.
pub(crate) const ERR_NO_CANDIDATE: i32 = 6;

/// `TS_MAX_DIMS`.
pub(crate) const MAX_DIMS: usize = 32;
/// `TS_MAX_TRIALS`.
pub(crate) const MAX_TRIALS: usize = 300;
/// `TS_MAX_SUGGEST`.
pub(crate) const MAX_SUGGEST: usize = 5;

/// Why a wrapper did not produce a value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Error {
    /// Two inputs that must line up element by element differ in length.
    /// `what` names the pair.
    LengthMismatch {
        what: &'static str,
        expected: usize,
        found: usize,
    },
    /// A parameter is outside the range the header documents.
    Invalid(&'static str),
    /// A kernel returned a non-zero status. `text` is `ts_status_text`.
    Status { code: i32, text: String },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LengthMismatch {
                what,
                expected,
                found,
            } => write!(f, "{what}: expected {expected} values, found {found}"),
            Self::Invalid(what) => write!(f, "invalid argument: {what}"),
            Self::Status { code, text } => {
                write!(f, "the model library answered {code}: {text}")
            }
        }
    }
}

impl std::error::Error for Error {}

/// Layout of `ts_inputs` in `ml/trialscout_ml.h`.
#[repr(C)]
struct RawInputs {
    seed: u64,
    n_trials: usize,
    n_planned: usize,
    n_dims: usize,
    n_suggest: usize,
    x: *const f64,
    y: *const f64,
    x_planned: *const f64,
    step: *const f64,
    fixed: *const f64,
    target: f64,
    goal: i32,
    reserved: i32,
}

/// Layout of `ts_summary` in `ml/trialscout_ml.h`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawSummary {
    y_mean: f64,
    y_sd: f64,
    signal_var: f64,
    noise_var: f64,
    noise_fraction: f64,
    loo_r2: f64,
    loo_rmse: f64,
    loo_coverage90: f64,
    kappa: f64,
    evidence: f64,
    evidence_needed: f64,
    log_likelihood: f64,
    jitter: f64,
    max_ei: f64,
    best_model_value: f64,
    best_model_index: usize,
    n_distinct: usize,
    min_trials: usize,
    n_suggested: usize,
    mode: i32,
    trust: i32,
    fit_done: i32,
    restarts_ok: i32,
    restarts: i32,
    reserved: i32,
}

/// Layout of `ts_outputs` in `ml/trialscout_ml.h`.
#[repr(C)]
struct RawOutputs {
    summary: *mut RawSummary,
    suggest_x: *mut f64,
    suggest_mean: *mut f64,
    suggest_lo: *mut f64,
    suggest_hi: *mut f64,
    suggest_ei: *mut f64,
    suggest_kind: *mut i32,
    lengthscale: *mut f64,
    importance: *mut f64,
    dim_flags: *mut i32,
    loo_mean: *mut f64,
    loo_sd: *mut f64,
    loo_z: *mut f64,
    model: *mut f64,
    model_len: usize,
}

unsafe extern "C" {
    fn ts_model_len(n_trials: usize, n_dims: usize) -> usize;
    fn ts_run(input: *const RawInputs, output: *const RawOutputs) -> i32;
    fn ts_predict(
        model: *const f64,
        model_len: usize,
        x: *const f64,
        m: usize,
        mean: *mut f64,
        latent_lo: *mut f64,
        latent_hi: *mut f64,
        obs_lo: *mut f64,
        obs_hi: *mut f64,
    ) -> i32;
    fn ts_status_text(status: i32) -> *const c_char;
}

/// A readable name for a status code from `ts_status_text`.
pub(crate) fn status_text(code: i32) -> String {
    let ptr = unsafe { ts_status_text(code) };
    if ptr.is_null() {
        return "unknown status".to_string();
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

fn is_null_or_len(values: &[f64], want: usize, what: &'static str) -> Result<(), Error> {
    if !values.is_empty() && values.len() != want {
        return Err(Error::LengthMismatch {
            what,
            expected: want,
            found: values.len(),
        });
    }
    Ok(())
}

/// The summary of a run, as plain Rust data.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Summary {
    pub noise_fraction: f64,
    pub loo_r2: f64,
    pub loo_rmse: f64,
    pub loo_coverage90: f64,
    pub kappa: f64,
    pub evidence: f64,
    pub evidence_needed: f64,
    pub n_distinct: usize,
    pub min_trials: usize,
    pub mode: i32,
    pub trust: i32,
    pub fit_done: i32,
    pub restarts_ok: i32,
    pub restarts: i32,
}

/// One suggestion in scaled 0..1 coordinates, with its raw diagnostics.
#[derive(Clone, Debug)]
pub(crate) struct Suggested {
    pub x: Vec<f64>,
    pub mean: f64,
    pub lo: f64,
    pub hi: f64,
    pub ei: f64,
    pub kind: i32,
}

/// Everything one `ts_run` writes back, as owned Rust data.
#[derive(Clone, Debug)]
pub(crate) struct Outcome {
    pub summary: Summary,
    /// `summary.n_suggested` entries, at most the requested count.
    pub suggestions: Vec<Suggested>,
    pub lengthscale: Vec<f64>,
    pub importance: Vec<f64>,
    pub dim_flags: Vec<i32>,
    /// One entry per measured trial, in input order.
    pub loo_mean: Vec<f64>,
    pub loo_sd: Vec<f64>,
    pub loo_z: Vec<f64>,
    /// The trained model buffer, `model_len(n_trials, n_dims)` doubles.
    pub model: Vec<f64>,
}

/// Doubles a model buffer needs for `n_trials` rows and `n_dims` settings.
pub(crate) fn model_len(n_trials: usize, n_dims: usize) -> usize {
    unsafe { ts_model_len(n_trials, n_dims) }
}

/// Runs one full job. `x` holds the measured trial settings (row-major,
/// `n_trials * n_dims`), `y` their results, `x_planned` rows without a
/// result (may be empty), `step` and `fixed` one value per setting and may
/// be empty to mean "none". All lengths are checked before the call.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    seed: u64,
    goal: i32,
    target: f64,
    n_dims: usize,
    n_suggest: usize,
    x: &[f64],
    y: &[f64],
    x_planned: &[f64],
    step: &[f64],
    fixed: &[f64],
) -> Result<Outcome, Error> {
    let n_trials = y.len();
    if n_dims == 0 || n_dims > MAX_DIMS {
        return Err(Error::Invalid(
            "the number of settings must be between 1 and 32",
        ));
    }
    if n_trials > MAX_TRIALS {
        return Err(Error::Invalid(
            "more than 300 measured trials are not supported",
        ));
    }
    if n_suggest == 0 || n_suggest > MAX_SUGGEST {
        return Err(Error::Invalid(
            "the number of suggestions must be between 1 and 5",
        ));
    }
    let measured_cells = n_trials
        .checked_mul(n_dims)
        .ok_or(Error::Invalid("trial grid size overflowed"))?;
    if x.len() != measured_cells {
        return Err(Error::LengthMismatch {
            what: "measured settings grid",
            expected: measured_cells,
            found: x.len(),
        });
    }
    let planned_rows = x_planned
        .len()
        .checked_div(n_dims)
        .ok_or(Error::Invalid("planned grid is not a whole number of rows"))?;
    if x_planned.is_empty() != (planned_rows == 0)
        || planned_rows * n_dims != x_planned.len()
        || planned_rows > MAX_TRIALS
    {
        return Err(Error::LengthMismatch {
            what: "planned settings grid",
            expected: planned_rows * n_dims,
            found: x_planned.len(),
        });
    }
    is_null_or_len(step, n_dims, "step array")?;
    is_null_or_len(fixed, n_dims, "fixed array")?;
    if goal != GOAL_MINIMISE && goal != GOAL_MAXIMISE && goal != GOAL_TARGET {
        return Err(Error::Invalid("goal is not one of the three goal codes"));
    }
    if goal == GOAL_TARGET && !target.is_finite() {
        return Err(Error::Invalid("the target value must be a finite number"));
    }

    let mut summary = RawSummary::default();
    let mut suggest_x = vec![0.0f64; n_suggest * n_dims];
    let mut suggest_mean = vec![0.0f64; n_suggest];
    let mut suggest_lo = vec![0.0f64; n_suggest];
    let mut suggest_hi = vec![0.0f64; n_suggest];
    let mut suggest_ei = vec![0.0f64; n_suggest];
    let mut suggest_kind = vec![0i32; n_suggest];
    let mut lengthscale = vec![0.0f64; n_dims];
    let mut importance = vec![0.0f64; n_dims];
    let mut dim_flags = vec![0i32; n_dims];
    let mut loo_mean = vec![0.0f64; n_trials];
    let mut loo_sd = vec![0.0f64; n_trials];
    let mut loo_z = vec![0.0f64; n_trials];
    let len = model_len(n_trials, n_dims);
    let mut model = vec![0.0f64; len];

    let raw = RawOutputs {
        summary: &mut summary,
        suggest_x: suggest_x.as_mut_ptr(),
        suggest_mean: suggest_mean.as_mut_ptr(),
        suggest_lo: suggest_lo.as_mut_ptr(),
        suggest_hi: suggest_hi.as_mut_ptr(),
        suggest_ei: suggest_ei.as_mut_ptr(),
        suggest_kind: suggest_kind.as_mut_ptr(),
        lengthscale: lengthscale.as_mut_ptr(),
        importance: importance.as_mut_ptr(),
        dim_flags: dim_flags.as_mut_ptr(),
        loo_mean: if n_trials == 0 {
            std::ptr::null_mut()
        } else {
            loo_mean.as_mut_ptr()
        },
        loo_sd: if n_trials == 0 {
            std::ptr::null_mut()
        } else {
            loo_sd.as_mut_ptr()
        },
        loo_z: if n_trials == 0 {
            std::ptr::null_mut()
        } else {
            loo_z.as_mut_ptr()
        },
        model: model.as_mut_ptr(),
        model_len: len,
    };
    let input = RawInputs {
        seed,
        n_trials,
        n_planned: planned_rows,
        n_dims,
        n_suggest,
        x: if n_trials == 0 {
            std::ptr::null()
        } else {
            x.as_ptr()
        },
        y: if n_trials == 0 {
            std::ptr::null()
        } else {
            y.as_ptr()
        },
        x_planned: if x_planned.is_empty() {
            std::ptr::null()
        } else {
            x_planned.as_ptr()
        },
        step: if step.is_empty() {
            std::ptr::null()
        } else {
            step.as_ptr()
        },
        fixed: if fixed.is_empty() {
            std::ptr::null()
        } else {
            fixed.as_ptr()
        },
        target,
        goal,
        reserved: 0,
    };
    let status = unsafe { ts_run(&input, &raw) };
    if status != 0 {
        return Err(Error::Status {
            code: status,
            text: status_text(status),
        });
    }

    let written = summary.n_suggested.min(n_suggest);
    let suggestions = (0..written)
        .map(|i| Suggested {
            x: suggest_x[i * n_dims..(i + 1) * n_dims].to_vec(),
            mean: suggest_mean[i],
            lo: suggest_lo[i],
            hi: suggest_hi[i],
            ei: suggest_ei[i],
            kind: suggest_kind[i],
        })
        .collect();
    Ok(Outcome {
        summary: Summary {
            noise_fraction: summary.noise_fraction,
            loo_r2: summary.loo_r2,
            loo_rmse: summary.loo_rmse,
            loo_coverage90: summary.loo_coverage90,
            kappa: summary.kappa,
            evidence: summary.evidence,
            evidence_needed: summary.evidence_needed,
            n_distinct: summary.n_distinct,
            min_trials: summary.min_trials,
            mode: summary.mode,
            trust: summary.trust,
            fit_done: summary.fit_done,
            restarts_ok: summary.restarts_ok,
            restarts: summary.restarts,
        },
        suggestions,
        lengthscale,
        importance,
        dim_flags,
        loo_mean,
        loo_sd,
        loo_z,
        model,
    })
}

/// Latent and observed 90 % bands from a model buffer, at `m` settings.
#[derive(Clone, Debug)]
pub(crate) struct Predictions {
    pub mean: Vec<f64>,
    pub latent_lo: Vec<f64>,
    pub latent_hi: Vec<f64>,
}

/// Predicts at `points` (row-major, `m * n_dims` values in 0..1) from the
/// model buffer a previous [`run`] filled. Every buffer has `m` values.
pub(crate) fn predict(model: &[f64], n_dims: usize, points: &[f64]) -> Result<Predictions, Error> {
    if model.is_empty() {
        return Err(Error::Invalid("the model buffer is empty"));
    }
    if n_dims == 0 || n_dims > MAX_DIMS {
        return Err(Error::Invalid(
            "the number of settings must be between 1 and 32",
        ));
    }
    if points.is_empty() || points.len() % n_dims != 0 {
        return Err(Error::LengthMismatch {
            what: "prediction points",
            expected: if points.is_empty() {
                0
            } else {
                (points.len() / n_dims + 1) * n_dims
            },
            found: points.len(),
        });
    }
    let m = points.len() / n_dims;
    let mut mean = vec![0.0f64; m];
    let mut latent_lo = vec![0.0f64; m];
    let mut latent_hi = vec![0.0f64; m];
    let mut obs_lo = vec![0.0f64; m];
    let mut obs_hi = vec![0.0f64; m];
    let status = unsafe {
        ts_predict(
            model.as_ptr(),
            model.len(),
            points.as_ptr(),
            m,
            mean.as_mut_ptr(),
            latent_lo.as_mut_ptr(),
            latent_hi.as_mut_ptr(),
            obs_lo.as_mut_ptr(),
            obs_hi.as_mut_ptr(),
        )
    };
    if status != 0 {
        return Err(Error::Status {
            code: status,
            text: status_text(status),
        });
    }
    Ok(Predictions {
        mean,
        latent_lo,
        latent_hi,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const D: usize = 2;

    fn ramp() -> (Vec<f64>, Vec<f64>) {
        let x = vec![0.0, 0.0, 0.2, 0.0, 0.4, 0.0, 0.6, 0.0, 0.8, 0.0, 1.0, 0.0];
        let y = vec![1.0, 0.8, 0.6, 0.4, 0.2, 0.0];
        (x, y)
    }

    #[test]
    fn run_checks_grid_lengths_before_calling() {
        let (x, y) = ramp();
        assert!(matches!(
            run(
                1,
                GOAL_MINIMISE,
                0.0,
                D,
                1,
                &x[..x.len() - 1],
                &y,
                &[],
                &[],
                &[]
            ),
            Err(Error::LengthMismatch {
                what: "measured settings grid",
                ..
            })
        ));
        assert!(matches!(
            run(1, GOAL_MINIMISE, 0.0, 3, 1, &x, &y, &[], &[], &[]),
            Err(Error::LengthMismatch { .. })
        ));
        assert!(matches!(
            run(1, GOAL_MINIMISE, 0.0, D, 1, &x, &y, &[0.1], &[], &[]),
            Err(Error::LengthMismatch {
                what: "planned settings grid",
                ..
            })
        ));
        assert!(matches!(
            run(1, GOAL_MINIMISE, 0.0, D, 1, &x, &y, &[], &[0.1], &[]),
            Err(Error::LengthMismatch {
                what: "step array",
                ..
            })
        ));
        assert!(matches!(
            run(
                1,
                GOAL_MINIMISE,
                0.0,
                D,
                1,
                &x,
                &y,
                &[],
                &[],
                &[0.1, 0.2, 0.3]
            ),
            Err(Error::LengthMismatch {
                what: "fixed array",
                ..
            })
        ));
    }

    #[test]
    fn run_checks_counts() {
        let (x, y) = ramp();
        assert!(matches!(
            run(1, GOAL_MINIMISE, 0.0, 0, 1, &x, &y, &[], &[], &[]),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            run(1, GOAL_MINIMISE, 0.0, D, 0, &x, &y, &[], &[], &[]),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            run(1, GOAL_MINIMISE, 0.0, D, 6, &x, &y, &[], &[], &[]),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            run(1, 9, 0.0, D, 1, &x, &y, &[], &[], &[]),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            run(1, GOAL_TARGET, f64::NAN, D, 1, &x, &y, &[], &[], &[]),
            Err(Error::Invalid(_))
        ));
        let big_x = vec![0.0; MAX_TRIALS * D + D];
        let big_y = vec![0.0; MAX_TRIALS + 1];
        assert!(matches!(
            run(1, GOAL_MINIMISE, 0.0, D, 1, &big_x, &big_y, &[], &[], &[]),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn predict_checks_point_lengths() {
        let (x, y) = ramp();
        let outcome = run(1, GOAL_MINIMISE, 0.0, D, 1, &x, &y, &[], &[], &[]).expect("run");
        assert!(matches!(
            predict(&outcome.model, D, &[0.1]),
            Err(Error::LengthMismatch { .. })
        ));
        assert!(matches!(
            predict(&outcome.model, D, &[]),
            Err(Error::LengthMismatch { .. })
        ));
        assert!(matches!(
            predict(&[], D, &[0.0, 0.0]),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn run_fills_buffers_of_the_right_size() {
        let (x, y) = ramp();
        let outcome = run(3, GOAL_MINIMISE, 0.0, D, 2, &x, &y, &[], &[], &[]).expect("run");
        assert_eq!(outcome.model.len(), model_len(6, D));
        assert_eq!(outcome.lengthscale.len(), D);
        assert_eq!(outcome.dim_flags.len(), D);
        assert_eq!(outcome.loo_mean.len(), 6);
        assert!(!outcome.suggestions.is_empty());
        assert!(outcome.suggestions.len() <= 2);
        for s in &outcome.suggestions {
            assert_eq!(s.x.len(), D);
            for v in &s.x {
                assert!((0.0..=1.0).contains(v), "suggestion {v} outside 0..1");
            }
        }
        assert!((0..=2).contains(&outcome.summary.mode));
        let text = status_text(ERR_CONSTANT);
        assert!(!text.is_empty());
        assert_eq!(status_text(9999), status_text(9999));
    }
}
