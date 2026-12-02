/*
 * trialscout ml: the learning code behind a narrow extern "C" surface.
 *
 * Plain pointers plus lengths, POD structs, caller-allocated outputs and
 * integer status codes (TS_OK = 0, see trialscout_core.h). Nothing is
 * allocated for the caller and no exception crosses this boundary.
 *
 * All settings arrive scaled to 0..1 on their ranges. Results arrive in their
 * own units; predictions leave in the same units.
 *
 * Credit: Yunus Emre Vurgun & Fable 5.2. Licence MIT.
 */
#ifndef TRIALSCOUT_ML_H
#define TRIALSCOUT_ML_H

#include <stddef.h>
#include <stdint.h>

#include "../core/trialscout_core.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TS_MAX_SUGGEST 5u

/* What the result should do. */
#define TS_GOAL_MINIMISE 0
#define TS_GOAL_MAXIMISE 1
#define TS_GOAL_TARGET 2

/* How the suggestions were chosen (ts_summary.mode). */
#define TS_MODE_MODEL 0         /* expected improvement of a fitted model */
#define TS_MODE_FEW_TRIALS 1    /* too few distinct trials: space-filling points */
#define TS_MODE_NO_SIGNAL 2     /* the trials show no relation: space-filling points */

/* How far to rely on the model (ts_summary.trust). */
#define TS_TRUST_NONE 0         /* no predictions are made */
#define TS_TRUST_LIMITED 1
#define TS_TRUST_GOOD 2

/* Why one suggestion was chosen (ts_outputs.suggest_kind). */
#define TS_KIND_IMPROVEMENT 0   /* highest expected improvement */
#define TS_KIND_UNCERTAINTY 1   /* no improvement expected anywhere: most uncertain point */
#define TS_KIND_SPACE_FILLING 2 /* farthest from every trial, no prediction */

/* Bits of ts_outputs.dim_flags. */
#define TS_DIM_FIXED 1         /* held by the user */
#define TS_DIM_UNTESTED 2      /* never varied among the trials: effect unknown */
#define TS_DIM_SHORT_BOUND 4   /* length-scale at its lower bound: very rough response */
#define TS_DIM_LONG_BOUND 8    /* length-scale at its upper bound: no visible effect */

typedef struct ts_inputs {
    uint64_t seed;
    size_t n_trials;       /* trials that have a measured result */
    size_t n_planned;      /* rows without a result: avoided, not learned from */
    size_t n_dims;         /* settings, 1..TS_MAX_DIMS */
    size_t n_suggest;      /* 1..TS_MAX_SUGGEST */
    const double *x;       /* n_trials * n_dims, in 0..1 */
    const double *y;       /* n_trials measured results */
    const double *x_planned; /* n_planned * n_dims, may be NULL when n_planned == 0 */
    const double *step;    /* n_dims: grid step in 0..1 units, 0 = continuous (NULL = all) */
    const double *fixed;   /* n_dims: value in 0..1 to hold, NaN = free (NULL = all free) */
    double target;        /* TS_GOAL_TARGET only, in result units */
    int32_t goal;
    int32_t reserved;
} ts_inputs;

typedef struct ts_summary {
    double y_mean;          /* mean and standard deviation used to standardise */
    double y_sd;
    double signal_var;      /* fitted variances, in standardised units */
    double noise_var;
    double noise_fraction;  /* noise_var / (signal_var + noise_var) */
    double loo_r2;          /* leave-one-out R squared; 1 = perfect, 0 = no better than the average */
    double loo_rmse;        /* leave-one-out root mean square error, result units */
    double loo_coverage90;  /* share of trials inside their own 90 % leave-one-out interval */
    double kappa;           /* widening factor applied to every interval, >= 1: leave-one-out misfit times a small-sample t factor */
    double evidence;        /* log-likelihood gain of the model over "results are pure noise" */
    double evidence_needed; /* gain required before the model is believed: ln 20 (Bayes factor 20) */
    double log_likelihood;  /* log marginal likelihood at the fitted parameters */
    double jitter;          /* extra diagonal added to factor the matrix, relative to signal_var */
    double max_ei;          /* expected improvement of the first suggestion, result units */
    double best_model_value; /* posterior mean at the best tried point, result units */
    size_t best_model_index; /* index of that trial */
    size_t n_distinct;      /* distinct settings among the measured trials */
    size_t min_trials;      /* 2 * free settings + 1: distinct trials needed for a model */
    size_t n_suggested;     /* suggestions written (may be fewer than asked) */
    int32_t mode;           /* TS_MODE_* */
    int32_t trust;          /* TS_TRUST_* */
    int32_t fit_done;       /* 1 when the model was fitted (loo_*, noise_* are valid) */
    int32_t restarts_ok;    /* optimiser starts that gave a usable fit */
    int32_t restarts;       /* optimiser starts tried */
    int32_t reserved;
} ts_summary;

typedef struct ts_outputs {
    ts_summary *summary;
    /* n_suggest * n_dims, and n_suggest each. Predictions are NaN for
     * TS_KIND_SPACE_FILLING (the model is not trusted there). */
    double *suggest_x;
    double *suggest_mean;
    double *suggest_lo;     /* 90 % interval of the measured result at that setting */
    double *suggest_hi;
    double *suggest_ei;     /* expected improvement, result units */
    int32_t *suggest_kind;
    /* n_dims each. importance is NaN when trust is TS_TRUST_NONE. */
    double *lengthscale;
    double *importance;     /* shares summing to 1 over the settings that were varied */
    int32_t *dim_flags;
    /* n_trials each, leave-one-out; sd is the model's own, z is the standardised error. */
    double *loo_mean;
    double *loo_sd;
    double *loo_z;
    /* ts_model_len(n_trials, n_dims) doubles; model_len says how many. */
    double *model;
    size_t model_len;
} ts_outputs;

/* Doubles a model buffer needs for n trials and d settings. */
size_t ts_model_len(size_t n_trials, size_t n_dims);

/* The whole job: validates, decides between the model and space-filling
 * points, fits, scores, and writes suggestions and diagnostics. Deterministic
 * for a given input and seed. Returns TS_OK, or a TS_ERR_* with nothing
 * written to the suggestions. */
int32_t ts_run(const ts_inputs *in, const ts_outputs *out);

/* Predictions from the model buffer filled by ts_run, at m settings (m * d
 * values in 0..1). All outputs in result units; each has m values.
 *   mean       posterior mean
 *   latent_lo/hi 90 % band of the underlying response (what repeated trials average to)
 *   obs_lo/hi  90 % interval of one measured result (adds the measurement noise)
 * Returns TS_ERR_UNTRUSTED when the model's trust is TS_TRUST_NONE. */
int32_t ts_predict(const double *model, size_t model_len, const double *x, size_t m, double *mean,
                   double *latent_lo, double *latent_hi, double *obs_lo, double *obs_hi);

#ifdef __cplusplus
}
#endif
#endif
