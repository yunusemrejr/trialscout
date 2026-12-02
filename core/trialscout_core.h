/*
 * trialscout core: the small C99 kernel a gateway or firmware could embed.
 *
 * Holds the pieces that need no allocation: the Matern 5/2 kernel, the normal
 * distribution helpers, the expected-improvement scores and the Gaussian
 * process predictor that turns stored training points, kernel parameters and
 * a Cholesky factor into a mean and a variance at a new point.
 *
 * Credit: Yunus Emre Vurgun & Fable 5.2. Licence MIT.
 *
 * Conventions: row-major arrays, every length passed explicitly, status
 * codes as int32_t with 0 = ok, no global state, no allocation.
 */
#ifndef TRIALSCOUT_CORE_H
#define TRIALSCOUT_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes shared by the core and the ml library. */
#define TS_OK 0
#define TS_ERR_ARG 1         /* null pointer, bad size, value out of its range */
#define TS_ERR_NONFINITE 2   /* NaN or infinity in the input */
#define TS_ERR_CONSTANT 3    /* every measured result is identical */
#define TS_ERR_TOO_MANY 4    /* more trials or settings than the limits below */
#define TS_ERR_FIT 5         /* no usable model could be fitted */
#define TS_ERR_NO_CANDIDATE 6 /* every admissible setting has been tried */
#define TS_ERR_BUFFER 7      /* a caller-provided buffer is too small */
#define TS_ERR_UNTRUSTED 8   /* the model is not trustworthy enough to predict */
#define TS_ERR_INTERNAL 9    /* allocation failure or an unexpected error */

#define TS_MAX_DIMS 32u
#define TS_MAX_TRIALS 300u

/* Static, human-readable text for a status code (never freed). */
const char *ts_status_text(int32_t status);

/* Standard normal density and distribution function. */
double ts_norm_pdf(double z);
double ts_norm_cdf(double z);

/* Matern 5/2 correlation for a scaled distance r >= 0: 1 at r = 0. */
double ts_matern52(double r);

/* Matern 5/2 correlation between a and b (d values each) with one
 * length-scale per setting. */
double ts_matern52_ard(const double *a, const double *b, const double *lengthscale, size_t d);

/* Expected improvement (in the units of the result) of a point whose
 * prediction is Normal(mean, sd^2) over the best value found so far, when the
 * goal is to make the result small. sd == 0 gives max(best - mean, 0). */
double ts_ei_minimise(double mean, double sd, double best);

/* Expected improvement of the distance |result - target| over best_loss, the
 * smallest distance found so far (>= 0). */
double ts_ei_target(double mean, double sd, double target, double best_loss);

/* --- Gaussian process predictor ------------------------------------------
 * A trained process lives in one caller-owned flat array of doubles:
 *   [signal_var, noise_var, lengthscale (d), x (n*d), alpha (n), chol (n*n)]
 * x holds the training settings scaled to 0..1, alpha = (K + noise I)^-1 z for
 * the standardised results z, chol is the lower Cholesky factor of
 * K + (noise + jitter) I, row-major, upper triangle unused.
 */
typedef struct ts_gp {
    size_t n;
    size_t d;
    double *hyper;       /* [0] signal variance, [1] noise variance */
    double *lengthscale; /* d */
    double *x;           /* n*d */
    double *alpha;       /* n */
    double *chol;        /* n*n */
} ts_gp;

/* Doubles needed for n training points in d dimensions. */
size_t ts_gp_buffer_len(size_t n, size_t d);

/* Points a ts_gp at the parts of buf. Fails with TS_ERR_ARG on a null buffer
 * or zero d, TS_ERR_BUFFER when len < ts_gp_buffer_len(n, d). */
int32_t ts_gp_view(double *buf, size_t len, size_t n, size_t d, ts_gp *out);

/* Doubles of scratch space ts_gp_predict needs. */
size_t ts_gp_scratch_len(size_t n);

/* Posterior mean and latent (noise-free) variance in standardised units at x
 * (d values). scratch has ts_gp_scratch_len(n) doubles. Writes nothing on
 * failure. */
int32_t ts_gp_predict(const ts_gp *gp, const double *x, double *mean, double *var_latent,
                      double *scratch);

#ifdef __cplusplus
}
#endif
#endif
