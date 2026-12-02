/* trialscout core kernel, see trialscout_core.h. Credit: Yunus Emre Vurgun & Fable 5.2. MIT. */
#include "trialscout_core.h"

#include <math.h>

#define TS_SQRT5 2.2360679774997896964
#define TS_INV_SQRT_2PI 0.3989422804014326779
#define TS_SQRT1_2 0.7071067811865475244

const char *ts_status_text(int32_t status) {
    switch (status) {
    case TS_OK: return "ok";
    case TS_ERR_ARG: return "invalid argument";
    case TS_ERR_NONFINITE: return "a value is not a finite number";
    case TS_ERR_CONSTANT: return "all measured results are identical, so nothing can be learned";
    case TS_ERR_TOO_MANY: return "more trials or settings than the tool can handle";
    case TS_ERR_FIT: return "no usable model could be fitted to these trials";
    case TS_ERR_NO_CANDIDATE: return "every admissible setting has already been tried";
    case TS_ERR_BUFFER: return "an output buffer is too small";
    case TS_ERR_UNTRUSTED: return "the model is not trustworthy enough to predict";
    case TS_ERR_INTERNAL: return "internal error";
    default: return "unknown status";
    }
}

double ts_norm_pdf(double z) { return TS_INV_SQRT_2PI * exp(-0.5 * z * z); }

double ts_norm_cdf(double z) { return 0.5 * erfc(-z * TS_SQRT1_2); }

double ts_matern52(double r) {
    const double s = TS_SQRT5 * r;
    return (1.0 + s + s * s / 3.0) * exp(-s);
}

double ts_matern52_ard(const double *a, const double *b, const double *lengthscale, size_t d) {
    double r2 = 0.0;
    size_t k;
    for (k = 0; k < d; ++k) {
        const double t = (a[k] - b[k]) / lengthscale[k];
        r2 += t * t;
    }
    return ts_matern52(sqrt(r2));
}

double ts_ei_minimise(double mean, double sd, double best) {
    const double gain = best - mean;
    double u;
    double ei;
    if (!(sd > 1e-12)) return gain > 0.0 ? gain : 0.0;
    u = gain / sd;
    ei = gain * ts_norm_cdf(u) + sd * ts_norm_pdf(u);
    return ei > 0.0 ? ei : 0.0;
}

double ts_ei_target(double mean, double sd, double target, double best_loss) {
    double lo;
    double hi;
    double e;
    if (!(best_loss > 0.0)) return 0.0;
    lo = target - best_loss;
    hi = target + best_loss;
    if (!(sd > 1e-12)) {
        const double loss = fabs(mean - target);
        return loss < best_loss ? best_loss - loss : 0.0;
    }
    {
        const double zl = (lo - mean) / sd;
        const double zt = (target - mean) / sd;
        const double zh = (hi - mean) / sd;
        const double cl = ts_norm_cdf(zl);
        const double ct = ts_norm_cdf(zt);
        const double ch = ts_norm_cdf(zh);
        const double pl = ts_norm_pdf(zl);
        const double pt = ts_norm_pdf(zt);
        const double ph = ts_norm_pdf(zh);
        /* E[(Y - lo) 1{lo<Y<target}] + E[(hi - Y) 1{target<Y<hi}] */
        e = (mean - lo) * (ct - cl) + sd * (pl - pt) + (hi - mean) * (ch - ct) - sd * (pt - ph);
    }
    return e > 0.0 ? e : 0.0;
}

size_t ts_gp_buffer_len(size_t n, size_t d) { return 2u + d + n * d + n + n * n; }

int32_t ts_gp_view(double *buf, size_t len, size_t n, size_t d, ts_gp *out) {
    if (buf == NULL || out == NULL || d == 0u) return TS_ERR_ARG;
    if (n > TS_MAX_TRIALS * 2u || d > TS_MAX_DIMS) return TS_ERR_TOO_MANY;
    if (len < ts_gp_buffer_len(n, d)) return TS_ERR_BUFFER;
    out->n = n;
    out->d = d;
    out->hyper = buf;
    out->lengthscale = buf + 2u;
    out->x = out->lengthscale + d;
    out->alpha = out->x + n * d;
    out->chol = out->alpha + n;
    return TS_OK;
}

size_t ts_gp_scratch_len(size_t n) { return n; }

int32_t ts_gp_predict(const ts_gp *gp, const double *x, double *mean, double *var_latent,
                      double *scratch) {
    size_t i;
    size_t j;
    double m = 0.0;
    double q = 0.0;
    double v;
    if (gp == NULL || x == NULL || mean == NULL || var_latent == NULL) return TS_ERR_ARG;
    if (gp->n > 0u && scratch == NULL) return TS_ERR_ARG;
    for (i = 0; i < gp->n; ++i) {
        const double k = gp->hyper[0] * ts_matern52_ard(x, gp->x + i * gp->d, gp->lengthscale, gp->d);
        scratch[i] = k;
        m += k * gp->alpha[i];
    }
    /* forward substitution L v = k, in place; q = |v|^2 */
    for (i = 0; i < gp->n; ++i) {
        double s = scratch[i];
        const double *row = gp->chol + i * gp->n;
        for (j = 0; j < i; ++j) s -= row[j] * scratch[j];
        s /= row[i];
        scratch[i] = s;
        q += s * s;
    }
    v = gp->hyper[0] - q;
    if (!isfinite(m) || !isfinite(v)) return TS_ERR_NONFINITE;
    *mean = m;
    *var_latent = v > 0.0 ? v : 0.0;
    return TS_OK;
}
