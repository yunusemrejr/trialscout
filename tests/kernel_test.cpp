// trialscout kernel test: known answers, properties and planted truths for the
// C core and the C++ learning code. Credit: Yunus Emre Vurgun & Fable 5.2. MIT.
//
// Planted truth: a seeded synthetic injection-moulding response (scrap percent
// over four settings) with one known optimum and measurement noise. The tool's
// suggestions must approach that optimum and beat random search.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "../core/trialscout_core.h"
#include "../ml/trialscout_ml.h"

namespace {

int g_checks = 0, g_failed = 0;
#define CHECK(cond)                                                                    \
    do {                                                                               \
        ++g_checks;                                                                    \
        if (!(cond)) {                                                                 \
            ++g_failed;                                                                \
            std::printf("  FAIL line %d: %s\n", __LINE__, #cond);                       \
        }                                                                              \
    } while (0)
#define CHECK_NEAR(a, b, tol)                                                          \
    do {                                                                               \
        ++g_checks;                                                                    \
        const double va_ = (a), vb_ = (b);                                             \
        if (!(std::fabs(va_ - vb_) <= (tol))) {                                        \
            ++g_failed;                                                                \
            std::printf("  FAIL line %d: %s = %.12g, expected %.12g (tol %g)\n", __LINE__, #a, va_, vb_, (double)(tol)); \
        }                                                                              \
    } while (0)

const double kNaN = std::numeric_limits<double>::quiet_NaN();
using Vec = std::vector<double>;

struct Rng {  // test-side generator, independent of the library's
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x2545F4914F6CDD1DULL + 12345) {}
    uint64_t next() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }
    double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        double u = uniform();
        if (u < 1e-300) u = 1e-300;
        return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * uniform());
    }
};

// ------------------------------------------------------------ the planted plant
// Four settings in 0..1: melt temperature, holding pressure, cooling time,
// injection speed. Scrap percent is 3 at the optimum and grows with a smooth
// quadratic bowl that has a cross term; noise is added per measurement.
const double kOpt[4] = {0.62, 0.35, 0.70, 0.50};
const double kOptValue = 3.0;
const double kNoiseSd = 0.30;
double scrap_true(const double *u) {
    const double a = u[0] - kOpt[0], b = u[1] - kOpt[1], c = u[2] - kOpt[2], e = u[3] - kOpt[3];
    return kOptValue + 25.0 * (1.2 * a * a + 0.9 * b * b + 0.5 * c * c + 0.3 * e * e + 0.8 * a * b);
}
const double kPlantStep[4] = {0.0, 0.01, 0.05, 0.0};  // pressure and cooling time are stepped

void snap_plant(double *u) {
    for (int k = 0; k < 4; ++k) {
        u[k] = std::min(std::max(u[k], 0.0), 1.0);
        if (kPlantStep[k] > 0.0) u[k] = std::round(u[k] / kPlantStep[k]) * kPlantStep[k];
    }
}

// ------------------------------------------------------------ calling the library
struct Call {
    Vec x, y, planned, step, fixed;
    size_t d = 4, n_suggest = 1;
    int32_t goal = TS_GOAL_MINIMISE;
    double target = 0.0;
    uint64_t seed = 1;
    // outputs
    ts_summary sum{};
    Vec sx, smean, slo, shi, sei, ls, imp, lmean, lsd, lz, model;
    std::vector<int32_t> kind, flags;
    int32_t status = -1;

    void run() {
        const size_t n = y.size();
        ts_inputs in{};
        in.seed = seed; in.n_trials = n; in.n_planned = planned.size() / d; in.n_dims = d; in.n_suggest = n_suggest;
        in.x = x.data(); in.y = y.data(); in.x_planned = planned.empty() ? nullptr : planned.data();
        in.step = step.empty() ? nullptr : step.data(); in.fixed = fixed.empty() ? nullptr : fixed.data();
        in.target = target; in.goal = goal;
        sx.assign(n_suggest * d, 0); smean.assign(n_suggest, 0); slo.assign(n_suggest, 0); shi.assign(n_suggest, 0);
        sei.assign(n_suggest, 0); ls.assign(d, 0); imp.assign(d, 0); lmean.assign(n, 0); lsd.assign(n, 0); lz.assign(n, 0);
        kind.assign(n_suggest, -1); flags.assign(d, 0); model.assign(ts_model_len(n, d), 0);
        ts_outputs out{};
        out.summary = &sum; out.suggest_x = sx.data(); out.suggest_mean = smean.data(); out.suggest_lo = slo.data();
        out.suggest_hi = shi.data(); out.suggest_ei = sei.data(); out.suggest_kind = kind.data();
        out.lengthscale = ls.data(); out.importance = imp.data(); out.dim_flags = flags.data();
        out.loo_mean = lmean.data(); out.loo_sd = lsd.data(); out.loo_z = lz.data();
        out.model = model.data(); out.model_len = model.size();
        status = ts_run(&in, &out);
    }
};

void plant_table(Call &c, size_t n, Rng &rng, double noise_sd) {
    c.d = 4; c.step.assign(kPlantStep, kPlantStep + 4);
    for (size_t i = 0; i < n; ++i) {
        double u[4] = {rng.uniform(), rng.uniform(), rng.uniform(), rng.uniform()};
        snap_plant(u);
        c.x.insert(c.x.end(), u, u + 4);
        c.y.push_back(scrap_true(u) + noise_sd * rng.normal());
    }
}

bool on_grid(const double *u) {
    for (int k = 0; k < 4; ++k) {
        if (u[k] < -1e-12 || u[k] > 1.0 + 1e-12) return false;
        if (kPlantStep[k] > 0.0) {
            const double q = u[k] / kPlantStep[k];
            if (std::fabs(q - std::round(q)) > 1e-9) return false;
        }
    }
    return true;
}
double dist4(const double *a, const double *b) {
    double s = 0;
    for (int k = 0; k < 4; ++k) s += (a[k] - b[k]) * (a[k] - b[k]);
    return std::sqrt(s);
}

// ------------------------------------------------------------ core known answers
void test_core_functions() {
    std::printf("core: kernel, normal and expected-improvement known answers\n");
    CHECK_NEAR(ts_matern52(0.0), 1.0, 1e-15);
    CHECK_NEAR(ts_matern52(1.0), 0.5239941088318203, 1e-14);
    CHECK_NEAR(ts_matern52(0.5), 0.8286491424181253, 1e-14);
    for (double r = 0.0; r < 5.0; r += 0.1) CHECK(ts_matern52(r + 0.1) < ts_matern52(r));
    CHECK_NEAR(ts_norm_cdf(0.0), 0.5, 1e-15);
    CHECK_NEAR(ts_norm_cdf(1.96), 0.9750021048517795, 1e-13);
    CHECK_NEAR(ts_norm_cdf(-1.3) + ts_norm_cdf(1.3), 1.0, 1e-14);
    CHECK_NEAR(ts_norm_pdf(0.0), 0.3989422804014327, 1e-15);
    CHECK_NEAR(ts_ei_minimise(0.0, 1.0, 0.0), 0.3989422804014327, 1e-14);
    CHECK_NEAR(ts_ei_minimise(1.0, 0.0, 3.0), 2.0, 1e-15);
    CHECK_NEAR(ts_ei_minimise(5.0, 0.0, 3.0), 0.0, 1e-15);
    CHECK(ts_ei_minimise(0.0, 2.0, 0.0) > ts_ei_minimise(0.0, 1.0, 0.0));   // more doubt, more hope
    CHECK(ts_ei_minimise(-1.0, 1.0, 0.0) > ts_ei_minimise(0.0, 1.0, 0.0));  // lower mean, more gain
    CHECK(ts_ei_minimise(50.0, 1.0, 0.0) >= 0.0);
    // Target score against a numerical integral of E[(best - |Y - T|)+].
    const double cases[][4] = {{0.2, 0.5, 0.0, 1.0}, {3.0, 1.5, 1.0, 0.8}, {-1.0, 0.3, 0.5, 2.0}, {0.0, 1.0, 0.0, 0.1}};
    for (const auto &c : cases) {
        const double m = c[0], sd = c[1], t = c[2], bl = c[3];
        double sum = 0.0;
        const int steps = 400000;
        const double lo = m - 9 * sd, hi = m + 9 * sd, h = (hi - lo) / steps;
        for (int i = 0; i <= steps; ++i) {
            const double y = lo + i * h, w = (i == 0 || i == steps) ? 1 : (i % 2 ? 4 : 2);
            sum += w * std::max(bl - std::fabs(y - t), 0.0) * ts_norm_pdf((y - m) / sd) / sd;
        }
        CHECK_NEAR(ts_ei_target(m, sd, t, bl), sum * h / 3.0, 1e-6);
    }
    CHECK_NEAR(ts_ei_target(0.0, 1.0, 0.0, 0.0), 0.0, 1e-15);
    CHECK(std::strlen(ts_status_text(TS_ERR_CONSTANT)) > 10);
}

void test_core_predictor() {
    std::printf("core: predictor against a direct computation\n");
    // Three points in one dimension, written out with explicit arithmetic.
    const double xs[3] = {0.1, 0.5, 0.9}, zs[3] = {-0.8, 0.9, 0.2};
    const double ls = 0.4, sf2 = 1.3, sn2 = 0.02;
    double K[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            K[i][j] = sf2 * ts_matern52(std::fabs(xs[i] - xs[j]) / ls) + (i == j ? sn2 : 0.0);
    // Cholesky by hand.
    double L[3][3] = {{0}};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j <= i; ++j) {
            double s = K[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            L[i][j] = i == j ? std::sqrt(s) : s / L[j][j];
        }
    Vec buf(ts_gp_buffer_len(3, 1));
    ts_gp gp;
    CHECK(ts_gp_view(buf.data(), buf.size(), 3, 1, &gp) == TS_OK);
    CHECK(ts_gp_view(buf.data(), buf.size() - 1, 3, 1, &gp) == TS_ERR_BUFFER);
    CHECK(ts_gp_view(nullptr, 10, 3, 1, &gp) == TS_ERR_ARG);
    CHECK(ts_gp_view(buf.data(), buf.size(), 3, 1, &gp) == TS_OK);
    gp.hyper[0] = sf2; gp.hyper[1] = sn2; gp.lengthscale[0] = ls;
    double alpha[3];
    for (int i = 0; i < 3; ++i) {  // solve K alpha = z by forward then back substitution
        double s = zs[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * alpha[k];
        alpha[i] = s / L[i][i];
    }
    for (int i = 2; i >= 0; --i) {
        double s = alpha[i];
        for (int k = i + 1; k < 3; ++k) s -= L[k][i] * alpha[k];
        alpha[i] = s / L[i][i];
    }
    for (int i = 0; i < 3; ++i) {
        gp.x[i] = xs[i]; gp.alpha[i] = alpha[i];
        for (int j = 0; j < 3; ++j) gp.chol[i * 3 + j] = j <= i ? L[i][j] : 0.0;
    }
    // Independent reference: Gauss-Jordan inverse of K, mean = k' K^-1 z, var = sf2 - k' K^-1 k.
    double inv[3][6];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 6; ++j) inv[i][j] = j < 3 ? K[i][j] : (j - 3 == i ? 1.0 : 0.0);
    for (int c = 0; c < 3; ++c) {
        const double p = inv[c][c];
        for (int j = 0; j < 6; ++j) inv[c][j] /= p;
        for (int r = 0; r < 3; ++r)
            if (r != c) {
                const double f = inv[r][c];
                for (int j = 0; j < 6; ++j) inv[r][j] -= f * inv[c][j];
            }
    }
    double scratch[4];
    for (double x : {0.0, 0.3, 0.5, 0.77, 1.0, 2.5}) {
        double k[3], mean_ref = 0.0, var_ref = sf2;
        for (int i = 0; i < 3; ++i) k[i] = sf2 * ts_matern52(std::fabs(x - xs[i]) / ls);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                mean_ref += k[i] * inv[i][3 + j] * zs[j];
                var_ref -= k[i] * inv[i][3 + j] * k[j];
            }
        double mean = 0, var = 0;
        CHECK(ts_gp_predict(&gp, &x, &mean, &var, scratch) == TS_OK);
        CHECK_NEAR(mean, mean_ref, 1e-10);
        CHECK_NEAR(var, std::max(var_ref, 0.0), 1e-10);
        CHECK(var >= 0.0 && var <= sf2 + 1e-12);
    }
    // Far from the data: back to the prior.
    double mean = 1, var = 0, far = 40.0;
    ts_gp_predict(&gp, &far, &mean, &var, scratch);
    CHECK_NEAR(mean, 0.0, 1e-9);
    CHECK_NEAR(var, sf2, 1e-9);
    // Near a training point with small noise: close to the data, small variance.
    double at = 0.5;
    ts_gp_predict(&gp, &at, &mean, &var, scratch);
    CHECK(std::fabs(mean - 0.9) < 0.1 && var < 0.05);
    CHECK(ts_gp_predict(nullptr, &at, &mean, &var, scratch) == TS_ERR_ARG);
}

// ------------------------------------------------------------ library behaviour
void test_bad_input() {
    std::printf("ml: bad input returns a status, never a crash\n");
    Rng rng(3);
    Call c;
    plant_table(c, 12, rng, 0.3);
    { Call b = c; b.n_suggest = 0; b.run(); CHECK(b.status == TS_ERR_ARG); }
    { Call b = c; b.n_suggest = 6; b.run(); CHECK(b.status == TS_ERR_ARG); }
    { Call b = c; b.y[3] = kNaN; b.run(); CHECK(b.status == TS_ERR_NONFINITE); }
    { Call b = c; b.x[5] = 1.4; b.run(); CHECK(b.status == TS_ERR_ARG); }
    { Call b = c; b.goal = 7; b.run(); CHECK(b.status == TS_ERR_ARG); }
    { Call b = c; b.fixed.assign(4, 0.5); b.run(); CHECK(b.status == TS_ERR_ARG); }  // nothing left to vary
    { Call b = c; b.step[1] = -0.1; b.run(); CHECK(b.status == TS_ERR_ARG); }
    CHECK(ts_run(nullptr, nullptr) == TS_ERR_ARG);
    { Call b = c; b.run(); CHECK(b.status == TS_OK); }
    // Result constant: a clear status, in both branches.
    { Call b = c; std::fill(b.y.begin(), b.y.end(), 4.2); b.run(); CHECK(b.status == TS_ERR_CONSTANT); }
    { Call b; plant_table(b, 3, rng, 0.0); std::fill(b.y.begin(), b.y.end(), 1.0); b.run(); CHECK(b.status == TS_ERR_CONSTANT); }
    // Too many trials.
    { Call b; Rng r2(5); plant_table(b, TS_MAX_TRIALS + 1, r2, 0.3); b.run(); CHECK(b.status == TS_ERR_TOO_MANY); }
    // Buffer too small for the model.
    {
        Call b = c; b.run();
        ts_inputs in{}; ts_outputs out{};
        in.n_trials = 12; in.n_dims = 4; in.n_suggest = 1; in.x = b.x.data(); in.y = b.y.data();
        out.summary = &b.sum; out.suggest_x = b.sx.data(); out.suggest_mean = b.smean.data(); out.suggest_lo = b.slo.data();
        out.suggest_hi = b.shi.data(); out.suggest_ei = b.sei.data(); out.suggest_kind = b.kind.data();
        out.lengthscale = b.ls.data(); out.importance = b.imp.data(); out.dim_flags = b.flags.data();
        out.loo_mean = b.lmean.data(); out.loo_sd = b.lsd.data(); out.loo_z = b.lz.data();
        out.model = b.model.data(); out.model_len = 10;
        CHECK(ts_run(&in, &out) == TS_ERR_BUFFER);
    }
}

void test_few_trials_branch() {
    std::printf("ml: with too few trials the space-filling branch is used and says so\n");
    Rng rng(11);
    Call c;
    plant_table(c, 5, rng, 0.3);
    c.n_suggest = 3;
    c.run();
    CHECK(c.status == TS_OK);
    CHECK(c.sum.mode == TS_MODE_FEW_TRIALS);
    CHECK(c.sum.trust == TS_TRUST_NONE);
    CHECK(c.sum.min_trials == 9);
    CHECK(c.sum.n_suggested == 3);
    for (size_t s = 0; s < 3; ++s) {
        CHECK(c.kind[s] == TS_KIND_SPACE_FILLING);
        CHECK(std::isnan(c.smean[s]) && std::isnan(c.slo[s]) && std::isnan(c.shi[s]));  // no prediction claimed
        CHECK(on_grid(&c.sx[s * 4]));
        for (size_t i = 0; i < 5; ++i) CHECK(dist4(&c.sx[s * 4], &c.x[i * 4]) >= 0.04);
        for (size_t t = 0; t < s; ++t) CHECK(dist4(&c.sx[s * 4], &c.sx[t * 4]) >= 0.04);
        for (int k = 0; k < 4; ++k) CHECK(c.sx[s * 4 + k] >= 0.1 - 1e-9 && c.sx[s * 4 + k] <= 0.9 + 1e-9);
    }
    // The chosen point is the farthest of the candidates: farther than the typical random point.
    double nearest = 1e9;
    for (size_t i = 0; i < 5; ++i) nearest = std::min(nearest, dist4(&c.sx[0], &c.x[i * 4]));
    CHECK(nearest > 0.35);
    CHECK(c.model[6] == TS_TRUST_NONE);
    double m[1], a[1], b[1], e[1], f[1], pt[4] = {0.5, 0.5, 0.5, 0.5};
    CHECK(ts_predict(c.model.data(), c.model.size(), pt, 1, m, a, b, e, f) == TS_ERR_UNTRUSTED);
    // Replicates do not count as new settings.
    Call r;
    plant_table(r, 3, rng, 0.3);
    for (int i = 0; i < 12; ++i) {
        const Vec row(r.x.begin(), r.x.begin() + 4);
        r.x.insert(r.x.end(), row.begin(), row.end());
        r.y.push_back(3.0 + 0.2 * rng.normal());
    }
    r.run();
    CHECK(r.status == TS_OK && r.sum.mode == TS_MODE_FEW_TRIALS && r.sum.n_distinct == 3 && r.y.size() == 15);
    // No trials at all: start in the middle.
    Call z;
    z.d = 4; z.step.assign(kPlantStep, kPlantStep + 4);
    z.run();
    CHECK(z.status == TS_OK && z.sum.mode == TS_MODE_FEW_TRIALS);
    for (int k = 0; k < 4; ++k) CHECK(std::fabs(z.sx[k] - 0.5) < 0.12);
}

void test_suggestion_rules() {
    std::printf("ml: suggestions are inside the ranges, on the grid, never repeat, avoid planned rows\n");
    int modes[3] = {0, 0, 0};
    for (uint64_t seed = 1; seed <= 6; ++seed) {
        Rng rng(seed);
        Call c;
        plant_table(c, 14, rng, 0.3);
        // Two planned rows (no result yet) right next to where the model would look.
        c.planned = {0.62, 0.35, 0.70, 0.50, 0.60, 0.36, 0.70, 0.45};
        c.n_suggest = 5;
        c.seed = seed;
        c.run();
        CHECK(c.status == TS_OK);
        modes[c.sum.mode]++;
        CHECK(c.sum.n_suggested == 5);
        for (size_t s = 0; s < c.sum.n_suggested; ++s) {
            const double *u = &c.sx[s * 4];
            CHECK(on_grid(u));
            for (size_t i = 0; i < 14; ++i) CHECK(dist4(u, &c.x[i * 4]) >= 0.04);
            for (size_t i = 0; i < 2; ++i) CHECK(dist4(u, &c.planned[i * 4]) >= 0.04);
            for (size_t t = 0; t < s; ++t) CHECK(dist4(u, &c.sx[t * 4]) >= 0.04);
            if (c.sum.mode == TS_MODE_MODEL) {
                CHECK(c.slo[s] <= c.smean[s] && c.smean[s] <= c.shi[s]);
                CHECK(c.kind[s] == TS_KIND_IMPROVEMENT || c.kind[s] == TS_KIND_UNCERTAINTY);
            } else {
                CHECK(c.kind[s] == TS_KIND_SPACE_FILLING && std::isnan(c.smean[s]));
            }
        }
    }
    CHECK(modes[TS_MODE_MODEL] >= 3);  // both branches obey the same rules; most 14-trial tables support a model
    // A held setting keeps its value exactly; everything else still moves.
    Rng rng(21);
    Call c;
    plant_table(c, 14, rng, 0.3);
    c.fixed = {kNaN, 0.35, kNaN, kNaN};
    c.n_suggest = 3;
    c.run();
    CHECK(c.status == TS_OK && c.sum.min_trials == 7);
    for (size_t s = 0; s < 3; ++s) CHECK(c.sx[s * 4 + 1] == 0.35);
    CHECK(c.flags[1] & TS_DIM_FIXED);
    // Tiny grid, every point but one tried: that one is the answer; then nothing is left.
    Call g;
    g.d = 2; g.step = {0.5, 0.5};
    const double pts[8][2] = {{0, 0}, {0.5, 0}, {1, 0}, {0, 0.5}, {0.5, 0.5}, {1, 0.5}, {0, 1}, {0.5, 1}};
    for (auto &p : pts) { g.x.push_back(p[0]); g.x.push_back(p[1]); g.y.push_back(2 * p[0] * p[0] + p[1] * p[1] + 0.3 * p[0] * p[1]); }
    g.n_suggest = 3;
    g.run();
    CHECK(g.status == TS_OK && g.sum.n_suggested == 1);
    CHECK(g.sx[0] == 1.0 && g.sx[1] == 1.0);
    g.x.push_back(1); g.x.push_back(1); g.y.push_back(3.3);
    g.run();
    CHECK(g.status == TS_ERR_NO_CANDIDATE);
}

void test_fit_and_calibration() {
    std::printf("ml: the fit finds what matters, says when nothing is there, and its intervals are calibrated\n");
    // One setting matters, three do not.
    {
        Call c;
        Rng rng(8);
        c.d = 4;
        for (int i = 0; i < 24; ++i) {
            const double u[4] = {rng.uniform(), rng.uniform(), rng.uniform(), rng.uniform()};
            c.x.insert(c.x.end(), u, u + 4);
            c.y.push_back(10.0 + 6.0 * std::sin(3.0 * u[0]) + 0.1 * rng.normal());
        }
        c.run();
        CHECK(c.status == TS_OK && c.sum.mode == TS_MODE_MODEL);
        CHECK(c.imp[0] > 0.6);
        CHECK(c.ls[0] < c.ls[1] && c.ls[0] < c.ls[2] && c.ls[0] < c.ls[3]);
        CHECK(c.sum.trust == TS_TRUST_GOOD && c.sum.loo_r2 > 0.9);
        double s = 0; for (double v : c.imp) s += v;
        CHECK_NEAR(s, 1.0, 1e-12);
    }
    // Pure noise: the model must not claim to know anything.
    int none = 0, wrong_trust = 0;
    for (uint64_t seed = 1; seed <= 20; ++seed) {
        Rng rng(100 + seed);
        Call c;
        c.d = 4;
        for (int i = 0; i < 30; ++i) {
            const double u[4] = {rng.uniform(), rng.uniform(), rng.uniform(), rng.uniform()};
            c.x.insert(c.x.end(), u, u + 4);
            c.y.push_back(5.0 + rng.normal());
        }
        c.seed = seed;
        c.run();
        CHECK(c.status == TS_OK);
        if (c.sum.trust == TS_TRUST_NONE) { ++none; CHECK(c.sum.mode == TS_MODE_NO_SIGNAL && c.kind[0] == TS_KIND_SPACE_FILLING && std::isnan(c.smean[0]) && std::isnan(c.imp[0])); }
        if (c.sum.trust == TS_TRUST_GOOD) ++wrong_trust;
    }
    std::printf("  pure noise, 20 tables of 30 trials: %d said 'no relation', %d claimed good trust\n", none, wrong_trust);
    CHECK(none >= 18 && wrong_trust == 0);
    // Calibration: 90 % intervals for new measurements on the planted plant, 20 seeds x 14, 20 and 30 trials.
    for (size_t n : {14u, 30u}) {
        double covered = 0, total = 0, loo_cov = 0, loo_total = 0, loo_r2_min = 1e9;
        for (uint64_t seed = 1; seed <= 20; ++seed) {
            Rng rng(1000 + seed);
            Call c;
            plant_table(c, n, rng, kNoiseSd);
            c.seed = seed;
            c.run();
            CHECK(c.status == TS_OK);
            for (size_t i = 0; i < n; ++i) CHECK(std::isfinite(c.lmean[i]) && std::isfinite(c.lsd[i]) && std::isfinite(c.lz[i]));
            CHECK(std::isfinite(c.sum.loo_r2) && std::isfinite(c.sum.loo_rmse) && c.sum.loo_rmse > 0);
            loo_cov += c.sum.loo_coverage90 * n; loo_total += n; loo_r2_min = std::min(loo_r2_min, c.sum.loo_r2);
            if (c.sum.trust == TS_TRUST_NONE) continue;
            Vec px, m(1), la(1), lb(1), oa(1), ob(1);
            for (int t = 0; t < 60; ++t) {
                double u[4] = {rng.uniform(), rng.uniform(), rng.uniform(), rng.uniform()};
                snap_plant(u);
                const double ynew = scrap_true(u) + kNoiseSd * rng.normal();
                CHECK(ts_predict(c.model.data(), c.model.size(), u, 1, m.data(), la.data(), lb.data(), oa.data(), ob.data()) == TS_OK);
                CHECK(la[0] <= m[0] && m[0] <= lb[0] && oa[0] <= la[0] + 1e-12 && ob[0] >= lb[0] - 1e-12);
                covered += (ynew >= oa[0] && ynew <= ob[0]);
                total += 1;
            }
        }
        std::printf("  n=%zu: 90 %% interval covered %.1f %% of %.0f new measurements; leave-one-out coverage %.1f %%, worst R2 %.2f\n",
                    (size_t)n, 100 * covered / total, total, 100 * loo_cov / loo_total, loo_r2_min);
        CHECK(covered / total >= 0.80 && covered / total <= 0.99);
    }
}

void test_determinism_and_duplicates() {
    std::printf("ml: same input gives the same bytes; repeated rows do not break the fit\n");
    Rng rng(31);
    Call a;
    plant_table(a, 16, rng, 0.3);
    a.n_suggest = 3;
    Call b = a;
    a.run(); b.run();
    CHECK(a.status == TS_OK && b.status == TS_OK);
    CHECK(std::memcmp(a.sx.data(), b.sx.data(), a.sx.size() * sizeof(double)) == 0);
    CHECK(std::memcmp(a.model.data(), b.model.data(), a.model.size() * sizeof(double)) == 0);
    CHECK(std::memcmp(a.lz.data(), b.lz.data(), a.lz.size() * sizeof(double)) == 0);
    Call d2 = a;
    d2.seed = 99; d2.run();
    CHECK(d2.status == TS_OK);
    Call r = a;  // every row twice, with its own measurement noise
    for (size_t i = 0; i < 16; ++i) { r.x.insert(r.x.end(), a.x.begin() + i * 4, a.x.begin() + i * 4 + 4); r.y.push_back(a.y[i] + 0.2 * rng.normal()); }
    r.run();
    CHECK(r.status == TS_OK && r.sum.mode == TS_MODE_MODEL && r.sum.n_distinct == 16);
    CHECK(r.sum.noise_fraction > 1e-6);
    // The predictor reproduces the data to within the noise at the training rows.
    Vec m(1), la(1), lb(1), oa(1), ob(1);
    int hit = 0;
    for (size_t i = 0; i < 16; ++i) {
        ts_predict(a.model.data(), a.model.size(), &a.x[i * 4], 1, m.data(), la.data(), lb.data(), oa.data(), ob.data());
        hit += (a.y[i] >= oa[0] && a.y[i] <= ob[0]);
    }
    CHECK(hit >= 14);
    // A setting that never changed is reported as untested and not ranked.
    Call u;
    u.d = 3;
    for (int i = 0; i < 12; ++i) { const double v[3] = {rng.uniform(), rng.uniform(), 0.4}; u.x.insert(u.x.end(), v, v + 3); u.y.push_back(2 * v[0] + v[1] * v[1] + 0.05 * rng.normal()); }
    u.run();
    CHECK(u.status == TS_OK && (u.flags[2] & TS_DIM_UNTESTED) && u.imp[2] == 0.0);
}

// ------------------------------------------------------------ planted truth
struct Outcome { double tool_gap, random_gap; };

// Gap above the optimum, in true scrap percent, of the trial with the lowest measured result.
double incumbent_gap(const Call &c, double (*truth)(const double *)) {
    size_t best = 0;
    for (size_t i = 1; i < c.y.size(); ++i) if (c.y[i] < c.y[best]) best = i;
    return truth(&c.x[best * 4]) - kOptValue;
}

Outcome planted_loop(uint64_t seed, size_t initial, size_t rounds, bool verbose) {
    Rng rng(seed);
    Call tool;
    plant_table(tool, initial, rng, kNoiseSd);
    Call rnd = tool;  // random search shares the first trials, then keeps drawing random points
    Rng rr(seed + 777);
    for (size_t r = 0; r < rounds; ++r) {
        tool.seed = seed * 100 + r;
        tool.run();
        if (tool.status != TS_OK) { std::printf("  seed %llu round %zu status %d\n", (unsigned long long)seed, r, tool.status); std::exit(2); }
        const double *u = tool.sx.data();
        if (!on_grid(u)) { ++g_failed; std::printf("  FAIL off-grid suggestion\n"); }
        for (size_t i = 0; i < tool.y.size(); ++i) if (dist4(u, &tool.x[i * 4]) < 1e-9) { ++g_failed; std::printf("  FAIL repeated trial\n"); }
        tool.x.insert(tool.x.end(), u, u + 4);
        tool.y.push_back(scrap_true(u) + kNoiseSd * rng.normal());
        double v[4] = {rr.uniform(), rr.uniform(), rr.uniform(), rr.uniform()};
        snap_plant(v);
        rnd.x.insert(rnd.x.end(), v, v + 4);
        rnd.y.push_back(scrap_true(v) + kNoiseSd * rr.normal());
        if (verbose) std::printf("    round %2zu: suggestion true scrap %.2f, best so far %.2f\n", r + 1, scrap_true(u), kOptValue + incumbent_gap(tool, scrap_true));
    }
    return {incumbent_gap(tool, scrap_true), incumbent_gap(rnd, scrap_true)};
}

void test_planted_truth() {
    std::printf("planted truth: 14 trials, then 15 suggest-and-measure rounds; optimum %.1f %% scrap, noise sd %.2f\n", kOptValue, kNoiseSd);
    const Outcome one = planted_loop(1, 14, 15, true);
    std::printf("  seed 1: best trial is %.2f above the optimum (%.1f %% of %.1f); random search %.2f above\n", one.tool_gap, 100 * one.tool_gap / kOptValue, kOptValue, one.random_gap);
    CHECK(one.tool_gap <= 0.10 * kOptValue);
    Vec tool_gaps, random_gaps;
    int wins = 0;
    for (uint64_t seed = 1; seed <= 20; ++seed) {
        const Outcome o = planted_loop(seed, 14, 15, false);
        tool_gaps.push_back(o.tool_gap); random_gaps.push_back(o.random_gap);
        wins += o.tool_gap < o.random_gap;
    }
    Vec t = tool_gaps, r = random_gaps;
    std::sort(t.begin(), t.end()); std::sort(r.begin(), r.end());
    const double med_t = 0.5 * (t[9] + t[10]), med_r = 0.5 * (r[9] + r[10]);
    std::printf("  20 seeds: median gap above optimum %.3f (tool) against %.3f (random search); tool better in %d of 20; worst tool gap %.2f\n", med_t, med_r, wins, t.back());
    CHECK(med_t < med_r);
    CHECK(med_t <= 0.10 * kOptValue);
    CHECK(wins >= 14);
}

// Same planted plant, other goals: maximise the negated scrap (yield) and hit a target.
double yield_true(const double *u) { return 100.0 - scrap_true(u); }
void test_other_goals() {
    std::printf("planted truth: maximise and target goals\n");
    double gap_max = 0, gap_rand = 0, gap_target = 0, gap_target_rand = 0;
    for (uint64_t seed = 1; seed <= 6; ++seed) {
        Rng rng(seed + 50), rr(seed + 900);
        Call mx;
        mx.d = 4; mx.step.assign(kPlantStep, kPlantStep + 4); mx.goal = TS_GOAL_MAXIMISE;
        Call tg = mx; tg.goal = TS_GOAL_TARGET; tg.target = 3.5;  // just above the best possible 3.0: a thin shell around the optimum
        Call rd = mx;
        for (int i = 0; i < 14; ++i) {
            double u[4] = {rng.uniform(), rng.uniform(), rng.uniform(), rng.uniform()};
            snap_plant(u);
            const double y = scrap_true(u) + kNoiseSd * rng.normal();
            for (Call *c : {&mx, &tg, &rd}) { c->x.insert(c->x.end(), u, u + 4); c->y.push_back(c == &tg ? y : 100.0 - y); }
        }
        for (int r = 0; r < 12; ++r) {
            mx.seed = tg.seed = seed * 10 + r;
            mx.run(); tg.run();
            CHECK(mx.status == TS_OK && tg.status == TS_OK);
            mx.x.insert(mx.x.end(), mx.sx.begin(), mx.sx.begin() + 4);
            mx.y.push_back(yield_true(mx.sx.data()) + kNoiseSd * rng.normal());
            tg.x.insert(tg.x.end(), tg.sx.begin(), tg.sx.begin() + 4);
            tg.y.push_back(scrap_true(tg.sx.data()) + kNoiseSd * rng.normal());
            double v[4] = {rr.uniform(), rr.uniform(), rr.uniform(), rr.uniform()};
            snap_plant(v);
            rd.x.insert(rd.x.end(), v, v + 4);
            rd.y.push_back(yield_true(v) + kNoiseSd * rr.normal());
        }
        auto best_by = [&](const Call &c, bool want_max) { size_t b = 0; for (size_t i = 1; i < c.y.size(); ++i) if (want_max ? c.y[i] > c.y[b] : c.y[i] < c.y[b]) b = i; return b; };
        gap_max += 100.0 - yield_true(&mx.x[best_by(mx, true) * 4]) - kOptValue;
        gap_rand += 100.0 - yield_true(&rd.x[best_by(rd, true) * 4]) - kOptValue;
        // True distance to the target at the trial whose measured result is closest to it.
        auto true_dist = [&](const Vec &xs, const Vec &ys) { size_t b = 0; for (size_t i = 1; i < ys.size(); ++i) if (std::fabs(ys[i] - 3.5) < std::fabs(ys[b] - 3.5)) b = i; return std::fabs(scrap_true(&xs[b * 4]) - 3.5); };
        gap_target += true_dist(tg.x, tg.y);
        Vec rx, ry;  // random search with the same 26 trials
        Rng r3(seed + 4242);
        for (int i = 0; i < 26; ++i) { double v[4] = {r3.uniform(), r3.uniform(), r3.uniform(), r3.uniform()}; snap_plant(v); rx.insert(rx.end(), v, v + 4); ry.push_back(scrap_true(v) + kNoiseSd * r3.normal()); }
        gap_target_rand += true_dist(rx, ry);
    }
    std::printf("  maximise: mean true gap %.3f (tool) against %.3f (random); target 3.5 %%: mean true distance %.3f (tool) against %.3f (random)\n", gap_max / 6, gap_rand / 6, gap_target / 6, gap_target_rand / 6);
    CHECK(gap_max < gap_rand);
    CHECK(gap_target < gap_target_rand);
}

}  // namespace

int main() {
    test_core_functions();
    test_core_predictor();
    test_bad_input();
    test_few_trials_branch();
    test_suggestion_rules();
    test_fit_and_calibration();
    test_determinism_and_duplicates();
    test_planted_truth();
    test_other_goals();
    std::printf("%d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
