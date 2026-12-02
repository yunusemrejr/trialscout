// trialscout ml: Gaussian-process fit, expected improvement, candidate search.
// Credit: Yunus Emre Vurgun & Fable 5.2. Licence MIT.
// Method, parameters and limits: docs/how-it-works.md.
#include "trialscout_ml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <vector>

#include "plb_linalg.hpp"

namespace {

using Vec = std::vector<double>;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kPi = 3.14159265358979323846;
constexpr double kZ90 = 1.6448536269514722;  // two-sided 90 % of the standard normal
constexpr size_t kHeader = 8;                // doubles before the process in a model buffer
constexpr double kMagic = 5100.0;            // identifies a trialscout model buffer

// Hyper-parameter bounds, in the log of each parameter (standardised result units).
constexpr double kLsMin = 0.05, kLsMax = 10.0;
constexpr double kSfMin = 0.01, kSfMax = 25.0;
constexpr double kSnMin = 1e-6, kSnMax = 2.0;
constexpr double kUntestedLs = 0.5;  // length-scale of a setting that never varied
// Weak log-normal priors that keep a 5 to 40 trial fit away from the corners
// (length-scale collapse, zero noise); they are far wider than the bounds.
constexpr double kPriorLsMed = 0.6, kPriorLsSd = 0.9;
constexpr double kPriorSfMed = 0.8, kPriorSfSd = 1.2;
constexpr double kPriorSnMed = 0.05, kPriorSnSd = 1.5;

// Trust rules (rules of thumb, documented in how-it-works.md).
// Evidence: the fitted model must beat "no relation" by a log marginal likelihood gain of
// ln(20) (a Bayes factor of 20, "strong" in Kass and Raftery 1995); twice that for "good".
// This guards against the tuned fit finding structure in noise, which the leave-one-out
// figures alone cannot rule out.
constexpr double kEvidenceNeeded = 2.995732273553991;  // ln 20
constexpr double kNoSignalR2 = 0.05;         // leave-one-out R2 below this: no model
constexpr double kNoSignalFraction = 0.10;   // signal share of the variance below this: no model
constexpr double kGoodR2 = 0.60;
constexpr double kGoodKappa = 1.8;
constexpr double kKappaMax = 4.0;

// Search sizes.
constexpr size_t kQuasi = 3200, kLocal = 800, kRefine = 10, kSpaceFilling = 2000;
constexpr size_t kExhaustiveMax = 6000;
constexpr double kEiFloor = 1e-9;  // standardised units: below this nothing is expected to improve

// ---------------------------------------------------------------- random numbers
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ^ 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() {  // splitmix64
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        double u = uniform();
        if (u < 1e-300) u = 1e-300;
        return std::sqrt(-2.0 * std::log(u)) * std::cos(2.0 * kPi * uniform());
    }
};

const unsigned kPrimes[TS_MAX_DIMS] = {2,  3,  5,  7,  11, 13, 17,  19,  23,  29,  31,
                                       37, 41, 43, 47, 53, 59, 61,  67,  71,  73,  79,
                                       83, 89, 97, 101, 103, 107, 109, 113, 127, 131};

double radical_inverse(size_t index, unsigned base) {
    double f = 1.0, r = 0.0;
    while (index > 0) {
        f /= base;
        r += f * static_cast<double>(index % base);
        index /= base;
    }
    return r;
}

// ---------------------------------------------------------------- the setting space
struct Space {
    size_t d = 0;
    Vec step, fixed;                 // fixed: NaN = free
    std::vector<size_t> free_dims;
    double sep = 0.0;                // smallest distance between a suggestion and any other point
    Vec avoid;                       // flat points to keep away from

    size_t max_index(size_t k) const { return static_cast<size_t>(std::floor(1.0 / step[k] + 1e-9)); }

    void snap(double *x) const {
        for (size_t k = 0; k < d; ++k) {
            if (!std::isnan(fixed[k])) {
                x[k] = fixed[k];
            } else if (step[k] > 0.0) {
                const double idx = std::min(std::max(std::round(x[k] / step[k]), 0.0),
                                            static_cast<double>(max_index(k)));
                x[k] = idx * step[k];
            } else {
                x[k] = std::min(std::max(x[k], 0.0), 1.0);
            }
        }
    }
    double dist(const double *a, const double *b) const {
        double s = 0.0;
        for (size_t k = 0; k < d; ++k) s += (a[k] - b[k]) * (a[k] - b[k]);
        return std::sqrt(s);
    }
    double nearest(const double *x) const {  // distance to the closest avoided point
        double best = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i + d <= avoid.size(); i += d) best = std::min(best, dist(x, &avoid[i]));
        return best;
    }
    bool admissible(const double *x) const { return nearest(x) >= sep; }
    void keep_away_from(const double *x) { avoid.insert(avoid.end(), x, x + d); }

    // Every grid point when all free settings are stepped and the grid is small.
    bool enumerate(Vec &out) const {
        double total = 1.0;
        for (size_t k : free_dims) {
            if (step[k] <= 0.0) return false;
            total *= static_cast<double>(max_index(k) + 1);
            if (total > static_cast<double>(kExhaustiveMax)) return false;
        }
        std::vector<size_t> idx(free_dims.size(), 0);
        Vec p(d);
        for (;;) {
            for (size_t k = 0; k < d; ++k) p[k] = fixed[k];
            for (size_t j = 0; j < free_dims.size(); ++j) p[free_dims[j]] = static_cast<double>(idx[j]) * step[free_dims[j]];
            out.insert(out.end(), p.begin(), p.end());
            size_t j = 0;
            while (j < idx.size() && ++idx[j] > max_index(free_dims[j])) idx[j++] = 0;
            if (j == idx.size()) break;
        }
        return true;
    }
};

// Seeded shifted Halton points over the free settings inside [lo, hi].
void quasi_random(Rng &rng, const Space &sp, size_t count, double lo, double hi, Vec &out) {
    Vec shift(sp.free_dims.size());
    for (double &s : shift) s = rng.uniform();
    Vec p(sp.d);
    for (size_t i = 0; i < count; ++i) {
        for (size_t k = 0; k < sp.d; ++k) p[k] = sp.fixed[k];
        for (size_t j = 0; j < sp.free_dims.size(); ++j) {
            double u = radical_inverse(i + 1, kPrimes[j]) + shift[j];
            u -= std::floor(u);
            p[sp.free_dims[j]] = lo + (hi - lo) * u;
        }
        sp.snap(p.data());
        out.insert(out.end(), p.begin(), p.end());
    }
}

// ---------------------------------------------------------------- the process
struct Hyper {
    Vec ls;
    double sf2 = 1.0, sn2 = 0.1;
};

// Fills a process buffer for training points X (m*d) and standardised results z.
// Returns false when the matrix cannot be factored; jitter_abs is the diagonal added.
bool build_gp(const double *X, const double *z, size_t m, size_t d, const Hyper &h, Vec &buf,
              double *jitter_abs) {
    buf.assign(ts_gp_buffer_len(m, d), 0.0);
    ts_gp gp;
    if (ts_gp_view(buf.data(), buf.size(), m, d, &gp) != TS_OK) return false;
    gp.hyper[0] = h.sf2;
    gp.hyper[1] = h.sn2;
    std::copy(h.ls.begin(), h.ls.end(), gp.lengthscale);
    std::copy(X, X + m * d, gp.x);
    plb::Matrix K(m, m, 0.0);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            const double v = h.sf2 * ts_matern52_ard(X + i * d, X + j * d, gp.lengthscale, d);
            K(i, j) = v;
            K(j, i) = v;
        }
        K(i, i) += h.sn2;
    }
    const plb::Cholesky f = plb::cholesky_factor(K, 1e-10, 6);
    if (!f.ok()) return false;
    std::copy(f.L.data.begin(), f.L.data.end(), gp.chol);
    plb::Vec alpha;
    if (plb::cholesky_solve(f, plb::Vec(z, z + m), alpha) != plb::Status::ok) return false;
    std::copy(alpha.begin(), alpha.end(), gp.alpha);
    if (jitter_abs) *jitter_abs = f.jitter;
    return true;
}

double log_marginal(const Vec &buf, size_t n, size_t d, const double *z) {
    ts_gp gp;
    ts_gp_view(const_cast<double *>(buf.data()), buf.size(), n, d, &gp);
    double fit = 0.0, logdet = 0.0;
    for (size_t i = 0; i < n; ++i) {
        fit += z[i] * gp.alpha[i];
        logdet += std::log(gp.chol[i * n + i]);
    }
    return -0.5 * fit - logdet - 0.5 * static_cast<double>(n) * std::log(2.0 * kPi);
}

struct Fit {
    Hyper h;
    Vec varied_ls;  // unused entries are kUntestedLs
    std::vector<char> varied;
    double objective = 1e300;
    int restarts_ok = 0, restarts = 0;
};

// Upper 5 % point of Student's t with nu degrees of freedom, relative to the normal one
// (Cornish-Fisher series, accurate to about 1 % for nu >= 3). Widens intervals when the
// parameters were estimated from few trials.
double t_factor(double nu) {
    const double z = kZ90, z3 = z * z * z, z5 = z3 * z * z;
    const double t = z + (z3 + z) / (4.0 * nu) + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * nu * nu);
    return t / z;
}

double log_normal_penalty(double logv, double median, double sd) {
    const double t = (logv - std::log(median)) / sd;
    return 0.5 * t * t;
}

// Maximum a posteriori fit by seeded multi-start Nelder-Mead in log space with box bounds.
bool fit_hyper(const double *X, const double *z, size_t n, size_t d, uint64_t seed, Fit &fit) {
    fit.varied.assign(d, 0);
    std::vector<size_t> vdims;
    for (size_t k = 0; k < d; ++k) {
        double lo = 1e300, hi = -1e300;
        for (size_t i = 0; i < n; ++i) {
            lo = std::min(lo, X[i * d + k]);
            hi = std::max(hi, X[i * d + k]);
        }
        if (hi - lo > 1e-9) {
            fit.varied[k] = 1;
            vdims.push_back(k);
        }
    }
    const size_t nv = vdims.size();
    const size_t p = nv + 2;
    Vec lower(p), upper(p);
    for (size_t j = 0; j < nv; ++j) { lower[j] = std::log(kLsMin); upper[j] = std::log(kLsMax); }
    lower[nv] = std::log(kSfMin);     upper[nv] = std::log(kSfMax);
    lower[nv + 1] = std::log(kSnMin); upper[nv + 1] = std::log(kSnMax);

    auto unpack = [&](const Vec &theta, Hyper &h) {
        h.ls.assign(d, kUntestedLs);
        for (size_t j = 0; j < nv; ++j) h.ls[vdims[j]] = std::exp(theta[j]);
        h.sf2 = std::exp(theta[nv]);
        h.sn2 = std::exp(theta[nv + 1]);
    };
    Vec buf;
    auto objective = [&](const Vec &theta) {
        double penalty = 0.0;
        Vec t(p);
        for (size_t j = 0; j < p; ++j) {
            t[j] = std::min(std::max(theta[j], lower[j]), upper[j]);
            penalty += 1e3 * (theta[j] - t[j]) * (theta[j] - t[j]);
        }
        Hyper h;
        unpack(t, h);
        if (!build_gp(X, z, n, d, h, buf, nullptr)) return 1e10;
        const double lml = log_marginal(buf, n, d, z);
        if (!std::isfinite(lml)) return 1e10;
        double prior = log_normal_penalty(t[nv], kPriorSfMed, kPriorSfSd) +
                       log_normal_penalty(t[nv + 1], kPriorSnMed, kPriorSnSd);
        for (size_t j = 0; j < nv; ++j) prior += log_normal_penalty(t[j], kPriorLsMed, kPriorLsSd);
        return -lml + prior + penalty;
    };

    std::vector<Vec> starts;
    auto add_start = [&](double ls, double sf, double sn) {
        Vec t(p);
        for (size_t j = 0; j < nv; ++j) t[j] = std::log(ls);
        t[nv] = std::log(sf);
        t[nv + 1] = std::log(sn);
        starts.push_back(t);
    };
    add_start(0.6, 0.8, 0.05);   // typical
    add_start(2.0, 1.0, 0.05);   // smooth
    add_start(0.15, 0.8, 0.2);   // rough
    add_start(0.6, 0.3, 0.7);    // mostly noise
    Rng rng(seed ^ 0xA5A5F00DULL);
    const size_t extra = n <= 60 ? 4 : 0;  // keep large tables fast
    for (size_t e = 0; e < extra; ++e) {
        Vec t(p);
        for (size_t j = 0; j < nv; ++j) t[j] = std::log(0.1) + rng.uniform() * (std::log(3.0) - std::log(0.1));
        t[nv] = std::log(0.1) + rng.uniform() * (std::log(3.0) - std::log(0.1));
        t[nv + 1] = std::log(1e-3) + rng.uniform() * (std::log(1.0) - std::log(1e-3));
        starts.push_back(t);
    }

    Vec best_theta;
    double best_f = 1e300;
    plb::NelderMeadOptions opt;
    opt.step = 0.4;
    opt.tolerance = 1e-7;
    opt.max_iterations = static_cast<int>(250 * p);
    fit.restarts = static_cast<int>(starts.size());
    for (const Vec &s : starts) {
        const plb::NelderMeadResult r = plb::nelder_mead(objective, s, opt);
        if (!r.ok() || !(r.fx < 1e9)) continue;
        ++fit.restarts_ok;
        if (r.fx < best_f) { best_f = r.fx; best_theta = r.x; }
    }
    if (fit.restarts_ok == 0) return false;
    opt.step = 0.1;  // polish from the best start
    const plb::NelderMeadResult r = plb::nelder_mead(objective, best_theta, opt);
    if (r.ok() && r.fx < best_f) { best_f = r.fx; best_theta = r.x; }
    for (size_t j = 0; j < p; ++j) best_theta[j] = std::min(std::max(best_theta[j], lower[j]), upper[j]);
    unpack(best_theta, fit.h);
    fit.objective = best_f;
    return true;
}

// ---------------------------------------------------------------- goals and scores
struct Scorer {
    int32_t goal = TS_GOAL_MINIMISE;
    double target_z = 0.0;  // standardised target
    double best = 0.0;      // smallest loss at the tried points' posterior means

    double loss(double mean) const {
        if (goal == TS_GOAL_MAXIMISE) return -mean;
        if (goal == TS_GOAL_TARGET) return std::fabs(mean - target_z);
        return mean;
    }
    double ei(double mean, double sd) const {
        if (goal == TS_GOAL_TARGET) return ts_ei_target(mean, sd, target_z, best);
        return ts_ei_minimise(goal == TS_GOAL_MAXIMISE ? -mean : mean, sd, best);
    }
};

struct Evaluator {  // scores settings against one process
    ts_gp gp{};
    Vec scratch;
    Evaluator(const Vec &buf, size_t n, size_t d) {
        ts_gp_view(const_cast<double *>(buf.data()), buf.size(), n, d, &gp);  // read-only use
        scratch.assign(ts_gp_scratch_len(n) + 1, 0.0);
    }
    void predict(const double *x, double *mean, double *sd) {
        double v = 0.0;
        ts_gp_predict(&gp, x, mean, &v, scratch.data());
        *sd = std::sqrt(v);
    }
};

// Greedy pattern search over the free settings: continuous settings move by a
// shrinking step, stepped settings by whole grid steps. Hard constraint: admissible.
template <class Score>
void refine(const Space &sp, Vec &x, double &fx, const Score &score) {
    double delta = 0.1;
    int evals = 0;
    Vec trial(sp.d);
    while (delta >= 1e-3 && evals < 600) {
        bool moved = false;
        for (size_t k : sp.free_dims) {
            const double move = sp.step[k] > 0.0 ? sp.step[k] * std::max(1.0, std::round(delta / sp.step[k])) : delta;
            for (int sign = -1; sign <= 1; sign += 2) {
                trial = x;
                trial[k] += sign * move;
                sp.snap(trial.data());
                if (trial[k] == x[k]) continue;
                ++evals;
                const double f = sp.admissible(trial.data()) ? score(trial.data()) : -1.0;
                if (f > fx) { x = trial; fx = f; moved = true; }
            }
        }
        if (!moved) delta *= 0.5;
    }
}

// Best admissible point of a score over quasi-random plus local candidates.
template <class Score>
bool maximise(Rng &rng, const Space &sp, const Vec &around, const Score &score, Vec &best_x, double &best_f) {
    Vec cand;
    if (!sp.enumerate(cand)) {
        quasi_random(rng, sp, kQuasi, 0.0, 1.0, cand);
        const size_t n_around = around.size() / sp.d;
        Vec p(sp.d);
        for (size_t i = 0; i < kLocal && n_around > 0; ++i) {
            const double sd = i % 3 == 0 ? 0.03 : (i % 3 == 1 ? 0.08 : 0.15);
            const size_t b = (i / 3) % n_around;
            for (size_t k = 0; k < sp.d; ++k) p[k] = around[b * sp.d + k];
            for (size_t k : sp.free_dims) p[k] += sd * rng.normal();
            sp.snap(p.data());
            cand.insert(cand.end(), p.begin(), p.end());
        }
    }
    const size_t m = cand.size() / sp.d;
    std::vector<std::pair<double, size_t>> scored;  // (score, index)
    for (size_t i = 0; i < m; ++i) {
        const double *x = &cand[i * sp.d];
        if (sp.admissible(x)) scored.emplace_back(score(x), i);
    }
    if (scored.empty()) return false;
    std::stable_sort(scored.begin(), scored.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    best_f = -1.0;
    for (size_t r = 0; r < std::min(kRefine, scored.size()); ++r) {
        Vec x(cand.begin() + scored[r].second * sp.d, cand.begin() + (scored[r].second + 1) * sp.d);
        double f = scored[r].first;
        refine(sp, x, f, score);
        if (f > best_f) { best_f = f; best_x = x; }
    }
    return true;
}

// Space-filling suggestions: the candidate farthest from every point to avoid.
size_t space_filling(Rng &rng, Space &sp, size_t count, Vec &out) {
    size_t made = 0;
    for (; made < count; ++made) {
        Vec cand;
        if (!sp.enumerate(cand)) quasi_random(rng, sp, kSpaceFilling, 0.1, 0.9, cand);
        const size_t m = cand.size() / sp.d;
        Vec centre(sp.d, 0.5);
        for (size_t k = 0; k < sp.d; ++k) if (!std::isnan(sp.fixed[k])) centre[k] = sp.fixed[k];
        double best = -1.0;
        size_t pick = m;
        for (size_t i = 0; i < m; ++i) {
            const double *x = &cand[i * sp.d];
            const double near = sp.nearest(x);
            if (near < sp.sep) continue;
            // With nothing to avoid, the point closest to the middle of the ranges.
            const double s = std::isinf(near) ? -sp.dist(x, centre.data()) : near;
            if (pick == m || s > best) { best = s; pick = i; }
        }
        if (pick == m) break;
        out.insert(out.end(), cand.begin() + pick * sp.d, cand.begin() + (pick + 1) * sp.d);
        sp.keep_away_from(&cand[pick * sp.d]);
    }
    return made;
}

// ---------------------------------------------------------------- validation helpers
bool all_finite(const double *p, size_t n) {
    for (size_t i = 0; i < n; ++i) if (!std::isfinite(p[i])) return false;
    return true;
}
bool in_unit(const double *p, size_t n) {
    for (size_t i = 0; i < n; ++i) if (!(p[i] >= -1e-9 && p[i] <= 1.0 + 1e-9)) return false;
    return true;
}

void fill_nan(double *p, size_t n) { if (p) std::fill(p, p + n, kNaN); }

void write_header(const ts_outputs &out, size_t n, size_t d, double y_mean, double y_sd, double kappa, int32_t trust) {
    if (!out.model || out.model_len < kHeader) return;
    out.model[0] = kMagic;
    out.model[1] = static_cast<double>(n);
    out.model[2] = static_cast<double>(d);
    out.model[3] = y_mean;
    out.model[4] = y_sd;
    out.model[5] = kappa;
    out.model[6] = static_cast<double>(trust);
    out.model[7] = 0.0;
}

int32_t run(const ts_inputs &in, const ts_outputs &out) {
    const size_t n = in.n_trials, d = in.n_dims;
    // ---- validate at the boundary
    if (!out.summary || !out.suggest_x || !out.suggest_mean || !out.suggest_lo || !out.suggest_hi ||
        !out.suggest_ei || !out.suggest_kind || !out.lengthscale || !out.importance || !out.dim_flags)
        return TS_ERR_ARG;
    if (d == 0 || in.n_suggest == 0 || in.n_suggest > TS_MAX_SUGGEST) return TS_ERR_ARG;
    if (d > TS_MAX_DIMS || n > TS_MAX_TRIALS || in.n_planned > TS_MAX_TRIALS) return TS_ERR_TOO_MANY;
    if ((n > 0 && (!in.x || !in.y || !out.loo_mean || !out.loo_sd || !out.loo_z)) ||
        (in.n_planned > 0 && !in.x_planned))
        return TS_ERR_ARG;
    if (in.goal < TS_GOAL_MINIMISE || in.goal > TS_GOAL_TARGET) return TS_ERR_ARG;
    if (out.model && out.model_len < ts_model_len(n, d)) return TS_ERR_BUFFER;
    if ((n > 0 && !(all_finite(in.x, n * d) && all_finite(in.y, n))) ||
        (in.n_planned > 0 && !all_finite(in.x_planned, in.n_planned * d)) ||
        (in.goal == TS_GOAL_TARGET && !std::isfinite(in.target)))
        return TS_ERR_NONFINITE;
    if ((n > 0 && !in_unit(in.x, n * d)) || (in.n_planned > 0 && !in_unit(in.x_planned, in.n_planned * d)))
        return TS_ERR_ARG;

    Space sp;
    sp.d = d;
    sp.step.assign(d, 0.0);
    sp.fixed.assign(d, kNaN);
    for (size_t k = 0; k < d; ++k) {
        if (in.step) {
            if (!(in.step[k] >= 0.0 && in.step[k] <= 1.0)) return TS_ERR_ARG;
            sp.step[k] = in.step[k];
        }
        if (in.fixed && !std::isnan(in.fixed[k])) {
            if (!(in.fixed[k] >= 0.0 && in.fixed[k] <= 1.0)) return TS_ERR_ARG;
            sp.fixed[k] = in.fixed[k];
        } else {
            sp.free_dims.push_back(k);
        }
    }
    if (sp.free_dims.empty()) return TS_ERR_ARG;
    sp.sep = 0.02 * std::sqrt(static_cast<double>(sp.free_dims.size()));
    for (size_t i = 0; i < n * d; i += d) sp.keep_away_from(in.x + i);
    for (size_t i = 0; i < in.n_planned * d; i += d) sp.keep_away_from(in.x_planned + i);

    // ---- summary defaults
    ts_summary &S = *out.summary;
    std::memset(&S, 0, sizeof S);
    for (double *f : {&S.y_mean, &S.y_sd, &S.signal_var, &S.noise_var, &S.noise_fraction, &S.loo_r2, &S.loo_rmse,
                      &S.loo_coverage90, &S.evidence, &S.evidence_needed, &S.log_likelihood, &S.max_ei, &S.best_model_value})
        *f = kNaN;
    S.kappa = 1.0;
    S.min_trials = 2 * sp.free_dims.size() + 1;
    S.trust = TS_TRUST_NONE;
    const size_t ns = in.n_suggest;
    fill_nan(out.suggest_x, ns * d); fill_nan(out.suggest_mean, ns); fill_nan(out.suggest_lo, ns);
    fill_nan(out.suggest_hi, ns); fill_nan(out.suggest_ei, ns);
    fill_nan(out.lengthscale, d); fill_nan(out.importance, d);
    fill_nan(out.loo_mean, n); fill_nan(out.loo_sd, n); fill_nan(out.loo_z, n);
    for (size_t k = 0; k < d; ++k) out.dim_flags[k] = std::isnan(sp.fixed[k]) ? 0 : TS_DIM_FIXED;
    for (size_t i = 0; i < ns; ++i) out.suggest_kind[i] = TS_KIND_SPACE_FILLING;

    // ---- results: constant check, standardisation, distinct settings
    double y_mean = 0.0, y_sd = 1.0;
    if (n >= 2) {
        double lo = in.y[0], hi = in.y[0], big = 0.0;
        for (size_t i = 0; i < n; ++i) { lo = std::min(lo, in.y[i]); hi = std::max(hi, in.y[i]); big = std::max(big, std::fabs(in.y[i])); }
        if (hi - lo <= 1e-12 * (1.0 + big)) return TS_ERR_CONSTANT;
        y_mean = std::accumulate(in.y, in.y + n, 0.0) / static_cast<double>(n);
        double ss = 0.0;
        for (size_t i = 0; i < n; ++i) ss += (in.y[i] - y_mean) * (in.y[i] - y_mean);
        y_sd = std::sqrt(ss / static_cast<double>(n - 1));
    }
    S.y_mean = n >= 2 ? y_mean : kNaN;
    S.y_sd = n >= 2 ? y_sd : kNaN;
    for (size_t i = 0; i < n; ++i) {
        bool seen = false;
        for (size_t j = 0; j < i && !seen; ++j) {
            seen = true;
            for (size_t k = 0; k < d && seen; ++k) seen = std::fabs(in.x[i * d + k] - in.x[j * d + k]) <= 1e-9;
        }
        if (!seen) ++S.n_distinct;
    }
    write_header(out, 0, d, y_mean, y_sd, 1.0, TS_TRUST_NONE);

    Rng rng(in.seed);
    auto finish_space_filling = [&](int32_t mode) -> int32_t {
        S.mode = mode;
        Vec pts;
        S.n_suggested = space_filling(rng, sp, ns, pts);
        if (S.n_suggested == 0) return TS_ERR_NO_CANDIDATE;
        std::copy(pts.begin(), pts.end(), out.suggest_x);
        return TS_OK;
    };
    if (S.n_distinct < S.min_trials) return finish_space_filling(TS_MODE_FEW_TRIALS);

    // ---- fit
    Vec z(n);
    for (size_t i = 0; i < n; ++i) z[i] = (in.y[i] - y_mean) / y_sd;
    Fit fit;
    if (!fit_hyper(in.x, z.data(), n, d, in.seed, fit)) return TS_ERR_FIT;
    Vec buf;
    double jitter = 0.0;
    if (!build_gp(in.x, z.data(), n, d, fit.h, buf, &jitter)) return TS_ERR_FIT;
    ts_gp gp;
    ts_gp_view(buf.data(), buf.size(), n, d, &gp);

    // ---- leave-one-out: with P = (K + noise I)^-1, mean_i = z_i - alpha_i / P_ii, var_i = 1 / P_ii
    Vec pii(n, 0.0), col(n);
    for (size_t j = 0; j < n; ++j) {  // column j of L^-1, accumulated into diag(L^-T L^-1)
        for (size_t i = 0; i < n; ++i) {
            double s = i == j ? 1.0 : 0.0;
            for (size_t k = j; k < i; ++k) s -= gp.chol[i * n + k] * col[k];
            col[i] = i < j ? 0.0 : s / gp.chol[i * n + i];
        }
        for (size_t i = j; i < n; ++i) pii[j] += col[i] * col[i];
    }
    double ss_err = 0.0, ss_tot = 0.0, ss_z = 0.0;
    size_t inside = 0;
    for (size_t i = 0; i < n; ++i) {
        const double sd = 1.0 / std::sqrt(pii[i]);
        const double err = gp.alpha[i] / pii[i];
        const double zs = err / sd;
        out.loo_mean[i] = (z[i] - err) * y_sd + y_mean;
        out.loo_sd[i] = sd * y_sd;
        out.loo_z[i] = zs;
        ss_err += err * err;
        ss_tot += z[i] * z[i];
        ss_z += zs * zs;
        if (std::fabs(zs) <= kZ90) ++inside;
    }
    S.fit_done = 1;
    S.restarts = fit.restarts;
    S.restarts_ok = fit.restarts_ok;
    S.signal_var = fit.h.sf2;
    S.noise_var = fit.h.sn2;
    S.noise_fraction = fit.h.sn2 / (fit.h.sf2 + fit.h.sn2);
    S.jitter = jitter / fit.h.sf2;
    S.log_likelihood = log_marginal(buf, n, d, z.data()) - static_cast<double>(n) * std::log(y_sd);
    {
        const double nn = static_cast<double>(n);
        const double var0 = ss_tot / nn;  // null model: results are independent with one variance
        const double null_lml = -0.5 * nn * std::log(2.0 * kPi * var0) - 0.5 * nn;
        S.evidence = log_marginal(buf, n, d, z.data()) - null_lml;
        S.evidence_needed = kEvidenceNeeded;
    }
    S.loo_r2 = 1.0 - ss_err / ss_tot;
    S.loo_rmse = std::sqrt(ss_err / static_cast<double>(n)) * y_sd;
    S.loo_coverage90 = static_cast<double>(inside) / static_cast<double>(n);
    {
        size_t nvar = 0;
        for (size_t k = 0; k < d; ++k) nvar += fit.varied[k] ? 1 : 0;
        const double nu = std::max(static_cast<double>(n) - static_cast<double>(nvar + 2), 3.0);
        const double rms = std::min(std::max(std::sqrt(ss_z / static_cast<double>(n)), 1.0), kKappaMax);
        S.kappa = rms * t_factor(nu);
    }
    if (!all_finite(out.loo_z, n) || !std::isfinite(S.loo_r2)) return TS_ERR_FIT;

    // ---- length-scales, flags, importance, trust
    bool rough = false;
    double inv_sum = 0.0;
    for (size_t k = 0; k < d; ++k) {
        out.lengthscale[k] = fit.h.ls[k];
        if (!fit.varied[k]) { out.dim_flags[k] |= TS_DIM_UNTESTED; continue; }
        if (fit.h.ls[k] <= kLsMin * 1.001) { out.dim_flags[k] |= TS_DIM_SHORT_BOUND; rough = true; }
        if (fit.h.ls[k] >= kLsMax / 1.001) out.dim_flags[k] |= TS_DIM_LONG_BOUND;
        inv_sum += 1.0 / fit.h.ls[k];
    }
    if (S.loo_r2 < kNoSignalR2 || (1.0 - S.noise_fraction) < kNoSignalFraction || S.evidence < S.evidence_needed) S.trust = TS_TRUST_NONE;
    else if (S.loo_r2 >= kGoodR2 && S.kappa <= kGoodKappa && !rough && S.evidence >= 2.0 * kEvidenceNeeded) S.trust = TS_TRUST_GOOD;
    else S.trust = TS_TRUST_LIMITED;
    if (out.model) {
        write_header(out, n, d, y_mean, y_sd, S.kappa, S.trust);
        std::copy(buf.begin(), buf.end(), out.model + kHeader);
    }
    if (S.trust == TS_TRUST_NONE) return finish_space_filling(TS_MODE_NO_SIGNAL);
    for (size_t k = 0; k < d; ++k) out.importance[k] = fit.varied[k] ? (1.0 / fit.h.ls[k]) / inv_sum : 0.0;

    // ---- score of the best tried point: smallest loss at the posterior means
    Scorer sc;
    sc.goal = in.goal;
    sc.target_z = in.goal == TS_GOAL_TARGET ? (in.target - y_mean) / y_sd : 0.0;
    Evaluator real(buf, n, d);
    sc.best = std::numeric_limits<double>::infinity();
    double lie = 0.0;
    Vec best_pts;  // the five best tried points, for local candidates
    {
        std::vector<std::pair<double, size_t>> order;
        Vec mean_z(n);
        for (size_t i = 0; i < n; ++i) {
            double sd;
            real.predict(in.x + i * d, &mean_z[i], &sd);
            order.emplace_back(sc.loss(mean_z[i]), i);
        }
        std::stable_sort(order.begin(), order.end());
        sc.best = order[0].first;
        lie = mean_z[order[0].second];
        S.best_model_index = order[0].second;
        S.best_model_value = lie * y_sd + y_mean;
        for (size_t r = 0; r < std::min<size_t>(5, n); ++r)
            best_pts.insert(best_pts.end(), in.x + order[r].second * d, in.x + (order[r].second + 1) * d);
    }

    // ---- suggestions: constant liar over the planned rows and each earlier suggestion
    Vec Xaug(in.x, in.x + n * d), zaug(z);
    for (size_t i = 0; i < in.n_planned; ++i) {
        Xaug.insert(Xaug.end(), in.x_planned + i * d, in.x_planned + (i + 1) * d);
        zaug.push_back(lie);
    }
    S.mode = TS_MODE_MODEL;
    for (size_t s = 0; s < ns; ++s) {
        Vec gbuf;
        const Vec *use = &buf;
        size_t m = zaug.size();
        if (m != n) {
            if (!build_gp(Xaug.data(), zaug.data(), m, d, fit.h, gbuf, nullptr)) break;
            use = &gbuf;
        }
        Evaluator ev(*use, m, d);
        auto ei_score = [&](const double *x) {
            double mean, sd;
            ev.predict(x, &mean, &sd);
            return sc.ei(mean, sd);
        };
        Vec x;
        double f = 0.0;
        int32_t kind = TS_KIND_IMPROVEMENT;
        if (!maximise(rng, sp, best_pts, ei_score, x, f)) break;
        if (f <= kEiFloor) {  // nothing is expected to improve: learn where the model is least sure
            auto sd_score = [&](const double *p) {
                double mean, sd;
                ev.predict(p, &mean, &sd);
                return sd;
            };
            if (!maximise(rng, sp, best_pts, sd_score, x, f)) break;
            kind = TS_KIND_UNCERTAINTY;
        }
        double mean, sd, ei;
        real.predict(x.data(), &mean, &sd);
        ei = kind == TS_KIND_IMPROVEMENT ? sc.ei(mean, sd) : 0.0;
        const double half = kZ90 * S.kappa * std::sqrt(sd * sd + fit.h.sn2);
        std::copy(x.begin(), x.end(), out.suggest_x + s * d);
        out.suggest_kind[s] = kind;
        out.suggest_mean[s] = mean * y_sd + y_mean;
        out.suggest_lo[s] = (mean - half) * y_sd + y_mean;
        out.suggest_hi[s] = (mean + half) * y_sd + y_mean;
        out.suggest_ei[s] = ei * y_sd;
        sp.keep_away_from(x.data());
        Xaug.insert(Xaug.end(), x.begin(), x.end());
        zaug.push_back(lie);
        ++S.n_suggested;
    }
    if (S.n_suggested == 0) return TS_ERR_NO_CANDIDATE;
    S.max_ei = out.suggest_ei[0];
    return TS_OK;
}

}  // namespace

extern "C" {

size_t ts_model_len(size_t n_trials, size_t n_dims) { return kHeader + ts_gp_buffer_len(n_trials, n_dims); }

int32_t ts_run(const ts_inputs *in, const ts_outputs *out) {
    if (!in || !out) return TS_ERR_ARG;
    try {
        return run(*in, *out);
    } catch (const std::bad_alloc &) {
        return TS_ERR_INTERNAL;
    } catch (...) {
        return TS_ERR_INTERNAL;
    }
}

int32_t ts_predict(const double *model, size_t model_len, const double *x, size_t m, double *mean,
                   double *latent_lo, double *latent_hi, double *obs_lo, double *obs_hi) {
    if (!model || !x || !mean || !latent_lo || !latent_hi || !obs_lo || !obs_hi) return TS_ERR_ARG;
    if (model_len < kHeader || model[0] != kMagic) return TS_ERR_ARG;
    const size_t n = static_cast<size_t>(model[1]), d = static_cast<size_t>(model[2]);
    if (d == 0 || d > TS_MAX_DIMS || n > TS_MAX_TRIALS || model_len < ts_model_len(n, d)) return TS_ERR_BUFFER;
    if (static_cast<int32_t>(model[6]) == TS_TRUST_NONE) return TS_ERR_UNTRUSTED;
    if (!all_finite(x, m * d)) return TS_ERR_NONFINITE;
    ts_gp gp;
    if (ts_gp_view(const_cast<double *>(model) + kHeader, model_len - kHeader, n, d, &gp) != TS_OK) return TS_ERR_ARG;
    const double y_mean = model[3], y_sd = model[4], kappa = model[5];
    try {
        Vec scratch(ts_gp_scratch_len(n) + 1);
        for (size_t i = 0; i < m; ++i) {
            double mz, vz;
            const int32_t st = ts_gp_predict(&gp, x + i * d, &mz, &vz, scratch.data());
            if (st != TS_OK) return st;
            const double lat = kZ90 * kappa * std::sqrt(vz);
            const double obs = kZ90 * kappa * std::sqrt(vz + gp.hyper[1]);
            mean[i] = mz * y_sd + y_mean;
            latent_lo[i] = (mz - lat) * y_sd + y_mean;
            latent_hi[i] = (mz + lat) * y_sd + y_mean;
            obs_lo[i] = (mz - obs) * y_sd + y_mean;
            obs_hi[i] = (mz + obs) * y_sd + y_mean;
        }
    } catch (...) {
        return TS_ERR_INTERNAL;
    }
    return TS_OK;
}

}  // extern "C"
