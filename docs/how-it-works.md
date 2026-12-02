# How trialscout works

Credit: Yunus Emre Vurgun & Fable 5.2. Licence MIT.

## Part 1. In plain words

### The problem

You are setting up a machine. There are knobs: melt temperature, holding pressure, cooling time, injection speed. There is one number that tells you whether the setting is good, for example the percentage of scrap. Every trial costs material and time, so you cannot try every combination. Most people turn one knob at a time and follow their feel. That works, but it needs many trials, and it misses the cases where two knobs act together (a hotter melt may want a shorter cooling time).

### The idea

Imagine looking for the lowest point of a hilly field in thick fog. You can only learn the height of the ground where you stand. After a few visits you start to guess the shape: "it falls towards the east". A good searcher then picks the next place to visit by asking two questions at once: where do I expect low ground, and where am I so unsure that there might be low ground I have not seen?

trialscout does this with your trial table. From the rows you give it, it builds a smooth picture of how the result changes with each setting, including how unsure that picture is in places you have not tried. It then proposes the next setting with the best chance of beating your best result so far. You run that trial, add the row, and ask again. Each round the picture gets sharper.

### What you do

1. Keep a table: one row per trial, one column per setting, one column for the result.
2. Run trialscout on it. It prints the setting to try next, the result it expects there, and a range in which the real result should fall nine times out of ten.
3. Run the trial on the machine, add the row with the measured result, run trialscout again.

A row with a setting but no result is read as "planned, not measured yet". trialscout will not suggest a point next to it.

### What the numbers mean

* **Predicted result and 90 % range.** The tool expects this result at the suggested setting. About nine measurements out of ten should land inside the range. The range includes the ordinary scatter between two identical trials. A wide range means the tool is unsure, which is a reason to try that point, not to distrust the tool.
* **Expected improvement.** How much better than your current best the next trial is expected to be, averaged over what could happen. A small number means the tool sees little left to gain; a large number means a lot may still be won.
* **Which settings matter most.** A bar for each setting. A long bar means the result changes quickly when that knob moves. A setting that you never changed in your trials is marked "untested": the tool knows nothing about it.
* **How good is the model.** The tool hides one trial at a time, predicts it from the others, and compares with what you measured. If those predictions are good, the picture can be trusted for nearby settings. If not, it says so.

### When the tool says it cannot tell

trialscout would rather tell you so than guess. It does not use its model, and says why, in these cases:

* **Too few trials.** A model of N free settings needs at least 2 x N + 1 different trials. Before that, you get "exploration points": settings chosen to be as different from everything tried so far as possible, without a prediction. They teach the tool the most per trial.
* **No visible relation.** If the trials so far look the same as random scatter, the tool says the settings do not yet explain the result, and again proposes exploration points. This also happens when the measuring noise is larger than the effect of the knobs.
* **All results identical.** Nothing can be learned from a table where every result is the same number. The tool says so and stops.
* **No candidate remains.** Every allowed combination may already be in the table or too close to a trial, planned row or earlier suggestion. The minimum distance is 0.02 times the square root of the number of free settings, in scaled units.

### What it is not

A suggestion is a proposal. The tool knows nothing about safety limits, tool wear or what the machine can survive. It only knows the table. The operator must judge every suggestion against the real limits of the machine before running it. Ranges you give with `--range` are how you tell the tool where it may look. The tool never writes to a machine.

It also assumes that two trials with nearly the same settings give nearly the same result, apart from measuring noise. If your process has cliffs (a mould that suddenly short-shots below a certain pressure), the picture is only valid on one side of the cliff.

### Why this matters

Each trial uses material, machine time and operator time. The tool leaves a record: the table, the picture, and a statement of how sure it is. Anyone can read it and see why a setting was chosen.

---

## Part 2. The method in exact terms

The code lives in `core/` (C99, no allocation) and `ml/` (C++17). The Rust program only reads files, calls these functions through safe wrappers, and writes reports. Every figure below is what the code does.

### 2.1 Inputs and scaling

* n measured trials, d settings. Setting k is scaled to 0..1 on its range: u = (value - lo) / (hi - lo). Default range: observed minimum and maximum widened by 10 % of the spread on each side. A setting that never changes and has no given range is held fixed. If all settings are held, provide a range with `--range NAME=lo:hi` for at least one setting you can change. A header without trial rows is an error.
* Result y is standardised: z_i = (y_i - mean) / sd, with the sample standard deviation (n - 1). All model arithmetic is in z units; outputs are converted back.
* A step size s (machine resolution) becomes s / (hi - lo) in scaled units. Allowed values are 0, s, 2s, ... up to the last multiple of s not above 1 in scaled units. A held setting (`--fix`) is pinned to its value.
* Goals. `minimize` scores the model mean. `maximize` scores the negated mean. `target=T` models the result itself and scores the distance |result - T|.
* Limits of the library: 1 to 32 settings, up to 300 measured trials and 300 planned rows, and 1 to 5 suggestions per call. Trial settings and results must be finite; settings must lie in 0..1. In the library's fixed array, NaN marks a free setting.

### 2.2 The model

Gaussian process regression with a zero mean on the standardised result and the Matern 5/2 covariance:

k(x, x') = sigma_f^2 (1 + sqrt(5) r + 5 r^2 / 3) exp(-sqrt(5) r),  r = sqrt( sum_k ((x_k - x'_k) / l_k)^2 )

with one length-scale l_k per setting, a signal variance sigma_f^2 and a noise variance sigma_n^2 added to the diagonal. Matern 5/2 is twice differentiable: smooth enough for physical processes, rougher than the Gaussian kernel, so it does not promise more smoothness than a plant has.

A length-scale is "how far you must move this knob (as a share of its range) before the result has largely forgotten where it started". Short means sensitive.

Predictions at x with K_y = K + sigma_n^2 I = L L^T and alpha = K_y^-1 z:

* mean = k(x)^T alpha
* latent variance = sigma_f^2 - |L^-1 k(x)|^2 (the uncertainty about the underlying response)
* measured-result variance = latent variance + sigma_n^2 (what one more trial would scatter by)

`ts_gp_predict` in `core/` computes mean and latent variance from the stored points, the parameters and L, with a caller-provided scratch array of n doubles.

### 2.3 Fitting the parameters

Parameters theta = (log l_k for each setting that varied, log sigma_f^2, log sigma_n^2).

* **Objective.** The log marginal likelihood, log p(z) = -z^T alpha / 2 - sum_i log L_ii - n log(2 pi) / 2, plus the log of weak log-normal priors, given as median and standard deviation of the natural log: length-scale 0.6 and 0.9, signal variance 0.8 and 1.2, noise variance 0.05 and 1.5. The priors stop 5 to 40 noisy trials from producing a spiky model with zero noise; they are broad enough that data with real structure overrules them.
* **Bounds.** Length-scale 0.05 to 10; signal variance 0.01 to 25; noise variance 1e-6 to 2 (the floor is 1e-6 of the variance of the standardised result). Bounds are enforced by clamping with a quadratic penalty outside the box.
* **Search.** Nelder-Mead (`plb::nelder_mead` from the shared plantbench headers) in log space, from 4 fixed starts (typical, smooth, rough, mostly noise) and, for tables up to 60 trials, 4 seeded random starts; then one polishing run from the best result. Up to 250 x (parameters) iterations each, tolerance 1e-7. All randomness comes from the seed (SplitMix64).
* **Factorisation.** Cholesky (`plb::cholesky_factor`), first without jitter, then with diagonal jitter of 1e-10, 1e-9, 1e-8, 1e-7 and 1e-6 times the mean absolute diagonal as needed (six attempts in all). The jitter used is reported relative to sigma_f^2. A start whose matrix cannot be factored scores 1e10 and is discarded. If every start fails the library returns `TS_ERR_FIT` and the tool says no model could be fitted.
* **Settings that never varied** among the trials cannot be learned. Their length-scale is held at 0.5, they are flagged "untested", and they get no importance. A setting that is free and untested keeps its uncertainty, so the search may try it; a setting pinned by `--fix` is simply held.
* **Flags.** A length-scale on its lower bound (0.05) means the response looks spiky in that setting; on its upper bound (10) means no visible effect. The first caps trust at "limited".
* **Importance.** (1 / l_k) divided by the sum over the settings that varied. It ranks sensitivity inside the range explored; with few trials it is a guide, not a measurement.

### 2.4 How good is the model (leave-one-out)

With P = K_y^-1, hiding trial i gives in closed form (Rasmussen and Williams 2006, section 5.4.2):

* predicted z_i = z_i - alpha_i / P_ii, variance 1 / P_ii (includes noise)
* standardised error e_i = alpha_i / sqrt(P_ii)

The parameters stay as fitted on all trials, so this is slightly optimistic; see 2.5. Reported: leave-one-out R^2 = 1 - sum(err^2) / sum(z^2) (1 is perfect, 0 is no better than predicting the average), RMSE in result units, the share of trials inside their own 90 % interval, and every trial's prediction and e_i for the scatter chart.

### 2.5 When is the model believed, and how are the intervals calibrated

Three tests, in this order:

1. **Enough different trials.** The number of distinct settings (repeats do not count) must reach 2 x (free settings) + 1. If not: mode `FEW_TRIALS`, exploration points, no predictions.
2. **Evidence for a relation.** The fitted model must beat "results are independent noise with one variance" by a log marginal likelihood gain of ln 20 (a Bayes factor of 20, "strong" evidence on the Kass and Raftery scale). Leave-one-out R^2 must be at least 0.05, and the signal must be at least 10 % of the total variance. Otherwise: mode `NO_SIGNAL`, exploration points, no predictions, no importance. The gain is a maximised likelihood, not an integrated one, so the threshold is a guard, not a p-value; measured behaviour is in section 4.
3. **Trust level.** `GOOD` needs R^2 at least 0.60, interval widening kappa at most 1.8, no length-scale at its lower bound, and a likelihood gain of 2 ln 20. Everything else that passed step 2 is `LIMITED`, and the report says so.

The 90 % interval is mean +/- 1.6449 x kappa x sd. The factor kappa is at least 1 and is the product of two parts: the root mean square of the leave-one-out standardised errors (never below 1, capped at 4: a model that is wrong about its own held-out trials widens its claims, but one that is lucky never narrows them), and a small-sample factor equal to the upper 5 % point of Student's t with n - (varied settings) - 2 degrees of freedom (at least 3) divided by 1.6449, because the parameters were estimated from the same few trials (Cornish-Fisher series, Abramowitz and Stegun 26.7.5). Intervals for suggestions describe a single measured result (they include sigma_n^2); the curve bands in the report use the latent variance.

### 2.6 Choosing the next setting

**Exploration points (the two non-model modes).** 2000 seeded quasi-random points (Halton sequence with a seeded Cranley-Patterson shift) inside the middle 80 % of each range (so the first trials do not push every knob to its limit at once), snapped to the step grid. The point farthest (Euclidean, scaled units) from every trial, planned row and earlier choice is taken; repeat for several points. With nothing to measure against, the point closest to the middle of the ranges. A small all-stepped grid (at most 6000 points) is enumerated completely instead.

**Expected improvement (model mode).** For minimisation, with best = the smallest posterior mean over the tried points (a smoothed best, so a lucky measurement does not set the bar), and a prediction Normal(m, s^2) with s the latent standard deviation:

EI = (best - m) Phi(u) + s phi(u), u = (best - m) / s

For maximisation the sign is flipped. For `target=T` the loss is |y - T| and best_loss the smallest |mean - T| over tried points; with a = T - best_loss, b = T + best_loss, the exact expectation E[(best_loss - |Y - T|)+] is

(m - a)(Phi(zT) - Phi(za)) + s (phi(za) - phi(zT)) + (b - m)(Phi(zb) - Phi(zT)) - s (phi(zT) - phi(zb)),  z. = (. - m) / s

(`ts_ei_minimise`, `ts_ei_target`, checked against numerical integration in the tests.)

**Maximising it over mixed settings.** If all free settings are stepped and the grid has at most 6000 points, every grid point is scored. Otherwise candidates are 3200 seeded Halton points over the free settings plus 800 Gaussian perturbations (spread 0.03, 0.08, 0.15) around the five best tried points, all snapped to the grid and with held settings pinned. The 10 candidates with the highest EI are refined by pattern search: each free setting moves up or down, continuous ones by a step that halves from 0.1 to 0.001, stepped ones by whole grid steps; a move is kept only if EI rises and the point stays admissible. Pattern search stops after at most 600 evaluations. The best refined point wins. If the best EI is below 1e-9 of the result's standard deviation (nothing is expected to improve), the point with the largest uncertainty is chosen instead and marked as such.

**Keeping suggestions apart.** A point is admissible when its Euclidean distance (scaled units, all settings) to every trial, planned row and earlier suggestion is at least 0.02 x sqrt(free settings): in practice, 2 % of the range per setting. This guarantees a suggestion is never equal to a trial and never a near-copy.

**Several suggestions: constant liar** (Ginsbourger, Le Riche and Carraro 2010). After each choice the point, and every planned row from the start, is added to the model as if it had been measured at the current best predicted value, with the fitted parameters held, so the next search sees reduced uncertainty there and looks elsewhere. The predictions reported for each suggestion come from the model without these pretended values.

### 2.7 Defaults at a glance

| Item | Value |
|---|---|
| Kernel | Matern 5/2, one length-scale per setting |
| Length-scale, signal variance, noise variance bounds | 0.05 to 10, 0.01 to 25, 1e-6 to 2 |
| Optimiser starts | 4 fixed + 4 seeded random (tables up to 60 trials), one polish |
| Model needs | 2 x free settings + 1 distinct trials; evidence gain ln 20 |
| Exploration candidates | 2000, middle 80 % of each range |
| EI candidates | Full stepped grid up to 6000 points; otherwise 3200 quasi-random + 800 local, 10 refined |
| Minimum distance between points | 0.02 x sqrt(free settings) in scaled units |
| Interval | 90 %, widened by kappa |
| Seed | given by the caller; same input, same seed, same output |

### 2.8 Limits

* **Small tables.** Between 5 and 40 trials the parameters are themselves uncertain. The priors, bounds, the evidence test and the widening factor reduce the risk; they do not remove it.
* **One result.** Several quality figures must be combined into one number first.
* **Noise.** Constant noise is assumed. If scatter grows with the result (typical for scrap rate), the intervals are too wide at low scrap and too narrow at high scrap. Outliers (a day with a bad batch of resin) pull the fit; remove a trial you know to be faulty.
* **Smooth response.** Cliffs, discrete modes and drifts over time are not modelled. A process that drifts makes later rows disagree with earlier ones; the leave-one-out figures then get worse and the tool says so.
* **Far from the data.** The model slides back to the average away from the trials, and the interval widens. An extrapolated optimum at the edge of the range is a place to try carefully, not a result.
* **Settings are independent knobs.** Constraints such as "pressure times time must stay below a limit" are not known to the tool. Use `--fix` and `--range` to keep it inside the allowed region.
* **Size.** 300 trials maximum; the cost grows with the cube of the trial count.

---

## Part 3. Checked against known answers

`tests/kernel_test.cpp` runs under AddressSanitizer and UndefinedBehaviorSanitizer (`ci/sanitize.sh`). The synthetic plant has four settings, a known optimum of 3.0 % scrap, and measurement noise of 0.3. The figures below come from that run; they describe the synthetic plant only.

* Known answers: kernel values, normal distribution, expected improvement (also against numerical integration), predictor against a direct matrix computation.
* One run of 14 trials plus 15 suggestion rounds finishes with a trial 3.9 % above the optimum's result; random search with the same trial budget ends 62 % above.
* Over 20 seeds, the median gap is 0.15 for trialscout and 1.21 for random search, and trialscout is better in 20 of 20.
* Maximising and aiming at a target value show the same advantage over random search.
* 20 tables of pure noise, 30 trials each: all 20 get "no relation" and exploration points.* The 90 % intervals cover 88 % of new measurements with 14 trials and 90 % with 30 trials.
* Suggestions stay inside the ranges, on the step grid, away from every trial, planned row and each other. Same input and seed give identical bytes.

## References

* C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine Learning*, MIT Press, 2006 (Matern kernel, marginal likelihood, leave-one-out).
* D. R. Jones, M. Schonlau and W. J. Welch, "Efficient Global Optimization of Expensive Black-Box Functions", *Journal of Global Optimization* 13, 1998 (expected improvement).
* V. Picheny, T. Wagner and D. Ginsbourger, "A benchmark of kriging-based infill criteria for noisy optimization", *Structural and Multidisciplinary Optimization* 48, 2013 (improvement over the best posterior mean under noise).
* D. Ginsbourger, R. Le Riche and L. Carraro, "Kriging is well-suited to parallelize optimization", in *Computational Intelligence in Expensive Optimization Problems*, Springer, 2010 (constant liar).
* B. Shahriari, K. Swersky, Z. Wang, R. P. Adams and N. de Freitas, "Taking the Human Out of the Loop: A Review of Bayesian Optimization", *Proceedings of the IEEE* 104(1), 2016.
* J. A. Nelder and R. Mead, "A simplex method for function minimization", *The Computer Journal* 7(4), 1965.
* R. E. Kass and A. E. Raftery, "Bayes factors", *Journal of the American Statistical Association* 90(430), 1995.
* J. H. Halton, "On the efficiency of certain quasi-random sequences of points in evaluating multi-dimensional integrals", *Numerische Mathematik* 2, 1960.
* R. Cranley and T. N. L. Patterson, "Randomization of number theoretic methods for multiple integration", *SIAM Journal on Numerical Analysis* 13(6), 1976.
* G. L. Steele Jr., D. Lea and C. H. Flood, "Fast splittable pseudorandom number generators", *OOPSLA* 2014 (SplitMix64).
* M. Abramowitz and I. A. Stegun, *Handbook of Mathematical Functions*, 1964, formula 26.7.5 (Student's t approximation).
