//! The demo plant behind `trialscout demo`, and the tests that check the tool
//! finds its planted answer.
//!
//! The plant is made up. Its scrap (the share of plastic parts thrown away)
//! depends on four settings and has one best setting, which is known here
//! because the plant was built that way. The demo table holds 14 trials with
//! noisy measurements, so a reader can watch the tool work on data whose
//! answer is known. The file is the same on every run: every random number
//! comes from a fixed seed.

use std::f64::consts::TAU;
use std::fs;
use std::path::{Path, PathBuf};

use crate::analysis::Goal;
use crate::analyze::Options;

/// One trial: the settings in the order of `KNOBS`, and the measured scrap
/// percent when there is one. A planned trial has no result yet.
pub type Row = (Vec<f64>, Option<f64>);

/// Name of the file `trialscout demo` writes.
const DEMO_FILE: &str = "trialscout-demo.csv";
/// Seed of the analysis run by `trialscout demo`. Chosen with `scan_demo_seeds`.
pub const DEMO_SEED: u64 = 1;
/// Seed of the 14 demo trials.
const DATA_SEED: u64 = 2026;
const TRIAL_COUNT: usize = 14;
/// Standard deviation of the measurement noise, in scrap percent.
const NOISE_SD: f64 = 0.3;
const RESULT_NAME: &str = "Scrap (%)";

/// The best setting of the plant in the order of `KNOBS`: 247 C, 440 bar,
/// 22 s and 80 mm/s.
pub const OPTIMUM_VALUES: [f64; 4] = [247.0, 440.0, 22.0, 80.0];
/// The scrap percent at the best setting, without noise.
pub const OPTIMUM_SCRAP: f64 = 3.0;

/// One setting of the plant: its name, the range the machine allows and the
/// smallest step it accepts.
struct Knob {
    name: &'static str,
    lo: f64,
    hi: f64,
    step: f64,
}

const KNOBS: [Knob; 4] = [
    Knob {
        name: "Melt temperature (C)",
        lo: 210.0,
        hi: 270.0,
        step: 1.0,
    },
    Knob {
        name: "Holding pressure (bar)",
        lo: 300.0,
        hi: 700.0,
        step: 5.0,
    },
    Knob {
        name: "Cooling time (s)",
        lo: 8.0,
        hi: 28.0,
        step: 0.5,
    },
    Knob {
        name: "Injection speed (mm/s)",
        lo: 40.0,
        hi: 120.0,
        step: 1.0,
    },
];

impl Knob {
    /// Where `value` sits in the range: 0 at the low end, 1 at the high end.
    fn scale(&self, value: f64) -> f64 {
        (value - self.lo) / (self.hi - self.lo)
    }

    /// A point on this knob's grid, picked from a uniform number `u` in [0, 1).
    fn snap(&self, u: f64) -> f64 {
        let last = ((self.hi - self.lo) / self.step).round();
        let index = (u * (last + 1.0)).floor().min(last);
        self.lo + index * self.step
    }
}

/// The scrap percent of the plant at `values` (in the order of `KNOBS`),
/// without noise. It rises away from the best setting, and temperature and
/// pressure act together.
pub fn scrap_true(values: &[f64]) -> f64 {
    let offsets: Vec<f64> = KNOBS
        .iter()
        .zip(OPTIMUM_VALUES.iter())
        .zip(values.iter())
        .map(|((knob, best), value)| knob.scale(*value) - knob.scale(*best))
        .collect();
    match offsets.as_slice() {
        &[a, b, c, d] => {
            OPTIMUM_SCRAP
                + 25.0 * (1.2 * a * a + 0.9 * b * b + 0.5 * c * c + 0.3 * d * d + 0.8 * a * b)
        }
        _ => f64::NAN,
    }
}

/// SplitMix64 uniform numbers with Box-Muller normal deviates. It is small and
/// seeded, so every run draws the same numbers.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number in [0, 1).
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / 9_007_199_254_740_992.0
    }

    /// A number from the standard normal distribution.
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(f64::MIN_POSITIVE);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

/// Settings picked at random on each knob's grid.
fn random_point(rng: &mut Rng) -> Vec<f64> {
    KNOBS.iter().map(|knob| knob.snap(rng.uniform())).collect()
}

fn round2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

/// A measured scrap percent: the true value plus noise, rounded to two
/// decimals as the table stores it.
fn measure(values: &[f64], rng: &mut Rng) -> f64 {
    round2(scrap_true(values) + NOISE_SD * rng.normal())
}

/// The 14 demo trials, measured.
fn demo_rows() -> Vec<Row> {
    let mut rng = Rng::new(DATA_SEED);
    (0..TRIAL_COUNT)
        .map(|_| {
            let values = random_point(&mut rng);
            let measured = measure(&values, &mut rng);
            (values, Some(measured))
        })
        .collect()
}

/// The table as CSV text: a header line, then one line per trial. A planned
/// trial has an empty result cell.
pub fn csv_text(rows: &[Row]) -> String {
    let mut header: Vec<&str> = KNOBS.iter().map(|knob| knob.name).collect();
    header.push(RESULT_NAME);
    let mut lines = vec![header.join(",")];
    for (values, result) in rows {
        let mut cells: Vec<String> = values.iter().map(f64::to_string).collect();
        cells.push(match result {
            Some(measured) => format!("{measured:.2}"),
            None => String::new(),
        });
        lines.push(cells.join(","));
    }
    let mut text = lines.join("\n");
    text.push('\n');
    text
}

/// Writes the demo table into `dir` as `trialscout-demo.csv`, replacing any
/// earlier copy, and returns its path.
pub fn write_demo(dir: &Path) -> Result<PathBuf, String> {
    let path = dir.join(DEMO_FILE);
    fs::write(&path, csv_text(&demo_rows()))
        .map_err(|error| format!("could not write {}: {error}", path.display()))?;
    Ok(path)
}

/// The settings `trialscout demo` analyses with: the plant's ranges and
/// steps, the scrap result, and the goal of the smallest scrap.
pub fn demo_options() -> Options {
    Options {
        result: Some(RESULT_NAME.to_string()),
        goal: Goal::Minimise,
        ranges: KNOBS
            .iter()
            .map(|knob| (knob.name.to_string(), knob.lo, knob.hi))
            .collect(),
        steps: KNOBS
            .iter()
            .map(|knob| (knob.name.to_string(), knob.step))
            .collect(),
        fixes: Vec::new(),
        suggest: 1,
        seed: DEMO_SEED,
        synthetic: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{Analysis, Answer};
    use crate::analyze::{analyse, AnalyseError};

    /// A temporary table file, removed when the test ends, also after a
    /// failed assertion.
    struct TempCsv(PathBuf);

    impl TempCsv {
        fn new(name: &str) -> Self {
            let file = format!("trialscout-test-{name}-{}.csv", std::process::id());
            Self(std::env::temp_dir().join(file))
        }

        fn write(&self, rows: &[Row]) {
            fs::write(&self.0, csv_text(rows)).expect("the test table can be written");
        }

        fn analyse_rows(&self, rows: &[Row], opts: &Options) -> Analysis {
            self.write(rows);
            analyse(&self.0, opts).expect("the test table must analyse")
        }
    }

    impl Drop for TempCsv {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn same_point(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9)
    }

    /// The true scrap of the row with the lowest measured result; the first
    /// row wins a tie.
    fn best_true_scrap(rows: &[Row]) -> f64 {
        let mut best: Option<(f64, &Vec<f64>)> = None;
        for (values, result) in rows {
            let Some(measured) = *result else { continue };
            let better = match best {
                None => true,
                Some((lowest, _)) => measured < lowest,
            };
            if better {
                best = Some((measured, values));
            }
        }
        best.map_or(f64::NAN, |(_, values)| scrap_true(values))
    }

    /// Suggest-and-measure rounds on the plant, starting from the demo trials.
    fn model_loop(seed: u64, rounds: usize, file: &TempCsv) -> f64 {
        let opts = Options {
            seed,
            ..demo_options()
        };
        let mut rng = Rng::new(seed);
        let mut rows = demo_rows();
        for _ in 0..rounds {
            let analysis = file.analyse_rows(&rows, &opts);
            let next = analysis
                .suggestions
                .first()
                .expect("one suggestion")
                .values
                .clone();
            let measured = measure(&next, &mut rng);
            rows.push((next, Some(measured)));
        }
        best_true_scrap(&rows)
    }

    /// The same number of random measurements, from the same demo trials.
    fn random_loop(seed: u64, rounds: usize) -> f64 {
        let mut rng = Rng::new(seed);
        let mut rows = demo_rows();
        for _ in 0..rounds {
            let values = random_point(&mut rng);
            let measured = measure(&values, &mut rng);
            rows.push((values, Some(measured)));
        }
        best_true_scrap(&rows)
    }

    fn median(mut values: Vec<f64>) -> f64 {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    }

    #[test]
    fn fifteen_rounds_reach_the_planted_optimum() {
        let file = TempCsv::new("loop-a");
        let found = model_loop(DEMO_SEED, 15, &file);
        assert!(
            (found - OPTIMUM_SCRAP).abs() <= 0.1 * OPTIMUM_SCRAP,
            "true scrap {found:.3} is more than 10 % away from {OPTIMUM_SCRAP}"
        );
    }

    #[test]
    fn model_beats_random_search_over_five_seeds() {
        let mut model = Vec::new();
        let mut random = Vec::new();
        for seed in 1..=5 {
            let file = TempCsv::new(&format!("loop-b-{seed}"));
            model.push(model_loop(seed, 15, &file));
            random.push(random_loop(seed, 15));
        }
        let (model, random) = (median(model), median(random));
        assert!(
            model < random,
            "model median {model:.3} is not below random search median {random:.3}"
        );
    }

    #[test]
    fn suggestions_lie_in_range_on_the_grid_and_are_new() {
        let file = TempCsv::new("grid");
        let opts = Options {
            suggest: 3,
            ..demo_options()
        };
        let analysis = file.analyse_rows(&demo_rows(), &opts);
        assert_eq!(analysis.suggestions.len(), 3);
        for suggestion in &analysis.suggestions {
            for (knob, &value) in KNOBS.iter().zip(&suggestion.values) {
                assert!(
                    value >= knob.lo && value <= knob.hi,
                    "{} = {value} is outside its range",
                    knob.name
                );
                let steps = (value - knob.lo) / knob.step;
                assert!(
                    (steps - steps.round()).abs() < 1e-9,
                    "{} = {value} is off the step grid",
                    knob.name
                );
            }
            for trial in &analysis.trials {
                assert!(
                    !same_point(&suggestion.values, &trial.values),
                    "a suggestion repeats trial {}",
                    trial.number
                );
            }
        }
    }

    #[test]
    fn five_trials_ask_for_exploration_first() {
        let file = TempCsv::new("explore");
        let rows: Vec<Row> = demo_rows().into_iter().take(5).collect();
        let analysis = file.analyse_rows(&rows, &demo_options());
        assert_eq!(analysis.answer, Answer::ExploreFirst);
        assert!(
            analysis.verdict.starts_with("Explore first"),
            "{}",
            analysis.verdict
        );
    }

    #[test]
    fn constant_results_say_nothing_can_be_learned() {
        let file = TempCsv::new("constant");
        let rows: Vec<Row> = demo_rows()
            .into_iter()
            .map(|(values, _)| (values, Some(3.0)))
            .collect();
        file.write(&rows);
        match analyse(&file.0, &demo_options()) {
            Err(AnalyseError::NoAnswer(text)) => {
                assert!(text.contains("nothing can be learned"), "{text}");
            }
            _ => panic!("constant results must give NoAnswer"),
        }
    }

    #[test]
    fn leave_one_out_figures_are_finite() {
        let file = TempCsv::new("loo");
        let analysis = file.analyse_rows(&demo_rows(), &demo_options());
        assert!(
            !analysis.loo.is_empty(),
            "the 14 demo trials should give leave-one-out figures"
        );
        for point in &analysis.loo {
            let figures = [point.measured, point.predicted, point.sd, point.z];
            assert!(figures.iter().all(|f| f.is_finite()), "{point:?}");
        }
    }

    #[test]
    fn planned_rows_are_never_suggested() {
        let file = TempCsv::new("planned");
        let mut rows = demo_rows();
        rows.push((OPTIMUM_VALUES.to_vec(), None));
        let opts = Options {
            suggest: 5,
            ..demo_options()
        };
        let analysis = file.analyse_rows(&rows, &opts);
        assert_eq!(analysis.n_planned, 1);
        for suggestion in &analysis.suggestions {
            assert!(
                !same_point(&suggestion.values, &OPTIMUM_VALUES),
                "a planned row was suggested again"
            );
        }
    }

    #[test]
    fn fixed_setting_appears_in_every_suggestion() {
        let file = TempCsv::new("fixed");
        let opts = Options {
            fixes: vec![("Injection speed (mm/s)".to_string(), 80.0)],
            suggest: 3,
            ..demo_options()
        };
        let analysis = file.analyse_rows(&demo_rows(), &opts);
        assert!(!analysis.suggestions.is_empty());
        for suggestion in &analysis.suggestions {
            assert!((suggestion.values[3] - 80.0).abs() < 1e-9);
        }
    }

    #[test]
    fn demo_table_has_the_planted_columns_and_fourteen_trials() {
        let text = csv_text(&demo_rows());
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), TRIAL_COUNT + 1);
        assert_eq!(lines[0].split(',').count(), KNOBS.len() + 1);
        assert!(lines[0].ends_with(",Scrap (%)"), "{}", lines[0]);
    }

    /// Prints which analysis seeds give a suggestion on the demo table, to
    /// choose `DEMO_SEED`. Run with `cargo test scan_demo_seeds -- --ignored --nocapture`.
    #[test]
    #[ignore = "scan for DEMO_SEED; run with --ignored --nocapture"]
    fn scan_demo_seeds() {
        let file = TempCsv::new("scan");
        file.write(&demo_rows());
        for seed in 1..=40 {
            let opts = Options {
                seed,
                ..demo_options()
            };
            let outcome = match analyse(&file.0, &opts) {
                Ok(analysis) => format!("{:?} trust {:?}", analysis.answer, analysis.trust),
                Err(error) => error.to_string(),
            };
            println!("seed {seed:>2}: {outcome}");
        }
    }
}
