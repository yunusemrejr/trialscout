//! Integration tests for the `trialscout` binary. Each test works in its own folder under the
//! system temp folder, builds its small tables in code with a seeded generator, and removes
//! the folder when it ends. Every run is checked for panics.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const SETTINGS: [&str; 4] = [
    "Melt temperature (C)",
    "Holding pressure (bar)",
    "Cooling time (s)",
    "Injection speed (mm/s)",
];
const RESULT: &str = "Scrap (%)";
/// Ranges, steps and planted optimum of the demo plant.
const LO: [f64; 4] = [210.0, 300.0, 8.0, 40.0];
const HI: [f64; 4] = [270.0, 700.0, 28.0, 120.0];
const STEP: [f64; 4] = [1.0, 5.0, 0.5, 1.0];
const OPTIMUM: [f64; 4] = [247.0, 440.0, 22.0, 80.0];

/// The planted scrap rate: lowest at the optimum, with a melt and pressure interaction.
fn scrap_true(v: &[f64; 4]) -> f64 {
    let x = |i: usize| (v[i] - OPTIMUM[i]) / (HI[i] - LO[i]);
    let (a, b, c, e) = (x(0), x(1), x(2), x(3));
    3.0 + 25.0 * (1.2 * a * a + 0.9 * b * b + 0.5 * c * c + 0.3 * e * e + 0.8 * a * b)
}

/// Small seeded generator (SplitMix64), so every fixture is the same on every run.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform whole number in 0..n.
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }

    /// Standard normal value by the Box-Muller transform.
    fn normal(&mut self) -> f64 {
        let u1 = self.unit().max(f64::MIN_POSITIVE);
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn header() -> String {
    format!("{},{}", SETTINGS.join(","), RESULT)
}

/// A table of `rows` measured trials, spread over the ranges, snapped to the steps, with the
/// planted result plus seeded noise of 0.3.
fn table(seed: u64, rows: usize) -> String {
    let mut rng = Rng(seed);
    let mut text = format!("{}\n", header());
    for _ in 0..rows {
        let mut v = [0.0; 4];
        for (i, x) in v.iter_mut().enumerate() {
            let grid_points = ((HI[i] - LO[i]) / STEP[i]).round() as u64 + 1;
            *x = LO[i] + rng.below(grid_points) as f64 * STEP[i];
        }
        let result = scrap_true(&v) + 0.3 * rng.normal();
        text.push_str(&format!(
            "{},{},{},{},{:.2}\n",
            v[0], v[1], v[2], v[3], result
        ));
    }
    text
}

/// Ten trials with the same result in every row.
fn constant_table() -> String {
    let mut text = format!("{}\n", header());
    for i in 0..10 {
        text.push_str(&format!("{},{},{},{},3.00\n", 210 + i, 300, 8, 40));
    }
    text
}

/// Pseudo-random bytes, not text.
fn noise(len: usize) -> Vec<u8> {
    let mut rng = Rng(7);
    (0..len).map(|_| rng.next_u64() as u8).collect()
}

/// A test folder under the system temp folder, removed when the test ends.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let folder = format!("trialscout-cli-{}-{name}", std::process::id());
        let dir = std::env::temp_dir().join(folder);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test folder");
        Scratch(dir)
    }

    fn write(&self, name: &str, bytes: impl AsRef<[u8]>) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, bytes).expect("write test file");
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn path_str(path: &Path) -> &str {
    path.to_str().expect("test paths are UTF-8")
}

/// Runs the binary in `cwd` with `--no-open` added. No run may panic or be killed.
fn run(cwd: &Path, args: &[&str]) -> Output {
    let out = Command::new(env!("CARGO_BIN_EXE_trialscout"))
        .current_dir(cwd)
        .args(args)
        .arg("--no-open")
        .output()
        .expect("start trialscout");
    let err = stderr(&out);
    assert!(!err.contains("panicked"), "{args:?} panicked: {err}");
    assert!(
        out.status.code().is_some(),
        "{args:?} was killed by a signal: {err}"
    );
    out
}

fn stdout(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Checks the exit code. Every failure must also say why on stderr.
fn assert_exit(out: &Output, code: i32) {
    assert_eq!(out.status.code(), Some(code), "stderr: {}", stderr(out));
    if code != 0 {
        assert!(
            !stderr(out).trim().is_empty(),
            "exit {code} without a message"
        );
    }
}

/// Parses stdout, which must be JSON and nothing else.
fn json(out: &Output) -> Value {
    assert_exit(out, 0);
    serde_json::from_slice(&out.stdout).expect("stdout must be JSON and nothing else")
}

fn setting_index(v: &Value, name: &str) -> usize {
    v["settings"]
        .as_array()
        .expect("settings list")
        .iter()
        .position(|s| s["name"].as_str() == Some(name))
        .expect("setting listed in the JSON")
}

fn suggestions(v: &Value) -> &Vec<Value> {
    let list = v["suggestions"].as_array().expect("suggestions list");
    assert!(!list.is_empty(), "no suggestion in {v}");
    list
}

fn finite(v: &Value) -> bool {
    v.as_f64().is_some_and(f64::is_finite)
}

fn find_suffix(dir: &Path, suffix: &str) -> Option<PathBuf> {
    fs::read_dir(dir)
        .expect("read test folder")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(suffix))
        })
}

/// Runs `demo` in a fresh folder and returns the folder with the demo file.
fn demo(name: &str) -> (Scratch, PathBuf) {
    let dir = Scratch::new(name);
    assert_exit(&run(&dir.0, &["demo"]), 0);
    let file = dir.0.join("trialscout-demo.csv");
    assert!(file.is_file(), "demo wrote no trialscout-demo.csv");
    (dir, file)
}

fn assert_on_grid(value: Option<f64>, lo: f64, hi: f64, step: f64) {
    let v = value.expect("numeric suggestion value");
    assert!((lo..=hi).contains(&v), "{v} is outside {lo} to {hi}");
    let k = (v - lo) / step;
    assert!(
        (k - k.round()).abs() < 1e-9,
        "{v} is off the grid {lo} + k * {step}"
    );
}

#[test]
fn demo_writes_its_files_and_gives_an_answer() {
    let dir = Scratch::new("demo");
    let out = run(&dir.0, &["demo"]);
    assert_exit(&out, 0);
    assert!(dir.0.join("trialscout-demo.csv").is_file());
    assert!(
        find_suffix(&dir.0, ".trialscout.html").is_some(),
        "no HTML report written"
    );
    assert!(
        stdout(&out).contains("Try these settings next"),
        "stdout: {}",
        stdout(&out)
    );
}

#[test]
fn json_for_the_demo_is_only_json_with_one_suggestion() {
    let (dir, file) = demo("json");
    let v = json(&run(&dir.0, &[path_str(&file), "--json"]));
    assert_eq!(v["answer"].as_str(), Some("try_settings"));
    assert_eq!(suggestions(&v).len(), 1);
    let loo = v["loo"].as_array().expect("loo list");
    assert!(!loo.is_empty(), "no leave-one-out points");
    for point in loo {
        for key in ["measured", "predicted", "sd", "z"] {
            assert!(
                finite(&point[key]),
                "loo {key} is not a finite number: {point}"
            );
        }
    }
}

#[test]
fn same_input_gives_byte_identical_json() {
    let (dir, file) = demo("determinism");
    let first = run(&dir.0, &[path_str(&file), "--json"]);
    let second = run(&dir.0, &[path_str(&file), "--json"]);
    assert_exit(&first, 0);
    assert_eq!(first.stdout, second.stdout);
}

#[test]
fn empty_file_is_a_usage_error() {
    let dir = Scratch::new("empty");
    let file = dir.write("empty.csv", "");
    assert_exit(&run(&dir.0, &[path_str(&file)]), 2);
}

#[test]
fn header_only_is_a_usage_error() {
    let dir = Scratch::new("header-only");
    let file = dir.write("header.csv", format!("{}\n", header()));
    let out = run(&dir.0, &[path_str(&file)]);
    assert_exit(&out, 2);
    assert!(stderr(&out).contains(
        "the file has a header but no trials: add at least one row, or see `trialscout demo`"
    ));
}

#[test]
fn single_column_file_is_a_usage_error() {
    let dir = Scratch::new("one-column");
    let file = dir.write("one.csv", format!("{RESULT}\n1.2\n2.3\n3.4\n"));
    assert_exit(&run(&dir.0, &[path_str(&file)]), 2);
}

#[test]
fn unknown_result_column_lists_the_columns_found() {
    let (dir, file) = demo("no-column");
    let out = run(&dir.0, &[path_str(&file), "--result", "NoSuchColumn"]);
    assert_exit(&out, 2);
    let err = stderr(&out);
    assert!(
        err.contains(RESULT) && err.contains(SETTINGS[0]),
        "stderr: {err}"
    );
}

#[test]
fn binary_file_is_a_usage_error() {
    let dir = Scratch::new("binary");
    let file = dir.write("noise.csv", noise(4096));
    assert_exit(&run(&dir.0, &[path_str(&file)]), 2);
}

#[test]
fn non_utf8_text_gives_a_clean_answer_or_a_message() {
    let dir = Scratch::new("latin1");
    // An extra text column holding "Ozdemir" with a Latin-1 O-umlaut (byte 0xD6).
    let mut bytes = Vec::new();
    for (n, line) in table(11, 12).lines().enumerate() {
        let prefix: &[u8] = if n == 0 { b"Operator," } else { b"\xD6zdemir," };
        bytes.extend_from_slice(prefix);
        bytes.extend_from_slice(line.as_bytes());
        bytes.push(b'\n');
    }
    let file = dir.write("latin1.csv", bytes);
    let out = run(&dir.0, &[path_str(&file)]);
    match out.status.code() {
        Some(0) => assert!(!stdout(&out).trim().is_empty(), "exit 0 with no answer"),
        Some(2) => assert!(!stderr(&out).trim().is_empty(), "exit 2 without a message"),
        other => panic!("unexpected exit {other:?}: {}", stderr(&out)),
    }
}

#[test]
fn one_trial_is_explore_first() {
    let dir = Scratch::new("one-row");
    let file = dir.write("one.csv", format!("{}\n247,440,22,80,3.10\n", header()));
    let out = run(&dir.0, &[path_str(&file)]);
    assert_exit(&out, 2);
    assert!(stderr(&out).contains("every setting has the same value in all trials"));
    assert!(stderr(&out).contains("--range NAME=lo:hi"));
    let out = run(
        &dir.0,
        &[path_str(&file), "--range", "Melt temperature (C)=210:270"],
    );
    assert_exit(&out, 0);
    assert!(
        stdout(&out).contains("Explore first"),
        "stdout: {}",
        stdout(&out)
    );
}

#[test]
fn constant_result_says_nothing_can_be_learned() {
    let dir = Scratch::new("constant");
    let file = dir.write("constant.csv", constant_table());
    let out = run(&dir.0, &[path_str(&file)]);
    assert_exit(&out, 1);
    assert!(
        stderr(&out).contains("nothing can be learned"),
        "stderr: {}",
        stderr(&out)
    );
}

#[test]
fn bad_goal_is_a_usage_error() {
    let (dir, file) = demo("bad-goal");
    assert_exit(&run(&dir.0, &[path_str(&file), "--goal", "sideways"]), 2);
}

#[test]
fn suggest_nine_is_a_usage_error() {
    let (dir, file) = demo("suggest-nine");
    assert_exit(&run(&dir.0, &[path_str(&file), "--suggest", "9"]), 2);
}

#[test]
fn missing_file_is_a_usage_error() {
    let dir = Scratch::new("missing");
    assert_exit(&run(&dir.0, &["no-such-file.csv"]), 2);
}

#[test]
fn more_than_300_trials_is_refused_with_the_limit() {
    let dir = Scratch::new("too-many");
    let file = dir.write("big.csv", table(5, 5000));
    let out = run(&dir.0, &[path_str(&file)]);
    assert_exit(&out, 2);
    assert!(stderr(&out).contains("300"), "stderr: {}", stderr(&out));
}

#[test]
fn five_trials_are_explore_first_with_no_prediction() {
    let (dir, file) = demo("five");
    let text = fs::read_to_string(&file).expect("read demo file");
    let head: String = text.lines().take(6).map(|l| format!("{l}\n")).collect();
    let five = dir.write("five.csv", head);
    let plain = run(&dir.0, &[path_str(&five)]);
    assert_exit(&plain, 0);
    assert!(
        stdout(&plain)
            .lines()
            .any(|l| l.trim_start().starts_with("Explore first")),
        "stdout: {}",
        stdout(&plain)
    );
    let v = json(&run(&dir.0, &[path_str(&five), "--json"]));
    assert_eq!(v["answer"].as_str(), Some("explore_first"));
    for s in suggestions(&v) {
        for key in ["predicted", "low", "high", "expected_improvement"] {
            assert!(s[key].is_null(), "{key} should be null: {s}");
        }
    }
}

#[test]
fn planned_row_is_never_suggested() {
    let dir = Scratch::new("planned");
    let mut text = table(21, 20);
    // A planned row at the planted optimum, with an empty result cell.
    text.push_str("247,440,22,80,\n");
    let file = dir.write("planned.csv", text);
    let v = json(&run(&dir.0, &[path_str(&file), "--json"]));
    assert_eq!(v["n_planned"].as_u64(), Some(1));
    assert_eq!(v["n_measured"].as_u64(), Some(20));
    for s in suggestions(&v) {
        let values: Vec<f64> = s["values"]
            .as_array()
            .expect("suggestion values")
            .iter()
            .filter_map(Value::as_f64)
            .collect();
        assert_eq!(values.len(), 4, "{s}");
        assert_ne!(values, OPTIMUM.to_vec(), "the planned row was suggested");
    }
}

#[test]
fn append_adds_only_the_suggested_rows_after_the_old_bytes() {
    let dir = Scratch::new("append");
    let file = dir.write("trials.csv", format!("\u{feff}{}", table(31, 20)));
    let before = fs::read(&file).expect("read input");
    assert_exit(&run(&dir.0, &[path_str(&file), "--append"]), 0);
    let after = fs::read(&file).expect("read input");
    assert!(after.starts_with(&before), "existing bytes were changed");
    let added = String::from_utf8(after[before.len()..].to_vec()).expect("added rows are UTF-8");

    let csv_path =
        find_suffix(&dir.0, "trialscout-next.csv").expect("suggestions CSV next to the report");
    let csv = fs::read_to_string(&csv_path).expect("read suggestions CSV");
    assert!(csv.starts_with('\u{feff}'));
    assert_eq!(
        csv.trim_start_matches('\u{feff}').lines().next(),
        Some(header().as_str())
    );
    let rows: Vec<&str> = csv.lines().skip(1).collect();
    assert!(!rows.is_empty(), "no suggestion rows");
    assert_eq!(added.lines().collect::<Vec<_>>(), rows);
    for row in rows {
        let cells: Vec<&str> = row.split(',').collect();
        assert_eq!(cells.len(), 5, "column count: {row}");
        assert!(
            cells[..4].iter().all(|c| !c.is_empty()),
            "setting cell empty: {row}"
        );
        assert_eq!(cells[4], "", "result cell must be empty: {row}");
    }
}

#[test]
fn out_moves_the_report_and_the_suggestions_csv() {
    let dir = Scratch::new("out");
    let file = dir.write("trials.csv", table(41, 20));
    let out_dir = dir.0.join("reports");
    fs::create_dir_all(&out_dir).expect("create report folder");
    let report = out_dir.join("custom.html");
    assert_exit(
        &run(&dir.0, &[path_str(&file), "--out", path_str(&report)]),
        0,
    );
    assert!(report.is_file(), "--out report missing");
    assert!(
        find_suffix(&out_dir, "trialscout-next.csv").is_some(),
        "suggestions CSV is not next to the report"
    );
    assert!(
        !dir.0.join("trials.trialscout.html").exists(),
        "default report still written"
    );
    assert!(
        find_suffix(&dir.0, "trialscout-next.csv").is_none(),
        "CSV written beside the input"
    );
}

#[test]
fn version_names_the_version_and_the_authors() {
    let out = Command::new(env!("CARGO_BIN_EXE_trialscout"))
        .arg("--version")
        .output()
        .expect("start trialscout");
    assert_exit(&out, 0);
    let text = stdout(&out);
    assert!(text.contains(env!("CARGO_PKG_VERSION")), "stdout: {text}");
    assert!(
        text.contains("Yunus Emre Vurgun & Fable 5.2"),
        "stdout: {text}"
    );
}

#[test]
fn fixed_setting_keeps_its_value_in_every_suggestion() {
    let (dir, file) = demo("fix");
    let v = json(&run(
        &dir.0,
        &[
            path_str(&file),
            "--json",
            "--fix",
            "Holding pressure (bar)=440",
        ],
    ));
    let idx = setting_index(&v, "Holding pressure (bar)");
    for s in suggestions(&v) {
        assert_eq!(s["values"][idx].as_f64(), Some(440.0), "{s}");
    }
}

#[test]
fn ranges_and_steps_are_respected() {
    let dir = Scratch::new("grid");
    let file = dir.write("trials.csv", table(51, 20));
    let v = json(&run(
        &dir.0,
        &[
            path_str(&file),
            "--json",
            "--range",
            "Melt temperature (C)=200:270",
            "--step",
            "Melt temperature (C)=2",
            "--range",
            "Cooling time (s)=8:28",
            "--step",
            "Cooling time (s)=0.5",
        ],
    ));
    let melt = setting_index(&v, "Melt temperature (C)");
    let cooling = setting_index(&v, "Cooling time (s)");
    for s in suggestions(&v) {
        assert_on_grid(s["values"][melt].as_f64(), 200.0, 270.0, 2.0);
        assert_on_grid(s["values"][cooling].as_f64(), 8.0, 28.0, 0.5);
    }
}

#[test]
fn every_refusal_has_a_message_and_no_run_panics() {
    let (dir, demo_file) = demo("refusals");
    let empty = dir.write("empty.csv", "");
    let binary = dir.write("noise.csv", noise(4096));
    let constant = dir.write("constant.csv", constant_table());
    let missing = dir.0.join("missing.csv");
    let cases: Vec<Vec<&str>> = vec![
        vec![path_str(&missing)],
        vec![path_str(&demo_file), "--goal", "sideways"],
        vec![path_str(&demo_file), "--suggest", "9"],
        vec![path_str(&demo_file), "--result", "NoSuchColumn"],
        vec![path_str(&empty)],
        vec![path_str(&binary)],
        vec![path_str(&constant)],
    ];
    for args in &cases {
        let out = run(&dir.0, args);
        if out.status.code() != Some(0) {
            assert!(
                !stderr(&out).trim().is_empty(),
                "exit without a message: {args:?}"
            );
        }
    }
}
