//! The `trialscout` command line.
//!
//! Everything typed by the user is checked here, at the boundary: numbers are
//! parsed and must be finite, the suggestion count is 1 to 5, and `NAME=...`
//! arguments are split at the last `=` so a setting name may contain spaces,
//! brackets and `=` signs. A bad value stops the run with a message that says
//! what was expected and what arrived. Checks that need the table (a range
//! that does not fit the data, an unknown setting name) are made by the
//! analysis, which knows the table.
//!
//! # Interface for `main`
//!
//! * `Cli::parse()` reads the real arguments.
//! * `Cli::file` is the table to analyse. With no file and no command, `main`
//!   enters guided mode.
//! * `Cli::command` is `Some(Command::Demo)` for `trialscout demo`.
//! * `Cli::options()` gives the analysis settings, already validated.

use std::path::PathBuf;

use clap::{Parser, Subcommand};

use crate::analysis::Goal;
use crate::analyze::Options;

/// One-line description, shared by `--help` and the guided-mode header.
pub const SUMMARY: &str =
    "Proposes the next machine settings to try, from the trials you have already run.";

/// The crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// What `--version` prints: the version, then the credit line.
const VERSION_LINE: &str = concat!(env!("CARGO_PKG_VERSION"), "\nYunus Emre Vurgun & Fable 5.2");

/// The longer introduction shown by `--help`, in plain words.
const LONG_HELP: &str = "\
Setting up a machine means turning several knobs (temperature, pressure, \
speed, time) until the product comes out right. Usually this is done by \
feel, one knob at a time, and every trial costs material and hours.\n\n\
trialscout reads the table of trials you have already run: one row per \
trial, one column per setting, and one column for the measured result. It \
learns how the settings shape the result, then proposes the setting worth \
trying next, the one most likely to beat the best trial so far. Run that \
trial, add its row to the table and ask again.\n\n\
A suggestion is a proposal. Check every setting against the safety and the \
limits of your machine before you run it.";

/// Worked examples shown at the end of `--help`.
const EXAMPLES: &str = "\
Examples:
  trialscout demo
      Writes a sample table of 14 trials and analyses it, so you can see a result.
  trialscout trials.csv
      Analyses the table. Without --result, the last column is the result.
  trialscout trials.csv --result \"Scrap (%)\" --goal minimize
      Names the result column and says that a lower result is better.
  trialscout trials.csv --goal target=3.5
      Looks for settings that give a result of 3.5, rather than the lowest.
  trialscout trials.csv --range \"Cooling time (s)=8:28\"
      Keeps a setting inside the range the machine allows.
  trialscout trials.csv --step \"Cooling time (s)=0.5\"
      Puts suggestions on the step the machine accepts.
  trialscout trials.csv --fix \"Injection speed (mm/s)=80\"
      Holds a setting at 80 in every suggestion.
  trialscout trials.csv --suggest 3
      Gives three suggestions, the best bet first.
  trialscout trials.csv --append
      Adds the suggested rows to the end of trials.csv, result cell empty.
  trialscout trials.csv --json --no-open
      Prints only the result as JSON, and writes the report without opening it.";

/// Commands other than analysing a table.
#[derive(Subcommand, Debug, Clone, Copy, PartialEq, Eq)]
pub enum Command {
    /// Writes a sample table of 14 trials of an imagined machine into the
    /// current folder, then analyses it.
    Demo,
}

/// The parsed command line.
#[derive(Parser, Debug)]
#[command(
    name = "trialscout",
    version = VERSION_LINE,
    about = SUMMARY,
    long_about = LONG_HELP,
    after_help = EXAMPLES,
    subcommand_precedence_over_arg = true,
    args_conflicts_with_subcommands = true
)]
pub struct Cli {
    /// The table of trials: a CSV, semicolon or tab separated file with one
    /// row per trial. Leave it out to be asked for the file.
    #[arg(value_name = "FILE")]
    pub file: Option<PathBuf>,

    #[command(subcommand)]
    pub command: Option<Command>,

    /// The column that holds the measured result, by its name in the header.
    /// Without it, the last column is the result.
    #[arg(long, value_name = "COLUMN")]
    pub result: Option<String>,

    /// Whether a lower or a higher result is better: minimize, maximize, or
    /// target=VALUE to aim at one number.
    #[arg(long, value_name = "GOAL", default_value = "minimize", value_parser = parse_goal)]
    pub goal: Goal,

    /// The lowest and highest value a setting may take, as NAME=LO:HI, for
    /// example "Cooling time (s)=8:28". Without it, the observed values are
    /// widened by 10 % on each side.
    #[arg(long = "range", value_name = "NAME=LO:HI", value_parser = parse_range)]
    pub ranges: Vec<(String, f64, f64)>,

    /// The step the machine accepts for a setting, as NAME=SIZE, for example
    /// "Cooling time (s)=0.5". Suggestions land on that grid.
    #[arg(long = "step", value_name = "NAME=SIZE", value_parser = parse_step)]
    pub steps: Vec<(String, f64)>,

    /// Holds a setting at one value in every suggestion, as NAME=VALUE, for
    /// example "Injection speed (mm/s)=80".
    #[arg(long = "fix", value_name = "NAME=VALUE", value_parser = parse_fix)]
    pub fixes: Vec<(String, f64)>,

    /// How many settings to suggest, from 1 to 5. The first is the best bet.
    #[arg(long, value_name = "N", default_value = "1", value_parser = parse_suggest)]
    pub suggest: usize,

    /// A number that makes the random choices repeatable: the same table and
    /// seed give the same suggestions.
    #[arg(long, value_name = "N", default_value_t = 1)]
    pub seed: u64,

    /// Adds the suggested rows to the end of the input file, with an empty
    /// result cell, ready to fill in after the trial.
    #[arg(long)]
    pub append: bool,

    /// Where to write the HTML report. The default is
    /// <input-stem>.trialscout.html next to the input file.
    #[arg(long, value_name = "PATH")]
    pub out: Option<PathBuf>,

    /// Prints only the result as JSON on stdout. The files are still written,
    /// and their paths go to stderr.
    #[arg(long, global = true)]
    pub json: bool,

    /// Writes the report but does not open it in the browser.
    #[arg(long, global = true)]
    pub no_open: bool,
}

impl Cli {
    /// The analysis settings the command line asks for.
    pub fn options(&self) -> Options {
        Options {
            result: self.result.clone(),
            goal: self.goal,
            ranges: self.ranges.clone(),
            steps: self.steps.clone(),
            fixes: self.fixes.clone(),
            suggest: self.suggest,
            seed: self.seed,
            synthetic: false,
        }
    }
}

fn shape_error(raw: &str, shape: &str) -> String {
    format!("expected {shape}; got \"{raw}\"")
}

/// A finite number. `inf` and `NaN` parse as numbers but are refused.
fn parse_number(raw: &str, what: &str) -> Result<f64, String> {
    match raw.trim().parse::<f64>() {
        Ok(value) if value.is_finite() => Ok(value),
        _ => Err(format!("expected a number for {what}; got \"{raw}\"")),
    }
}

/// Splits `NAME=rest` at the last `=`. The name must not be empty.
fn split_name<'a>(raw: &'a str, shape: &str) -> Result<(String, &'a str), String> {
    let (name, rest) = raw
        .rsplit_once('=')
        .ok_or_else(|| shape_error(raw, shape))?;
    let name = name.trim();
    if name.is_empty() {
        return Err(shape_error(raw, shape));
    }
    Ok((name.to_string(), rest))
}

/// `--goal`: `minimize`, `maximize` (both spellings) or `target=VALUE`.
pub fn parse_goal(raw: &str) -> Result<Goal, String> {
    let text = raw.trim().to_ascii_lowercase();
    match text.as_str() {
        "minimize" | "minimise" => Ok(Goal::Minimise),
        "maximize" | "maximise" => Ok(Goal::Maximise),
        _ => match text.strip_prefix("target=") {
            Some(value) => Ok(Goal::Target(parse_number(value, "the target value")?)),
            None => Err(shape_error(
                raw,
                "minimize, maximize or target=VALUE, for example target=3.5",
            )),
        },
    }
}

/// `--range NAME=LO:HI`.
pub fn parse_range(raw: &str) -> Result<(String, f64, f64), String> {
    let shape = "NAME=LO:HI, for example \"Cooling time (s)=8:28\"";
    let (name, span) = split_name(raw, shape)?;
    let (lo, hi) = span
        .split_once(':')
        .ok_or_else(|| shape_error(raw, shape))?;
    Ok((
        name,
        parse_number(lo, "the lower end of the range")?,
        parse_number(hi, "the upper end of the range")?,
    ))
}

/// `--step NAME=SIZE`.
pub fn parse_step(raw: &str) -> Result<(String, f64), String> {
    let shape = "NAME=SIZE, for example \"Cooling time (s)=0.5\"";
    let (name, size) = split_name(raw, shape)?;
    Ok((name, parse_number(size, "the step size")?))
}

/// `--fix NAME=VALUE`.
pub fn parse_fix(raw: &str) -> Result<(String, f64), String> {
    let shape = "NAME=VALUE, for example \"Injection speed (mm/s)=80\"";
    let (name, value) = split_name(raw, shape)?;
    Ok((name, parse_number(value, "the fixed value")?))
}

/// `--suggest N`: a whole number from 1 to 5.
pub fn parse_suggest(raw: &str) -> Result<usize, String> {
    match raw.trim().parse::<usize>() {
        Ok(count) if (1..=5).contains(&count) => Ok(count),
        _ => Err(format!(
            "expected a number of suggestions from 1 to 5; got \"{raw}\""
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Cli {
        Cli::try_parse_from(std::iter::once("trialscout").chain(args.iter().copied()))
            .expect("the arguments are valid")
    }

    #[test]
    fn file_with_documented_defaults() {
        let cli = parse(&["trials.csv"]);
        assert_eq!(cli.file, Some(PathBuf::from("trials.csv")));
        assert_eq!(cli.command, None);
        assert_eq!(cli.goal, Goal::Minimise);
        assert_eq!(cli.suggest, 1);
        assert_eq!(cli.seed, 1);
        assert!(!cli.append && !cli.json && !cli.no_open);
    }

    #[test]
    fn no_arguments_means_guided_mode() {
        let cli = parse(&[]);
        assert_eq!(cli.file, None);
        assert_eq!(cli.command, None);
    }

    #[test]
    fn demo_command_takes_the_json_switch() {
        let cli = parse(&["demo", "--json"]);
        assert_eq!(cli.command, Some(Command::Demo));
        assert!(cli.json);
    }

    #[test]
    fn goals_and_both_spellings() {
        assert_eq!(parse_goal("minimise"), Ok(Goal::Minimise));
        assert_eq!(parse_goal("MAXIMIZE"), Ok(Goal::Maximise));
        assert_eq!(parse_goal("target=3.5"), Ok(Goal::Target(3.5)));
        assert!(parse_goal("target=inf").is_err());
        assert!(parse_goal("lowest").is_err());
    }

    #[test]
    fn names_are_split_at_the_last_equals() {
        let (name, lo, hi) = parse_range("Melt temperature (C)=210:270").expect("valid");
        assert_eq!(
            (name.as_str(), lo, hi),
            ("Melt temperature (C)", 210.0, 270.0)
        );
        let (name, size) = parse_step("A = b=0.5").expect("valid");
        assert_eq!((name.as_str(), size), ("A = b", 0.5));
    }

    #[test]
    fn malformed_arguments_are_refused_with_the_shape() {
        for raw in ["Cooling time=8", "=8:28", "Cooling=a:b", "Cooling=8:nan"] {
            let error = parse_range(raw).expect_err("must be refused");
            assert!(
                error.contains("NAME=LO:HI") || error.contains("a number"),
                "{error}"
            );
        }
        assert!(parse_step("Cooling=0,5").is_err());
        assert!(parse_fix("Speed").is_err());
    }

    #[test]
    fn suggestion_count_is_one_to_five() {
        assert_eq!(parse_suggest("1"), Ok(1));
        assert_eq!(parse_suggest(" 5 "), Ok(5));
        assert!(parse_suggest("0").is_err());
        assert!(parse_suggest("6").is_err());
        assert!(parse_suggest("two").is_err());
    }
}
