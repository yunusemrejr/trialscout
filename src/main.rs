//! `trialscout` proposes the next machine settings to try, from the trials
//! already run on the machine. It reads a table with one row per trial, learns
//! how the settings shape the result, and writes an HTML report and a CSV of
//! suggested rows.
//!
//! Exit codes: 0 an answer was given (suggestions, exploration points, or a
//! note that the trials show no relation); 1 the table was read but there is
//! no answer to give; 2 the run could not start, or a file could not be read
//! or written.

mod analysis;
mod analyze;
mod cli;
mod demo;
mod ffi;
mod output;
mod render;

use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Parser;
use plantbench::launch;

use analyze::{analyse, AnalyseError, Options};
use cli::{Cli, Command, SUMMARY, VERSION};

/// A run that stopped early: its exit code and the message for stderr.
struct Stop {
    code: u8,
    message: String,
}

impl From<AnalyseError> for Stop {
    fn from(error: AnalyseError) -> Self {
        let code = match error {
            AnalyseError::NoAnswer(_) => 1,
            AnalyseError::Usage(_) | AnalyseError::Data(_) => 2,
        };
        Self {
            code,
            message: error.to_string(),
        }
    }
}

/// A file or output problem: the run could not finish, exit code 2.
fn failed(message: impl Into<String>) -> Stop {
    Stop {
        code: 2,
        message: message.into(),
    }
}

/// Where and how the results of one run are delivered.
#[derive(Default)]
struct Delivery {
    out: Option<PathBuf>,
    append: bool,
    json: bool,
    no_open: bool,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let guided = cli.file.is_none() && cli.command.is_none();
    let code = match run(&cli) {
        Ok(()) => 0,
        Err(stop) => {
            let _ = writeln!(io::stderr(), "trialscout: {}", stop.message);
            stop.code
        }
    };
    // A double-clicked window would close before the message is read.
    if guided {
        launch::pause_before_exit();
    }
    ExitCode::from(code)
}

fn run(cli: &Cli) -> Result<(), Stop> {
    let delivery = Delivery {
        out: cli.out.clone(),
        append: cli.append,
        json: cli.json,
        no_open: cli.no_open,
    };
    match (&cli.command, &cli.file) {
        (Some(Command::Demo), _) => demo_run(&delivery),
        (None, Some(file)) => deliver(file, &cli.options(), &delivery),
        (None, None) => guided_run(),
    }
}

/// `trialscout demo`: writes the demo table into the current folder and
/// analyses it with the demo settings.
fn demo_run(delivery: &Delivery) -> Result<(), Stop> {
    let dir = std::env::current_dir()
        .map_err(|error| failed(format!("could not read the current folder: {error}")))?;
    let input = demo::write_demo(&dir).map_err(failed)?;
    let _ = writeln!(
        io::stderr(),
        "trialscout: wrote the demo table {}",
        input.display()
    );
    let mut opts = demo::demo_options();
    opts.synthetic = true;
    deliver(&input, &opts, delivery)
}

/// No arguments: asks for the file and the result column, then analyses with
/// the defaults.
fn guided_run() -> Result<(), Stop> {
    write_to(io::stdout(), &launch::about("trialscout", VERSION, SUMMARY))?;
    let Some(input) = launch::guided_path()
        .map_err(|error| failed(format!("could not read the path: {error}")))?
    else {
        return Ok(());
    };
    let headers = output::input_headers(&input).map_err(failed)?;
    let opts = Options {
        result: ask_result_column(&headers)?,
        ..Options::default()
    };
    deliver(&input, &opts, &Delivery::default())
}

/// Analyses one table, writes the report and the suggestions CSV, and shows
/// the result: the summary on stdout, or with `--json` the JSON on stdout and
/// the file paths on stderr.
fn deliver(input: &Path, opts: &Options, how: &Delivery) -> Result<(), Stop> {
    let analysis = analyse(input, opts)?;
    let (html, csv) = output::out_paths(input, how.out.as_deref());
    render::write_report(&analysis, &html).map_err(failed)?;
    let rows = output::suggestions_csv(input, &analysis).map_err(failed)?;
    write_file(&csv, rows.as_bytes())?;
    if how.append {
        output::append_suggestions(input, &analysis).map_err(failed)?;
    }
    let files = output::written_files(&html, &csv);
    if how.json {
        let json = serde_json::to_string_pretty(&analysis)
            .map_err(|error| failed(format!("could not print the result: {error}")))?;
        write_to(io::stdout(), &format!("{json}\n"))?;
        write_to(io::stderr(), &files)?;
    } else {
        let summary = output::terminal_summary(&analysis);
        write_to(io::stdout(), &format!("{summary}\n{files}"))?;
    }
    if launch::should_open_browser(how.no_open) {
        if let Err(error) = launch::open_in_browser(&html) {
            let _ = writeln!(
                io::stderr(),
                "trialscout: could not open the report: {error}"
            );
        }
    }
    Ok(())
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<(), Stop> {
    std::fs::write(path, bytes)
        .map_err(|error| failed(format!("could not write {}: {error}", path.display())))
}

/// Writes text to a stream. A closed pipe is a failed run, not a panic.
fn write_to(mut stream: impl Write, text: &str) -> Result<(), Stop> {
    stream
        .write_all(text.as_bytes())
        .and_then(|()| stream.flush())
        .map_err(|error| failed(format!("could not write output: {error}")))
}

/// Asks which column holds the result. Enter takes the last column, as file
/// mode does. A wrong answer asks again.
fn ask_result_column(headers: &[String]) -> Result<Option<String>, Stop> {
    let list: Vec<String> = headers
        .iter()
        .enumerate()
        .map(|(index, name)| format!("  {}. {name}", index + 1))
        .collect();
    write_to(
        io::stdout(),
        &format!("Columns in the file:\n{}\n", list.join("\n")),
    )?;
    loop {
        write_to(
            io::stdout(),
            "Which column holds the result? Type its number or name.\n\
             Press Enter for the last column: ",
        )?;
        let mut line = String::new();
        io::stdin()
            .lock()
            .read_line(&mut line)
            .map_err(|error| failed(format!("could not read the answer: {error}")))?;
        let answer = line.trim();
        if answer.is_empty() {
            return Ok(None);
        }
        if let Some(name) = pick_column(headers, answer) {
            return Ok(Some(name));
        }
        write_to(
            io::stdout(),
            &format!("No column \"{answer}\" and no column with that number. Try again.\n"),
        )?;
    }
}

/// The column named by a number from the list, or by its name.
fn pick_column(headers: &[String], answer: &str) -> Option<String> {
    if let Ok(number) = answer.parse::<usize>() {
        return number
            .checked_sub(1)
            .and_then(|index| headers.get(index))
            .cloned();
    }
    headers
        .iter()
        .find(|name| name.trim().eq_ignore_ascii_case(answer))
        .cloned()
}
