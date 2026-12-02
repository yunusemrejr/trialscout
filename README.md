# trialscout

trialscout reads the trials you have already run on a machine and suggests which settings to try next.

In technical terms: Bayesian optimisation and design of experiments for machine settings, from a CSV of past trials.

## The problem, explained simply

Getting a new recipe right means changing several things: oven temperature, baking time, the amount of water. Most people change one thing at a time and go by feel, and it takes many attempts. Setting up a machine works the same way, except that every attempt costs material and machine time. There is a mathematical method that picks each next attempt so that as few as possible are needed (Bayesian optimisation), but until now using it has meant writing a program. trialscout brings it to a table anyone can keep: one row per trial, with the settings used and the result measured. It learns from the rows how the settings shape the result and proposes the next settings worth trying. You run that trial, add the row, and ask again.

## What you get

![Report from the synthetic demo](docs/report.png)

Read the verdict first. It gives the suggested settings and, when the data supports a model, a predicted result and range. The charts show the best result so far and what the model learned. Check each proposal against machine and safety limits before running it.

## Try it in one minute

| System | How |
| --- | --- |
| Windows | Download the `.exe` from the [Releases page](https://github.com/yunusemrejr/trialscout/releases/latest) and double-click it. |
| macOS and Linux | `curl -fsSL https://raw.githubusercontent.com/yunusemrejr/trialscout/main/install.sh \| sh` |
| Windows, from a terminal | `irm https://raw.githubusercontent.com/yunusemrejr/trialscout/main/install.ps1 \| iex` |

Then run:

```sh
trialscout demo
```

The demo creates 14 synthetic injection-moulding trials with four settings and scrap percentage as the result. In the checked run it suggested 248 °C melt temperature, 450 bar holding pressure, 21 seconds cooling and 66 mm/s injection speed. The predicted scrap was 3.59%, with a 90% range of 0.484 to 6.7%.

## Use it on your own data

Export a spreadsheet as CSV, with a header and one row per trial. Put settings in separate columns and the measured result in the last column, or name it with `--result`. These five rows come from the synthetic demo:

```csv
Melt temperature (C),Holding pressure (bar),Cooling time (s),Injection speed (mm/s),Scrap (%)
262,490,21.5,71,5.92
268,625,14.5,58,17.41
229,410,21,52,7.03
247,535,21,92,4.62
234,475,21,118,5.93
```

```sh
trialscout trials.csv
```

| Option | Purpose |
| --- | --- |
| `--result "Scrap (%)"` | Select the measured result. |
| `--goal minimize`, `maximize`, or `target=3.5` | Choose the desired direction or target. |
| `--range "Cooling time (s)=8:28"` | Specify allowed limits. |
| `--step "Cooling time (s)=0.5"` | Specify the machine's setting increment. |
| `--fix "Injection speed (mm/s)=80"` | Hold a setting fixed. |
| `--suggest 3` | Request up to five suggestions. |
| `--append` | Add suggested rows to the input, with empty results. |
| `--json --no-open` | Print machine-readable results without opening a browser. |

A row with settings but no result is a planned trial and is avoided in suggestions. Without an explicit range, the observed range is widened by 10% of its spread on each side. A setting that never changes is held fixed unless a range is supplied. If all settings are fixed, supply at least one range. Values outside an explicit range are an error.

## How to read the result

The verdict says whether to try settings, explore first, or whether no usable relation was found. Suggestions with predictions include a 90% range; exploratory suggestions do not claim a predicted result. The best-so-far chart shows progress by trial. The predicted-versus-measured chart checks how well the fitted model describes the trials. Sensitivity bars and setting slices show what the model estimates, not proof of causation.

Choose a safe suggestion, run it, record the result and analyse the file again. The report and a separate `*.trialscout-next.csv` file are written beside the input. The suggestions file starts with a UTF-8 byte-order mark for spreadsheet compatibility.

## How it works

The tool scales each setting to its allowed range. A Gaussian process is a model that estimates a result and uncertainty at untried settings from nearby trials. It searches for settings with a good expected improvement over the best result, while avoiding existing and planned rows. With too few distinct trials, it instead suggests spread-out settings to learn about the range. It checks predictions by leaving each trial out in turn while retaining the fitted model parameters. Those parameters were fitted using all trials, so this check can be optimistic.

The [technical guide](docs/how-it-works.md) describes the algorithm and its limits.

## What it cannot do

The model cannot guarantee a better result, prove that a setting causes a change, or know an unrecorded machine constraint. A broad range is not permission to run unsafe settings. Sparse, noisy, biased or changing process data can mislead it. It cannot predict when there are too few distinct trials or when it finds no usable relation. Constant results do not provide a useful optimisation signal.

## Can I trust it?

The application runs locally and does not send data or write to plant equipment. With the same input and options, JSON output is repeatable. The Rust application calls the C predictor in `core/` and the C++ learning code in `ml/`. Tests include a synthetic planted-answer demo and sanitizer checks for the native code. The tool has not been validated on your plant's data; please report wrong results as issues. Release checksums and build provenance cannot be confirmed from this checkout.

The binaries are not code-signed. Windows SmartScreen may require selecting "More info" and then "Run anyway". On macOS, a file downloaded through a browser may need `xattr -d com.apple.quarantine trialscout` before it will start.

## Other tools that are close

Bayesian optimisation libraries such as BoTorch and scikit-optimize offer programmable optimisation; trialscout is a local command-line tool built around a trial table and a report.

## Build from source

You need Rust 1.82 or newer and a C and a C++ compiler.

```sh
git clone https://github.com/yunusemrejr/trialscout
cd trialscout
cargo build --release
```

The executable is in `target/release/`.

## The family

- [tripsleuth](https://github.com/yunusemrejr/tripsleuth): after a shutdown, shows which measurements went wrong first.
- [stepdrift](https://github.com/yunusemrejr/stepdrift): finds the step of a machine cycle that is getting slower.
- [swingtune](https://github.com/yunusemrejr/swingtune): recommends how much detail a data archive can leave out for each signal.
- [fit2st](https://github.com/yunusemrejr/fit2st): learns a formula from past data and writes it as controller code.
- [cyclejitter](https://github.com/yunusemrejr/cyclejitter): checks from a network recording whether devices talk on time.
- [stopsift](https://github.com/yunusemrejr/stopsift): counts running time, cycles and short stops from one signal.
- [taggrammar](https://github.com/yunusemrejr/taggrammar): finds misspelt signal names and matches old names to new ones.
- [tagtwins](https://github.com/yunusemrejr/tagtwins): finds differently named signals that show the same sensor.
- [clockmend](https://github.com/yunusemrejr/clockmend): puts two recordings with disagreeing clocks on one clock.

All ten share one small library, [plantbench](https://github.com/yunusemrejr/plantbench): the file reader, the numerics and the report pages.

## Licence and credits

MIT licence. Made by Yunus Emre Vurgun & Fable 5.2.
