# Feeding experiment – mock pond, 10 December 2026

**Goal:** check, in the mock pond in the building with fake prawns, that
1. the Raspberry Pi 5 + camera detects the prawns, and
2. when prawns are detected, the Pi runs the feeder for a time that depends on how many
   there are (levels 1 / 3 / 5 prawns).

Everything is recorded so each result can be checked afterwards.

## What the program does

```
camera ──> prawn model ──> count per frame ──> median over the last 10 s
                                                      │
                          level: 1+ → 2 s, 3+ → 4 s, 5+ → 6 s   (experiment_config.yaml)
                                                      │
                     spinner on ──> auger (food screw) runs N s ──> auger off ──> spinner off
```

- The decision uses the **median count over 10 s**, not a single frame (single frames jump around).
- **One feeding per trial** by default, then it keeps recording until the trial ends.
- The auger **never runs longer than 15 s** (safety cap), and all motors are stopped on
  exit, on errors and on Ctrl+C.
- Camera, model and recording are `live_prawn_detect.py` (repository root); this
  folder only adds the feeder and the rule.

## Files

| File | What it is |
|---|---|
| `experiment_config.yaml` | **All settings: pins, motor signals, levels → seconds, window, trial length.** Change things here. |
| `feeding_experiment.py` | The program (commands below) |
| `feeder.py` | Motor control (auger + spinner) |
| `exp.sh` | Short way to run it on the Pi |
| `trial_sheet.csv` | Sheet for manual notes during the trials |
| `runs/` | Results (created when running; not in git) |

## Assumptions to check with whoever wired the feeder

| Assumption | Value now | Where to change |
|---|---|---|
| Motors get an RC-style pulse signal (like from the RC receiver) | `control: servo` | `feeder.control` (`onoff` for a relay board) |
| Auger signal wire on GPIO18 (physical pin 12) | `auger.gpio: 18` | `feeder.auger.gpio` |
| Spinner signal wire on GPIO13 (physical pin 33) | `spinner.gpio: 13` | `feeder.spinner.gpio` |
| Ground wire on a ground pin (e.g. physical pin 6) | – | wiring |
| STOP = 1000 µs, RUN = 2000 µs | | `stop_us` / `run_us` |
| The Pi controls the spinner (not automatic) | `spinner.enabled: true` | `false` if it runs by itself |
| Seconds per level: 1 → 2 s, 3 → 4 s, 5 → 6 s | | `decision.levels` (set by the research team) |

**GPIO number ≠ physical pin number.** The config uses GPIO numbers. Never connect a red
(power) wire from the feeder to the Pi.

## Setup on the Raspberry Pi (once)

1. Get the code onto the Pi: `git pull` of the `feeder` branch, or copy the whole
   `econ_fish_prawn` folder from a USB stick.
2. If not done before, in the repository root: `bash install.sh`
3. GPIO library: `.venv/bin/pip install lgpio`
4. Go to this folder: `cd experiments/preliminary/2026-12-10_feeder_trial_mock_pond`

## Working without a screen

Connect to the Pi from a laptop (SSH or VNC / Raspberry Pi Connect – ask how it was set up)
and run the commands there. Everything is printed in the terminal:
- a box with all settings at the start,
- a status line every 2 s (count now + confidences, 10 s median, level, state, FPS, CPU °C),
- a highlighted box at each feeding start and end,
- a result box at the end: **OK / PROBLEM / DIFFERENT LEVEL**, a 10-second table, the files saved.

**Live video:** during experiment 2 open `http://<pi-address>:8080` in a browser on the laptop
(same network). The address is printed at the start (`LIVE VIEW: ...`).

## Protocol for tomorrow

Write every run into `trial_sheet.csv` (or on paper) and film the feeder with a phone.
Add `--note "..."` to any command to save a remark with the run.

### Experiment 1 – Can the Pi run the feeder? (no camera)

```bash
bash exp.sh feeder-test --dry-run --no-wait     # prints the steps, nothing moves
bash exp.sh feeder-test                         # real: level 1, 3, 5 (2 / 4 / 6 s) in turn
```

Before each step it waits for Enter (put a cup under the feeder), runs spinner → auger N s →
stop, and asks "What happened?" – type e.g. `both turned, 12 g`; it is saved with the run.
- `--auger 3` runs once for 3 s; `--spinner-only 3` runs only the spinner.
- If nothing moves: check wiring / GPIO numbers; try other pulses, e.g. `--run-us 1800`
  or `--stop-us 1500 --run-us 2000`. Write the working values into `experiment_config.yaml`.
- If a motor keeps running: `bash exp.sh stop` (or Ctrl+C, or unplug the feeder power).
- Weighing the food per step turns "seconds" into "grams" for each level.

### Experiment 2 – Detection + feeding

Start, place the prawns during the 5 s countdown. It counts for 10 s, decides, feeds once,
and keeps recording until 90 s.

```bash
bash exp.sh trial --prawns 0      # control: must NOT feed
bash exp.sh trial --prawns 1      # expected: level 1 → 2 s
bash exp.sh trial --prawns 3      # expected: level 3 → 4 s
bash exp.sh trial --prawns 5      # expected: level 5 → 6 s
```

- At the end it prints **RESULT: OK** (fed at the expected level), **PROBLEM**, or
  **DIFFERENT LEVEL** (detected a different number of prawns than placed).
- If detection is poor: `--conf 0.15`, move the prawns to the centre, improve the light.
  `bash exp.sh detect --prawns N` checks detection alone, without feeding.
- If time allows, repeat each level 2–3 times, and once with prawns partly hidden.

## What each run saves

`runs/<command>_<N>prawns/<date_time>/`:

| File | Content |
|---|---|
| `annotated.mkv` | Video with detections + info panel (placed / count now + confidences / median / level / state / FPS / CPU), count graph of the last 30 s, **red frame while feeding** |
| `raw.mkv` | Clean camera video (can be re-analysed later) |
| `timeline.png` | The whole run in one picture: count per frame, 10 s median, levels, placed number, when the auger ran |
| `console_log.txt` | Everything printed in the terminal |
| `decisions.csv` | Once per second: count, confidences, median, mean, state, level, feeder progress, FPS, CPU °C |
| `feedings.csv` | Each feeding: start / end, median, level, planned and actual auger seconds |
| `motor_events.csv` | Every motor start / stop, to the millisecond |
| `detections.csv`, `per_frame.csv`, `summary.json` | Every detection (box, keypoints), count per frame, camera/model info |
| `experiment_summary.json` | Result (OK / PROBLEM), expected vs detected, per-10-second table, feedings, rule |
| `config_used.yaml`, `run_info.json` | Settings, code version, command, note, Pi power / temperature state |
| `snapshots/` | One image every 10 s |

Experiment 1 (`runs/feeder_test/...`): `console_log.txt`, `motor_events.csv`,
`feeder_test_results.json` (each step: planned / actual seconds + your note).

`runs/experiment_log.csv` gets **one line per run, with its result** – the overview of the day.
Copy the whole `runs/` folder to Drive / a USB stick at the end of the day.

## Tested so far

On a Mac, `--dry-run`, with a recorded pond video as the camera: both experiments, the rule
(fed once at the right level after the 10 s window), the live view, all output files, and that
Ctrl+C / kill during a feeding stops the motors at once. **Not tested:** the
real motors, the real wiring and the Pi itself – that is Experiment 1 tomorrow.
