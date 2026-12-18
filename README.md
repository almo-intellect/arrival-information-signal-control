# Arrival forecasts for look-ahead traffic signal control: simulation code

Code of the paper by Lauro Mota and Obiora Nnene, *Does adaptive signal control need a trained
arrival forecaster? A closed-loop comparison of a travel-time projection, a compact transformer and
a foundation model* (working title; manuscript in preparation).

This repository holds the code behind a simulation study of adaptive traffic signal control in
SUMO. A look-ahead (rolling-horizon) controller plans the next 20 to 60 seconds of green at each
signal of a 4- or 6-signal street from its loop detectors and, optionally, a forecast of the
vehicles arriving in the next 60 s (12 bins of 5 s). The study asks how much of the controller's
benefit comes from a trained forecaster. It compares the controller with no forecast, with
forecasts that need no training (a recent average, a travel-time projection with or without
platoon dispersion, and the departures planned by the upstream signal), with learned forecasts
(ridge regression and a compact transformer), with two zero-shot time-series foundation models
(Timestral and Chronos-2), and with the true vehicle positions. It also compares it with standard
and schedule-driven signal control, and scores the forecasters on filmed traffic.

**Naming.** In the code, `visu`, `VISU` and `compact` all denote the paper's compact transformer
forecaster: the model in `src/model/architecture.py`, wrapped by
`forecasters.VisuArterialForecaster` and trained by `train_visu_arterial.py`. The "general" or
"multi-layout" model is this transformer trained on 48 random street layouts
(`visu_arterial_general.pth`). In campaign B the arm `truth` is the paper's "true positions" and
`shared` its "shared plans".

**Not included:**
- simulation results, run logs and tables of numbers;
- the experiment protocols and planning notes (the paper describes the protocol and its deviations);
- training data (it can be regenerated, see below);
- the manuscript;
- the city network and the models trained on it;
- the real-traffic data;
- the foundation-model weights.

`weights/` holds the trained forecasters and can be left out (see below).

## Layout

| Folder | What it holds |
|---|---|
| `cloud_integration/` | simulator, controllers, forecasters, experiment drivers, job lists, checks; `planner.c`, `schic.c` |
| `cloud_integration/arterial/` | reference street (SUMO network, detectors, routes, `network.json`, `build_network.py`) |
| `cloud_integration/arterial_variants/` | test streets: `short`, `long`, `slow`, `fast`, `mixed`, `six`; `cross1` and `wide` for the turning cases |
| `src/model/`, `src/sumo/` | transformer architecture; SUMO signal actuator |
| `config/` | the settings used in the test of campaign B (no results) |
| `realdata/` | accuracy test on filmed traffic (CityArtery trajectories) |
| `vast/` | set-up and queue scripts used on the rented Linux machine (see below) |
| `analysis/campaign_a/`, `analysis/campaign_b/` | statistics, tests of the statistics on invented data, table and number generation |
| `manuscript_short/figures/scripts/` | scripts of the paper's figures |
| `weights/` | trained weights and ridge coefficients, in the folders where the code expects them |

Keep `cloud_integration/` and `src/` side by side: the scripts add the repository root and
`cloud_integration/` to `sys.path` themselves. Run everything from the repository root.

## How the code maps to the paper

**Look-ahead controller.**
- Corrected version (campaign B, the paper's controller): `planners.py` with the C search
  `planner.c`. Its options are letters in the arm name: `a y d t c q s u v 1-9`, listed at the top
  of `campaign_b.py`. An arm's name is its full setting, e.g. `shared/h60/w0.5/aydt4`: forecast,
  horizon, forecast weight, options.
- Earlier version (campaign A, "the controller before its correction"): `lookahead.py`, run by
  `network_sim.py` as the controllers `optimizer` (no forecast), `visu` (compact transformer),
  `timestral` (any foundation model) and `teacher` (true positions).

**Forecasts.**
- `forecasters.py`: the compact transformer (`VisuArterialForecaster`) and the wrapper for
  Timestral.
- `extra_forecasters.py`: `projection`, `recent`, `balance`, `stock`, `ridge`, the oracles
  `oracle-*` and `replay-*`, and `make_timestral`.
- `shared_plans.py`: `dispersed` (Robertson platoon dispersion), `shared`, `sharedflat` and
  `projection1s` (the projection at 1-s timing).
- `chronos2_forecaster.py`: Chronos-2.
- True positions: arm `positions` in campaign A, `truth` in campaign B.
- The ridge model is fitted by `fit_ridge.py`.

**Training the transformer.**
1. `generalization_arterial.py --stage build` writes the test streets and the random training
   layouts.
2. `generate_arterial_data.py` records the training hours.
3. `train_visu_arterial.py` trains the model.
4. `vast/train_e5.sh` re-trains each model type with five seeds.

**Standard controllers.**
- Campaign B: fixed-time `fixed:`, coordinated actuated `coord:`, actuated `act:` and
  max-pressure `mp:`, with their tuning on development seeds, in `standard.py`.
- Campaign A: `fixed`, `greenwave`, `actuated` and `pressure` in `network_sim.py`
  (`pressure_controller.py`); `maxpressure`, `maxpressure_cars` and the fixed-time plans
  `plan:<cycle>-<share>-<offsets>` in `campaign.py`.

**Schedule-driven control.** `schedule_driven.py` with the C search `schic.c`. The arm option
`S` selects it, and `Q` selects it with queueing dynamics (the version tested in the paper).

**Foundation models.**
- Timestral: arms `timestral-<size>`. Package and weights are pinned to fixed versions: see
  `extra_forecasters.TIMESTRAL_REVISIONS` and `vast/setup_fm.sh`.
- Chronos-2: arm `chronos2`. Package `chronos-forecasting` 3.0.0, with the model revision pinned in
  `chronos2_forecaster.py`.
- In campaign B both run in two-hour scenarios (`w55`, `w70`, `w85`, `w100`): the first hour runs
  the controller without a forecast in every arm and gives the models their history; the second
  hour is measured.
- Accuracy on held-out hours (campaign A): `heldout.py` and `compare_forecasters.py`.

**Streets, demand, faults and measures.**
- Streets: `arterial/`, `arterial_variants/`, `generalization_arterial.CONDITIONS` (loop faults
  `miss20` and `far_dead`, turning traffic).
- Demand: `scenarios.py`; demand as a share of capacity (`x40` to `x100`, and the two-hour `w55`
  to `w100`) in `campaign_b.capacity_plan`.
- Measures: `kpis.py`, `campaign.read_trips` and `campaign_b.trips_after` (delay = time lost plus
  time waited to enter; time standing still = SUMO's waiting time).

**Campaign A** (`campaign.py`, the study before the controller was corrected): stages `pilot`,
`core`, `more`, `tune`, `tuned`, `simple`, `oracle`, `standard`, `plans`, `best_plans`,
`sensitivity` and `corrected`; `record` (recorded detector hours for E1); `seeds_*` (E5,
re-trained models); `fm_*` (E4, foundation model in the loop).
`python cloud_integration/campaign.py --list` shows the stages and their numbers of runs.

**Campaign B** (`campaign_b.py --file <name> --jobs <jobs.json> --workers <n>`, the paper's test):
- Job lists: `dev_jobs*.py` (development grids), `tune_jobs.py`, `tune_fm_jobs.py` and
  `test_jobs.py`.
- Readers: `dev_read*.py`, `tune_read.py`, `tune_fm_pick.py` (Timestral's setting),
  `vast/c2_pick.py` (Chronos-2's setting and its test jobs) and `vast/read_runs.py`.
- Checks:
  - `tests_planner.py`, `tests_multi.py`, `tests_schic.py`: the C searches against reference
    solutions.
  - `tests_warm.py`: identical vehicles after the first hour in every arm.
  - `measure_discharge.py`: queue discharge measured in SUMO.
  - `look_inside.py`: a development view of the controller.

**Real traffic.** `realdata/` scores the simulation-trained forecasters on CityArtery (S. Wang,
Mendeley Data, version 1, 2025, doi:10.17632/ftzzmh2cmt.1, CC BY 4.0). The data are not included.
`realdata/download.py` downloads the files named in the dataset's metadata (`dataset.json` and
`folders.json`, fetched from Mendeley Data first) and checks every file's SHA-256.

**Statistics.**
- `analysis/campaign_b/`: `stats_b.py`, tested by `test_stats_b.py` with `fake_runs.py`;
  `make_tables_b.py` and `numbers_for_text.py`.
- `analysis/campaign_a/`:
  - `stats.py` (campaign A), `stats_seeds.py` (E5), `stats_fm.py` (E4), `stats_heldout.py` (E1),
    `rq3_stats.py`;
  - tests on invented data: `test_stats.py`, `test_stats2.py`;
  - independent re-computations: `check_independent*.py`;
  - tables and derived numbers: `make_tables.py`, `make_log.py`, `paper_numbers.py`;
  - analyses marked exploratory in the paper.

## Software

The runs used:
- Linux x86_64 (glibc 2.39) and Python 3.12.3;
- SUMO 1.24.0 from pip (`eclipse-sumo`, `libsumo`, `sumolib`, `traci`);
- numpy 2.4.3, scipy 1.18.1 and torch 2.11.0+cu128;
- for the foundation models, a graphics card with 16 GB.

These versions come from the run provenance and are pinned in `requirements.txt`. pandas and
matplotlib are needed by the analysis, real-traffic and figure scripts; their versions were not
recorded. A C compiler (`gcc`) is needed: `planners.py` and `schedule_driven.py` compile
`planner.c` and `schic.c` on first use.

Timestral and Chronos-2 are not part of this repository. Install them separately, under their own
licences:
- Timestral:
  `pip install "git+https://github.com/mistralai/timestral.git@a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff"`;
  weights at the revisions in `extra_forecasters.TIMESTRAL_REVISIONS`.
- Chronos-2: `pip install chronos-forecasting==3.0.0`. It was used in a separate environment that
  also sees the system packages (`python -m venv --system-site-packages`), so that every other
  package stayed the same.

```sh
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
export SUMO_HOME=$(python -c "import sumo; print(sumo.SUMO_HOME)")
export LIBSUMO_AS_TRACI=quiet   # optional: SUMO in-process; `campaign.py --stage check` tests that it gives the same waits as TraCI
```

The SUMO binary needs the X11/GL libraries listed in `vast/setup_a.sh` on a minimal system.

## Running

Put the weights where the code reads them, or train your own:

```sh
cp -r weights/cloud_integration/. cloud_integration/
```

This places:
- `cloud_integration/models/visu_arterial_general.pth`: the compact transformer;
- `cloud_integration/results/campaign/models/general_s0..4.pth`: five copies re-trained with other
  seeds;
- `cloud_integration/results/campaign/ridge.npz`: the ridge model.

`cloud_integration/results/campaign/` is also where every run is written. On the rented machine
it was a link to `/workspace/out`.

```sh
# training data and models (optional when the weights are used)
python cloud_integration/generalization_arterial.py --stage build
python cloud_integration/generate_arterial_data.py               # 240 h on the 48 layouts
python cloud_integration/train_visu_arterial.py --device cuda
python cloud_integration/fit_ridge.py

# campaign B: tuning grid of the look-ahead controller (development seeds)
python cloud_integration/tune_jobs.py tune_jobs.json
python cloud_integration/campaign_b.py --file tune --jobs tune_jobs.json --workers 60

# campaign B: standard controllers, search fixed before the test (cycles 40 to 120 s)
python cloud_integration/standard.py --workers 60                # writes standard_best.json
# widened after the test: fixed-time and coordinated plans at 40 to 70% of capacity
python cloud_integration/standard.py --workers 24 --file standard_short --cycles 30 35 45 --kinds fixed coord --loads x40 x55 x70
python cloud_integration/standard.py --workers 44 --file standard_min --cycles 26 28 --kinds fixed coord --loads x40 x55 x70 \
    --streets base short long slow mixed six

# checks
python cloud_integration/tests_planner.py && python cloud_integration/tests_multi.py && python cloud_integration/tests_schic.py

# campaign A
python cloud_integration/campaign.py --stage check --workers 6
python cloud_integration/campaign.py --stage pilot core more tune tuned simple oracle standard plans best_plans sensitivity --workers 60
```

Cycles of 26 and 28 s were not searched on the 70 km/h street (`fast`): with its 5-s yellows such
a cycle leaves the main street less than the minimum green of 10 s. For each street, demand level
and kind of plan, the setting with the lowest delay over the three searches is the one used in the
test (`config/standard_plans.json`); `config/standard_plans_first_search.json` holds the choices
of the search fixed before the test.

**The test of campaign B.** `config/arms.json` holds the setting chosen for each forecast and the
streets and cases of the test; `config/standard_plans.json` the standard controllers' settings.

```sh
python cloud_integration/test_jobs.py config/arms.json config/standard_plans.json jobs/
python cloud_integration/campaign_b.py --file main --jobs jobs/test_main.json --workers 60   # likewise seeds, cases, original, schedule, standard_test
```

`test_jobs.py` builds only the foundation-model part when `arms.json` names a foundation model,
because that setting was chosen after the other parts had been built. To build the other parts,
use a copy of `config/arms.json` without the keys `foundation` and `chronos2`. The parts added
afterwards (Timestral and its reference arms at 70 and 100% of capacity, the projection at 1-s
timing, and Chronos-2, whose test jobs `vast/c2_pick.py` writes) use the same job format: a list
of `[arm, street, demand, seed]`.

```sh
python analysis/campaign_b/stats_b.py <folder with the test runs> config/arms.json campaign_b.json
```

The `vast/` scripts give the order in which everything was run on the rented machine. They assume
its folders:
- code copies in `/workspace/RD2002-exp`, `/workspace/RD2002-fm`, `/workspace/RD2002-test` and
  `/workspace/t/c2`;
- output in `/workspace/out`;
- `/workspace/env.sh`, written by `setup_a.sh`.

Scripts that create, reach or stop the rented machine are not included.

## Known gaps

- **City network.** The city network (built from OpenStreetMap data) and the two models trained
  on it are not included. In `campaign.py`, the E4 stages `fm_controls_cpu`, `fm_primary` and
  `fm_secondary` include runs on the condition `city` and the arms `cityft` and `cityscratch`;
  these runs fail. `vast/setup_fm.sh` copies those two models and stops there.
  `generate_arterial_data.py` needs `city.build_city` only for a city network. Everything on the
  streets in `arterial/` and `arterial_variants/` works. The paper's results from the city network
  and from the earlier local-data study (site models and runs stored by an earlier version of the
  code) cannot be reproduced from this repository.
- **The `policy` controller.** This learned-policy controller and its module `policy.py` are not
  included. `network_sim.py` and `generalization_arterial.py` import it only when that controller
  is chosen; no experiment of the paper uses it.
- **Re-trained models.** Of the re-trained models, only `general_s0..4` are included. The other
  types (`single`, `notime`, `turns`, `turnsnoside`) are not; `vast/train_e5.sh` re-trains them.
  The turning-traffic types need `training_data/visu_arterial_turns.npz`, recorded on the turning
  layouts with
  `generate_arterial_data.py --network cloud_integration/arterial_variants/train2/h* --runs 240 --first-seed 9000 --turns --out cloud_integration/training_data/visu_arterial_turns.npz`.
  `heldout.py` and `realdata/predict.py` score these models when they exist.
- **Inputs of some campaign A analysis scripts.** These scripts take the location of their inputs
  from the command line or the environment: `check_independent.py <runs.jsonl>`;
  `STORED_RUNS` for `rq3_stats.py` and `stored_vs_new.py`; `E5_MODEL_LOGS` for `paper_numbers.py`.
  This is the only change against the versions that were run.
- **Output folders.** `make_tables.py`, `make_log.py`, `paper_numbers.py` and `make_tables_b.py`
  write into `manuscript/src/tables`, `manuscript_short/src/tables` and `raw_materials/`. Create
  these folders first, or set `TRIAL_OUT` for `make_tables_b.py`.
- **Figure inputs.** The figure scripts read result files under `analysis/campaign_b/results/`,
  which are not included.
- **References in docstrings.** Docstrings mention `experiments/CAMPAIGN_A.md`,
  `experiments/CAMPAIGN_B.md` and `PLAN.md`, the protocols and planning notes, which are not
  included.
- **Files changed after the test began.** The SHA-256 fingerprints of the test code, recorded
  before the first test run, match the files here except `campaign_b.py`, `shared_plans.py` and
  `standard.py`. Their differences are additions only: the `chronos2` and `projection1s` arms
  (`campaign_b.py`, `shared_plans.py`) and the `--cycles` and `--kinds` options of `standard.py`.

## Weights

| File | SHA-256 |
|---|---|
| `models/visu_arterial_general.pth` | `7f3db3985eca327c820c23b46fc17f3ed77951b6a8089b6cd35d374843cdd4be` |
| `results/campaign/models/general_s0.pth` | `f384b67878851be205c798c731c4d0555819aee062bbf4929c012c5e8c3d1580` |
| `results/campaign/models/general_s1.pth` | `2343776a59be8a516c471ef243555c89bf17e8ac76f88846c5674651dfea397c` |
| `results/campaign/models/general_s2.pth` | `10aba43c1d7349a6f296f0d8af48d082a9f88ad5dbdbd410776381458a0cd317` |
| `results/campaign/models/general_s3.pth` | `6924dc46d0073f446fb04e29539e15ef65a0fdb7e78b6a1748cc9a03716c262e` |
| `results/campaign/models/general_s4.pth` | `733907d0b7113782009dbd0bfe803ee758299f6d8a67a37478940a1efa368d13` |
| `results/campaign/ridge.npz` | `f98ca881d45b31d6d2f6e01ac3eed65e6a29b0830816fb1a1273ceb1213b3ba3` |

Paths are relative to `weights/cloud_integration/`. All were trained on simulated streets only.
Each checkpoint also stores its training settings and its own accuracy on held-out simulated
hours.

## Licence

MIT; see `LICENSE`. SUMO, Timestral, Chronos-2 and the CityArtery data have their own licences:
SUMO is under the Eclipse Public License 2.0, Chronos-2 under Apache 2.0, the CityArtery data
under CC BY 4.0, and Timestral's weights under a licence that withholds rights from companies
above a revenue threshold.
