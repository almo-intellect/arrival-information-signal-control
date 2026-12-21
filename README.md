# Arrival information and look-ahead traffic signal control: simulation code

Code of the simulation studies by Lauro Mota and Obiora Nnene on look-ahead (rolling-horizon) traffic
signal control. Every study is a SUMO 1.24 microsimulation; nothing here was tested on a real street.

- **The new paper** (working title): *What limits look-ahead signal control, the arrival information or
  the controller? A discovery and a confirmation study in microsimulation* (manuscript in preparation).
  It reports four studies in order: Study 1, Stage 0 and Stage 1 (discovery) and Stage 2 (confirmation,
  run after its protocol was frozen on 2026-12-18 at 22:10:05 UTC).
- **Study 1** was released here first (commit 28721d5) as the code of *Does adaptive signal control need
  a trained arrival forecaster? A closed-loop comparison of a travel-time projection, a compact
  transformer and a foundation model* (working title). In the new paper it is the first discovery
  study.

A look-ahead controller plans the next 20 to 60 seconds of green at each signal from its loop detectors
and, optionally, a forecast of the vehicles arriving in the next 60 s (12 bins of 5 s). Study 1 asks
how much of the controller's benefit comes from a trained forecaster. The new paper asks whether what
limits the controller is the arrival information it gets (from no forecast up to the true vehicle
positions and a rollout oracle) or the controller itself (its maximum green and settings, and three
other control policies).

## Contents

| Part | What it is | Where |
|---|---|---|
| Study 1 | campaign A (the controller before its correction) and campaign B (the corrected controller, the test of Study 1) on 7 streets | `cloud_integration/campaign.py`, `campaign_b.py` and the modules they use; `analysis/campaign_a/`, `analysis/campaign_b/` |
| Stage 0 | post hoc diagnosis of the maximum green (50, 70, 90 and 120 s) at 85-120% of capacity, and a re-analysis of Study 1's runs | `campaign_b.py` (arm part `/g<seconds>`), `standard.py`; `analysis/stage0/stage0a.py` |
| Stage 1 | discovery: policies P0-P4 and information from none to the rollout oracle, on Study 1's streets | `cloud_integration/campaign_c.py` and the `c_*.py` modules; `analysis/campaign_c/jobs_stage1.py`, `stats_c.py` |
| Stage 2 | confirmation on 16 new or changed networks, with the code frozen beforehand | the same code as frozen (the code rows of `FROZEN.txt` that a study uses), `cloud_integration/stage2_networks/`, `analysis/campaign_c/jobs_stage2.py`, `stats_c.py`, `vast/stage2_*.sh` |
| Deviation 1 | the fix of a double counting in the arms `truth` and `cv<p>`, and the repeat of their runs in Stage 2 and in the earlier studies | the four fixed files (see "Deviation 1"); `vast/rerun_chain.sh`, `vast/rerun2_chain.sh`; `analysis/campaign_c/dev1_*.py` |
| MH1 | exploratory runs of the oracle and the true positions, each at the other's tuned setting (matched settings) | `vast/mh1_chain.sh`, `vast/mh1_compare.py`; `analysis/campaign_c/mh1_analysis.py` |
| Weights | the compact transformer, five re-trained copies, the five transformers without their data link, the ridge model | `weights/` |

**Not included:**
- simulation results of any kind: per-run results, summaries, logs, tables of numbers, figure data;
- the experiment protocols and planning notes, the frozen Stage-2 protocol and its deviations file
  (`FROZEN.txt` holds their SHA-256);
- the manuscripts and their tables;
- inputs that the runs produced: Stage 1's chosen settings with their tuning scores (`settings.json`),
  the time-of-day designs, the job lists and the layout files of Stage 2, the repeats and MH1;
- the upload bundles of the rented machines and the scripts that create, reach or stop a rented
  machine (including the cost guard);
- training data (it can be regenerated, see below), the city network and the models trained on it,
  the real-traffic data and the foundation-model weights;
- the modules of the code folder that no study uses (recorded in the Stage-2 freeze; see "Known gaps").

The frozen protocols and the per-run results are held by the authors.

## Naming

- `visu`, `VISU` and `compact` all denote the compact transformer forecaster: the model in
  `src/model/architecture.py`, wrapped by `forecasters.VisuArterialForecaster` and trained by
  `train_visu_arterial.py`. The "general" model is this transformer trained on 48 random street
  layouts (`visu_arterial_general.pth`). In the new study, `nolink_s<k>` is the same transformer
  trained without the two inputs that need a data link to the upstream signal (`upstream_queue`,
  `upstream_green`), and `general_s<k>` its matched copy with the link (`k` = training seed).
- Information (the first part of an arm): `none`, `projection1s` (travel-time projection of upstream
  counts at 1-s timing), `shared` (the plans shared by the upstream signal), `compact`, `nolink`,
  `cv<p>` (connected vehicles, `p`% of them equipped), `truth` (true positions of the vehicles on the
  approach link, with the shared plans beyond it), `rollout` (the rollout oracle: exact arrivals given
  the plans the signals are carrying out, found by running a copy of the simulation ahead),
  `range<m>` and `clair` (isolated signals only: detection range `m` metres; a clairvoyant reference).
- Policies: **P0** is Study 1's controller (50-s maximum green, Study 1's settings); **P1** the same
  planner with a 70-s maximum green and settings re-chosen in Stage 1 (arm part `/g70`); **P2** the
  capacity-aware planner (`planners_cap.py`, `planner_cap.c`); **P3** self-control after Lämmer and
  Helbing (2008) (`c_selfcontrol.py`); **P4** schedule-driven control with queueing dynamics (option
  `Q`, `schedule_driven.py`).
- Stage-2 networks: **N-a** five new arterials (`na_*`), **N-p** the seven Study-1 streets with
  pedestrian crossings, push-button calls and an all-red (`np_*`), **N-i** four isolated signals
  (`ni_*`). The 12 N-a and N-p networks are the corridor networks.
- In campaign B the arm `truth` is the paper's "true positions" and `shared` its "shared plans".

## Layout

| Folder | What it holds |
|---|---|
| `cloud_integration/` | simulator, controllers, forecasters, runners, job lists, checks and tests; `planner.c`, `planner_cap.c`, `schic.c` |
| `cloud_integration/arterial/`, `arterial_variants/` | Study 1's reference street and test streets (`short`, `long`, `slow`, `fast`, `mixed`, `six`; `cross1` and `wide` for turning traffic) |
| `cloud_integration/stage2_networks/` | the 16 built Stage-2 networks, the calibration streets, `FINGERPRINTS.txt`, `ROUTES.txt` and the freeze record `FROZEN.txt` |
| `src/` | transformer architecture; SUMO signal actuator |
| `config/` | Study 1's test settings (no results); `standard_plans.json` is also a frozen Stage-2 input |
| `realdata/` | accuracy test on filmed traffic (CityArtery trajectories) |
| `vast/` | set-up, queue and chain scripts that ran on the rented Linux machines |
| `analysis/campaign_a/`, `campaign_b/` | Study 1's statistics, tests on invented data, tables |
| `analysis/stage0/` | Stage 0's re-analysis of Study 1's runs |
| `analysis/campaign_c/` | Stage 1 and Stage 2 job lists and statistics (frozen), tests on invented data, the analyses of deviation 1 and MH1 |
| `manuscript_short/figures/scripts/`, `manuscript_c/figures/scripts/` | figure scripts of the Study-1 paper and of the new paper (code only) |
| `weights/` | trained weights and ridge coefficients, in the folders where the code expects them |

Keep `cloud_integration/` and `src/` side by side: the scripts add the repository root and
`cloud_integration/` to `sys.path` themselves. Run everything from the repository root.

`.gitattributes` turns off every line-end conversion. Many files hold CRLF line ends, the networks LF;
the SHA-256 checks of the freeze record need every file byte for byte.

## Software

The runs used:
- Linux x86_64 (glibc 2.39) and Python 3.12.3;
- SUMO 1.24.0 from pip (`eclipse-sumo`, `libsumo`, `sumolib`, `traci`, all 1.24.0);
- numpy 2.4.3, scipy 1.18.1 and torch 2.11.0 (the CUDA 12.8 build, `2.11.0+cu128`);
- gcc: `planners.py`, `planners_cap.py` and `schedule_driven.py` compile `planner.c`, `planner_cap.c`
  and `schic.c` on first use, with `-O3 -march=native`;
- for Stages 1 and 2, the repeats and MH1, AMD Zen 3 processors (EPYC 7763, 7B13, 7713) with AVX2 and
  without AVX-512. The repeats and MH1 used the planners compiled on the Stage-2 machine (SHA-256
  below); their chains refuse another kind of processor and require stored runs to be reproduced bit
  for bit before any new run.
- For Study 1's foundation models, a graphics card with 16 GB; for training the transformers, any CUDA
  card.

These versions are pinned in `requirements.txt` (pandas and matplotlib are needed by the analysis,
real-traffic and figure scripts; their versions were not recorded).

```sh
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt     # on a machine without CUDA: torch==2.11.0 from PyPI instead
export SUMO_HOME=$(python -c "import sumo; print(sumo.SUMO_HOME)")
export LIBSUMO_AS_TRACI=1           # SUMO in-process, as in the chains of Stages 1-2, the repeats and MH1
```

`campaign.py --stage check` tests that libsumo gives the same waits as TraCI.

`vast/setup_stage1.sh` is the set-up used on the rented machines (image
`pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime`): the X11/GL libraries the SUMO binary needs, gcc, and
the pinned packages. Timestral and Chronos-2 (Study 1 only) are installed separately, under their own
licences:
- Timestral:
  `pip install "git+https://github.com/mistralai/timestral.git@a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff"`;
  weights at the revisions in `extra_forecasters.TIMESTRAL_REVISIONS`.
- Chronos-2: `pip install chronos-forecasting==3.0.0`, in a separate environment that also sees the
  system packages (`python -m venv --system-site-packages`).

Put the weights where the code reads them:

```sh
cp -r weights/cloud_integration/. cloud_integration/
```

This places `cloud_integration/models/visu_arterial_general.pth` (the compact transformer),
`cloud_integration/results/campaign/models/general_s0..4.pth` and `nolink_s0..4.pth` (re-trained
copies with and without the data link) and `cloud_integration/results/campaign/ridge.npz`.
`cloud_integration/results/campaign/` is also where every run is written; on the rented machines it
was a link to the machine's output folder.

## Study 1

Unchanged from the first release, except `campaign_b.py` (Stage 0's maximum green and the fix of
deviation 1, see below).

**Look-ahead controller.**
- Corrected version (campaign B, the controller of Study 1 and P0): `planners.py` with the C search
  `planner.c`. Its options are letters in the arm name: `a y d t c q s u v 1-9`, listed at the top of
  `campaign_b.py`. An arm's name is its full setting, e.g. `shared/h60/w0.5/aydt4`: forecast, horizon,
  forecast weight, options.
- Earlier version (campaign A): `lookahead.py`, run by `network_sim.py` as the controllers `optimizer`
  (no forecast), `visu` (compact transformer), `timestral` (any foundation model) and `teacher` (true
  positions).

**Forecasts.** `forecasters.py` (the compact transformer and the Timestral wrapper);
`extra_forecasters.py` (`projection`, `recent`, `balance`, `stock`, `ridge`, the oracles `oracle-*`
and `replay-*`, `make_timestral`); `shared_plans.py` (`dispersed`, `shared`, `sharedflat`,
`projection1s`); `chronos2_forecaster.py`; true positions are the arm `positions` in campaign A and
`truth` in campaign B; `fit_ridge.py` fits the ridge model.

**Training the transformer.** `generalization_arterial.py --stage build` writes the test streets and
the 48 random training layouts; `generate_arterial_data.py` records the training hours (240 h);
`train_visu_arterial.py` trains the model; `vast/train_e5.sh` re-trains each model type with five
seeds.

**Standard controllers.** Campaign B: fixed-time `fixed:`, coordinated actuated `coord:`, actuated
`act:` and max-pressure `mp:`, with their tuning on development seeds, in `standard.py`. Campaign A:
`fixed`, `greenwave`, `actuated` and `pressure` in `network_sim.py`; `maxpressure`,
`maxpressure_cars` and the plans `plan:<cycle>-<share>-<offsets>` in `campaign.py`.

**Schedule-driven control.** `schedule_driven.py` with `schic.c`; option `S`, and `Q` with queueing
dynamics (the version tested).

**Foundation models.** Timestral: arms `timestral-<size>`, package and weights pinned (see
`extra_forecasters.TIMESTRAL_REVISIONS` and `vast/setup_fm.sh`). Chronos-2: arm `chronos2`, package
`chronos-forecasting` 3.0.0, model revision pinned in `chronos2_forecaster.py`. In campaign B both run
in two-hour scenarios (`w55`, `w70`, `w85`, `w100`): the first hour runs the controller without a
forecast in every arm and gives the models their history; the second hour is measured. Accuracy on
held-out hours (campaign A): `heldout.py` and `compare_forecasters.py`.

**Campaign A** (`campaign.py`): stages `pilot`, `core`, `more`, `tune`, `tuned`, `simple`, `oracle`,
`standard`, `plans`, `best_plans`, `sensitivity` and `corrected`; `record` (recorded detector hours
for E1); `seeds_*` (E5, re-trained models); `fm_*` (E4, foundation model in the loop).
`python cloud_integration/campaign.py --list` shows the stages and their numbers of runs.

**Campaign B** (`campaign_b.py --file <name> --jobs <jobs.json> --workers <n>`, the test of Study 1):
job lists `dev_jobs*.py` (development grids), `tune_jobs.py`, `tune_fm_jobs.py` and `test_jobs.py`;
readers `dev_read*.py`, `tune_read.py`, `tune_fm_pick.py` (Timestral's setting), `vast/c2_pick.py`
(Chronos-2's setting and its test jobs) and `vast/read_runs.py`; checks `tests_planner.py`,
`tests_multi.py`, `tests_schic.py` (the C searches against reference solutions), `tests_warm.py`
(identical vehicles after the first hour in every arm), `measure_discharge.py` (queue discharge
measured in SUMO) and `look_inside.py` (a development view of the controller).

**Statistics.** `analysis/campaign_b/`: `stats_b.py`, tested by `test_stats_b.py` with `fake_runs.py`;
`make_tables_b.py` and `numbers_for_text.py`. `analysis/campaign_a/`: `stats.py` (campaign A),
`stats_seeds.py` (E5), `stats_fm.py` (E4), `stats_heldout.py` (E1), `rq3_stats.py`; tests on invented
data `test_stats.py`, `test_stats2.py`; independent re-computations `check_independent*.py`; tables
and derived numbers `make_tables.py`, `make_log.py`, `paper_numbers.py`; and analyses marked
exploratory in that paper.

**Streets, demand and measures.** Streets in `arterial/`, `arterial_variants/` and
`generalization_arterial.CONDITIONS` (loop faults `miss20`, `far_dead`; turning traffic). Demand:
`scenarios.py`; demand as a share of capacity (`x40` to `x100`, two-hour `w55` to `w100`) in
`campaign_b.capacity_plan`. Measures: `kpis.py`, `campaign.read_trips` and `campaign_b.trips_after`
(delay = time lost plus time waited to enter; time standing still = SUMO's waiting time).

**Real traffic.** `realdata/` scores the simulation-trained forecasters on CityArtery (S. Wang,
Mendeley Data, version 1, 2025, doi:10.17632/ftzzmh2cmt.1, CC BY 4.0). The data are not included;
`realdata/download.py` downloads the files named in the dataset's metadata and checks every file's
SHA-256.

**Running Study 1.**

```sh
# training data and models (optional when the weights are used)
python cloud_integration/generalization_arterial.py --stage build
python cloud_integration/generate_arterial_data.py
python cloud_integration/train_visu_arterial.py --device cuda
python cloud_integration/fit_ridge.py

# campaign B: tuning grid of the look-ahead controller (development seeds 101-103)
python cloud_integration/tune_jobs.py tune_jobs.json
python cloud_integration/campaign_b.py --file tune --jobs tune_jobs.json --workers 60

# campaign B: standard controllers (writes standard_best.json), then the widened searches
python cloud_integration/standard.py --workers 60
python cloud_integration/standard.py --workers 24 --file standard_short --cycles 30 35 45 --kinds fixed coord --loads x40 x55 x70
python cloud_integration/standard.py --workers 44 --file standard_min --cycles 26 28 --kinds fixed coord --loads x40 x55 x70 \
    --streets base short long slow mixed six

# checks
python cloud_integration/tests_planner.py && python cloud_integration/tests_multi.py && python cloud_integration/tests_schic.py

# the test of campaign B (seeds 201-220)
python cloud_integration/test_jobs.py config/arms.json config/standard_plans.json jobs/
python cloud_integration/campaign_b.py --file main --jobs jobs/test_main.json --workers 60   # likewise seeds, cases, original, schedule, standard_test
python analysis/campaign_b/stats_b.py <folder with the test runs> config/arms.json campaign_b.json

# campaign A
python cloud_integration/campaign.py --stage check --workers 6
python cloud_integration/campaign.py --stage pilot core more tune tuned simple oracle standard plans best_plans sensitivity --workers 60
```

Cycles of 26 and 28 s were not searched on the 70 km/h street (`fast`). For each street, demand level
and kind of plan, the setting with the lowest delay over the three searches is the one used in the
test (`config/standard_plans.json`); `config/standard_plans_first_search.json` holds the choices of
the search fixed before the test. `test_jobs.py` builds only the foundation-model part when
`arms.json` names a foundation model; for the other parts use a copy of `config/arms.json` without
the keys `foundation` and `chronos2`. The parts added afterwards (Timestral and its reference arms at
70 and 100%, the projection at 1-s timing, Chronos-2, whose test jobs `vast/c2_pick.py` writes) use
the same job format: a list of `[arm, street, demand, seed]`.

## Stage 0

Stage 0 ran `campaign_b.py` on the four tuning streets (`base`, `long`, `slow`, `fast`) at 85, 100,
110 and 120% of capacity, development seeds 101-103, with four arms at P0's settings
(`config/arms.json`: `none`, `shared`, `compact`, `truth`) and a maximum green of 50, 70, 90 or 120 s,
beside fixed-time and coordinated plans tuned for the known demand. The maximum green is the arm part
`/g<seconds>`, which sets it for the planner and the signal actuator alike (default 50 s). The job
lists are lists of `[arm, street, scenario, seed]` as in Study 1; the commands take this form:

```sh
# jobs: [["none/h25/w1/aydt2/g70", "base", "x110", 101], ["fixed:70-0.69-0.5", "base", "x110", 101], ...]
python cloud_integration/campaign_b.py --file s0_grid --jobs s0_grid_jobs.json --workers 56
# plans at 110 and 120% tuned as in campaign B, with cycles of 40 to 150 s (development seeds)
python cloud_integration/standard.py --workers 56 --file s0_standard --kinds fixed coord --loads x110 x120 \
    --streets base long slow fast --cycles 40 50 60 70 80 90 100 120 150
```

`analysis/stage0/stage0a.py` re-analyses Study 1's stored test runs in seconds per vehicle (post hoc):
`RUN_RESULTS=<results folder> python analysis/stage0/stage0a.py > stage0a_out.md`.

## Stage 1 (discovery)

Runner: `cloud_integration/campaign_c.py`. It imports campaign B and subclasses its run class; for
campaign B's arms the decision code that runs is campaign B's own. Its docstring gives the arm grammar:
`<info>/h<H>/w<w>/<options>[/g<G>]` with campaign B's option letters plus P2's terms (`L<w>`, `K<w>`,
`E<W>`, `B`) and P3's (`X<T>`, `M<T_max>`); standard control `fixed:`, `coord:`, `act:`, `mp:`,
`mpx:` and the time-of-day plans `tod-fixed:` and `tod-coord:`. Stage 1 uses explicit-vehicle
scenarios `x<p>e`: every arm of a seed gets exactly the same vehicles.

| Module | What it does |
|---|---|
| `c_routes.py` | explicit-vehicle route files, seeded, the same demand as campaign B's flows; Stage 2 adds a day factor U(0.9, 1.1) (`x<p>ed`) |
| `c_oracle.py` | the rollout oracle |
| `c_connected.py` | connected vehicles (`cv<p>`) |
| `planners_cap.py`, `planner_cap.c` | P2, the capacity-aware planner |
| `c_selfcontrol.py` | P3, self-control |
| `c_tod.py` | time-of-day plans designed without knowing the day's demand, the cross-level test of known-demand plans, a re-check of max-pressure (`mpx:`) |
| `c_trajectories.py` | vehicle trajectories and signal states of a few runs, for the time-space figure only |
| `c_tests_info.py`, `tests_campaign_c.py`, `tests_planner_cap.py`, `tests_selfcontrol.py`, `tests_c_tod.py`, `tests_policies_sumo.py`, `stage1_gates.py`, `run_stage1_tests.sh` | tests and the machine gates A-C |

`vast/stage1_chain.sh` gives the order in which Stage 1 ran:

```sh
bash cloud_integration/run_stage1_tests.sh --workers 16      # gates A-C; trains the five no-link models when a GPU is present
python analysis/campaign_c/jobs_stage1.py tune <jobs>                                   # tuning, round 1 (seeds 101-103, 4 streets)
python cloud_integration/campaign_c.py --file tune_stage1_r1 --jobs <jobs>/tune_stage1_r1.json --workers 56
python analysis/campaign_c/jobs_stage1.py pick settings_r1.json <tuning results ...>     # the Study-1 tuning rule
python analysis/campaign_c/jobs_stage1.py tune <jobs> settings_r1.json                  # round 2: P2's terms
python analysis/campaign_c/jobs_stage1.py pick settings.json <tuning results ...>
python analysis/campaign_c/jobs_stage1.py test <jobs> settings.json                     # test seeds 401-410, 7 streets, 40-100%
python cloud_integration/campaign_c.py --file test_p1 --jobs <jobs>/test_p1.json --workers 56   # one file after the other
python cloud_integration/c_tod.py tune --workers 56                                     # time-of-day design (seeds 101-105)
python analysis/campaign_c/jobs_stage1.py standard <jobs> --plans config/standard_plans.json --best <tod_design_best.json>
python analysis/campaign_c/stats_c.py stage1 <runs folder> <jobs>/layout_stage1.json stage1_stats.json
```

Files whose name contains `oracle` hold only rollout-oracle arms; `campaign_c.py` runs them with a
fresh worker per run. The no-link models were trained in gate C by `train_visu_arterial.py --seed <k>`
with `--features arrivals,far,zone_cars,zone_queue,green,travel_time` on the general training data.
Gate B2 (`stage1_gates.py`) compares against stored runs (`stage1_identity_refs.json`, not included).

## Stage 2 (confirmation)

The code of Stage 2 is the code frozen on 2026-12-18 at 22:10:05 UTC: the 102 code rows and the model
rows of `cloud_integration/stage2_networks/FROZEN.txt`. Of the 102 code rows, 23 are modules that no
study runs or imports (see "Known gaps"); they are recorded in `FROZEN.txt` only. The other 79 are here
with that SHA-256, except the four files fixed in deviation 1 (see below). `FROZEN.txt` also records
the SHA-256 of the protocol (`CAMPAIGN_C.md`), of its deviations file (the first 714 bytes) and of
`FINGERPRINTS.txt`.

**Networks.** `cloud_integration/stage2_networks/` holds the 16 networks as built on the Stage-2
machine by `c_networks.py --build all` (netconvert, detectors, signal programmes, `network.json`,
`stage2.json`, and on N-p the person files), and the calibration streets, which only the machine tests
and the discharge measurement use: 369 fingerprinted files and the freeze record, 26 MB, of which
about 23 MB are the person files of the N-p streets, `np_*/persons/persons_<seed>.rou.xml` (seeds
101-105 and 301-320; written by `c_pedestrians.write_persons`, seeded by the network and the seed).
`FINGERPRINTS.txt` lists the SHA-256 and size of every file; check them with

```sh
python cloud_integration/c_networks.py --verify      # "fingerprints match"
```

Do not run `--build`, `--persons`, `--fingerprints`, `--routes` or `--freeze` on this copy: they
rewrite the frozen files.

**Vehicle route files are not stored** (all of them would take about 1 GB). Each run writes its own
into a temporary folder: `campaign_c.routes_c` calls `c_routes.routes_for(condition, scenario,
network, folder, seed)`, which writes campaign B's flow file for the demand level and expands every
flow into explicit vehicles, one numpy generator per flow piece seeded by (seed, network, turn share,
level, flow); Stage 2 divides the gaps by a day factor from U(0.9, 1.1) drawn per (seed, network, level).
The file depends only on (network, scenario, seed), never on the arm (`python
cloud_integration/c_routes.py --write <street> <scenario> <seed> <out.rou.xml>` writes one for a
Study-1 street). `stage2_networks/ROUTES.txt` holds the SHA-256 of all 1,600 Stage-2 route files
(16 networks x 5 levels `x40ed`..`x100ed` x seeds 301-320); in confirm mode the runner refuses a run
whose route file differs. To regenerate and check them without touching `ROUTES.txt` (this also
installs the discharge measured on the calibration streets, as the runs do):

```sh
python -c "import sys; sys.path[:0] = ['cloud_integration']; import c_networks as cn; \
cn.route_manifest(cn.stage2_names(), ['x40ed', 'x55ed', 'x70ed', 'x85ed', 'x100ed'], range(301, 321), out='routes_check.txt')"
```

and compare `routes_check.txt` with `ROUTES.txt`. Write route files on Linux: on Windows Python writes
them with CRLF line ends and their SHA-256 differ.

**Running Stage 2.** The runner guards the confirmation: seeds 301-320 and the Stage-2 networks run only
with `--stage 2 --purpose confirm`, and confirm mode first checks the fingerprints and that the
protocol file it is given has the SHA-256 recorded in `FROZEN.txt` (`c_networks.check_frozen`); it
also reads values from the protocol's values block. `jobs_stage2.py confirm` needs the protocol as
well, Stage 1's `settings.json` with the SHA-256 written in that block, and the time-of-day design of
Stage 2. **The protocol and these inputs are held by the authors**, so Stage 2's confirmation runs
cannot be started from this repository alone; `--purpose pilot` runs write run times only.
`vast/stage2_prep.sh` and `vast/stage2_chain.sh` (both frozen) give the order:

```sh
# before the freeze: build, discharge, fingerprints, machine test, timing pilot (vast/stage2_prep.sh)
python cloud_integration/tests_stage2_networks.py --local          # pure Python, any computer
python cloud_integration/tests_stage2_networks.py --machine        # SUMO: loads every network for 60 s
# after the freeze (vast/stage2_chain.sh run)
python cloud_integration/campaign_c.py --tod-design --streets <networks> --workers 56 --stage 2 --purpose confirm --campaign-c <CAMPAIGN_C.md>
python analysis/campaign_c/jobs_stage2.py confirm <jobs> --settings <settings.json> --campaign-c <CAMPAIGN_C.md> --tod-best <tod_design_stage2_best.json>
python cloud_integration/campaign_c.py --file stage2_primary --jobs <jobs>/stage2_primary.json --workers 56 --stage 2 --purpose confirm --campaign-c <CAMPAIGN_C.md>
#   likewise stage2_secondary, stage2_standard, stage2_tod, stage2_isolated, then the oracle files
python analysis/campaign_c/stats_c.py stage2 <folder with the six result files> <jobs>/layout_stage2.json stage2_stats.json
```

`analysis/campaign_c/test_stats_c.py [--quick]` tests `stats_c.py` on invented data with known answers
(`fake_runs_c.py`); it needs numpy and scipy.

## Deviation 1: the fix of the arms `truth` and `cv<p>`

After the Stage-2 analysis, an independent check found that true positions (`truth`, option `p`) and
connected vehicles (`cv<p>`) counted some vehicles twice. The arm counted every vehicle on the approach
link from its position and added the shared-plans forecast of entries into the stop-line zone from
second max(lag - age, 0) on (lag: the travel time from the far loop to the zone; age: the forecast's
age), although the forecast had already been cut to begin now. The vehicles that reach the zone
between that second and the link's travel time were counted by both sources. The fix starts the
forecast at the link's travel time, `int(round((link length - zone length) / speed))` from now; for
`cv<p>` the forecast before that time keeps the weight (1 - share). No other arm runs the changed
lines.

| File | Frozen SHA-256 | Fixed SHA-256 (in this repository) |
|---|---|---|
| `cloud_integration/campaign_b.py` (`RunB._decide`) | `469581d6e0a5739befb90779df2f895ff6c21ad68d5bac1b22efd924f9073fe6` | `532820a2f84a1d73ad05cc10c6670f7ebe31149ad7961dafc66d591d775e5d77` |
| `cloud_integration/campaign_c.py` (its copy in `RunC._decide`) | `9c7b129794f740f838ee16f7659bd372605eec198b574db023eec99175a74597` | `485fb03489d29526ce75918e381b57606bb3b016fa071553d2b2df704bb3b983` |
| `cloud_integration/c_connected.py` (`profile`, `link_seconds`) | `0b796ea1ded892b2770e710d3b32af7508cd56817414e7baabfb0c0a6131f9b7` | `cef82f965fa63ec06cc3838812e8855dfd86767d283842f69030196e4bae7658` |
| `cloud_integration/c_tests_info.py` (tests of the fix) | `fe13c32b9a262637908a97854e931efc62264d3431e412b78ef058ab9e8efb32` | `1e7769c34f833f8bfcfae5c73957a2d31456b380e8484cab35578943b35a9880` |

The first release (commit 28721d5) holds the faulty line in `campaign_b.py`; this version holds the
fix. To run the frozen code itself, take these four files at their frozen versions (the SHA-256 above).

The affected runs were repeated with the same seeds and settings on new rented machines:
- Stage 2: the 3,600 runs of `truth` and `cv<p>` (`vast/rerun_chain.sh`, `vast/rerun_compare.py`);
- Stage 1's 4,720 runs (2,800 test, 1,920 tuning, as a check of the tuning), Stage 0's 192 and
  Study 1's 1,000 (700 test, 120 special cases, 180 tuning), and the seven runs of the time-space
  figure (`vast/rerun2_chain.sh`, `vast/rerun2_compare.py`).

Each chain checks the machine (versions, processor, the compiled planners), the fingerprints and every
frozen row; then runs gate jobs with the frozen code that must reproduce stored runs exactly (compared
through SHA-256 digests of the stored rows, so no stored result goes to the machine); copies the four
fixed files in and checks them; runs the tests; runs gate jobs of untouched arms with the fixed code;
and only then the repeat. The chains expect the upload bundle's folders (`rerun1/`, `rerun2/`, `fix1/`,
`experiments/`), which are held by the authors.

Analyses (`dev1_earlier.py` and `dev1_tuning_check.py` read the stored runs from `$RUN_RESULTS`, see
"Known gaps"):

```sh
python analysis/campaign_c/dev1_input.py <original analysis_input> <stage2_rerun1.jsonl> <rerun job list> <output folder>
python analysis/campaign_c/stats_c.py stage2 <output folder> <output folder>/layout_stage2.json stage2_stats_dev1.json
python analysis/campaign_c/dev1_compare.py <original analysis_input> <stage2_rerun1.jsonl> stage2_stats.json stage2_stats_dev1.json dev1_compare.json
python analysis/campaign_c/dev1_earlier.py swap-s1|swap-b|swap-tune|checks|stage0|identity ...   # the earlier studies; see its docstring
python analysis/campaign_c/dev1_tuning_check.py <swapped tuning folder> tuning_check_dev1.json
```

## MH1: matched-setting runs (exploratory)

In Stage 2 the oracle and true positions ran different tuned settings (the oracle a 60-s horizon with
up to 4 changes of light, true positions 40 s with up to 3). MH1 ran each at the other's setting, under
P1, on the 12 corridor networks at 40, 55 and 70% of capacity, seeds 301-310: `truth/h60/w1/aydt4/g70`
and `rollout/h40/w1/aydt3/g70`, 360 runs each, with the code of deviation 1. Stored runs give the
other two cells of the 2 x 2 on the same seeds and vehicles: the oracle's Stage-2 runs and the true
positions' runs repeated in deviation 1. The runs are exploratory and change nothing of the
confirmation; the analysis was written before they ran.

```sh
# on the machine: checks, the fix, tests, a gate of 12 stored runs, then the 720 runs (vast/mh1_chain.sh, vast/mh1_compare.py)
python analysis/campaign_c/mh1_analysis.py <folder with mh1_truth.jsonl and mh1_oracle.jsonl> mh1_matched_horizon.json
python analysis/campaign_c/mh1_analysis.py --selftest <new scratch folder>     # stand-ins built from the stored runs
```

Contrast d (the oracle minus true positions as run in Stage 2) must reproduce the Stage-2 value, which
`mh1_analysis.py` reads from the analysis of deviation 1, `analysis/campaign_c/results/stage2_stats_dev1.json`
(not included).

## Figures

`manuscript_c/figures/scripts/` holds the new paper's figure scripts (`style.py` first):
`fig_networks.py` draws the Stage-2 networks from `stage2_networks/` and runs from this repository;
`fig_c_h_by_network.py`, `fig_c_info_policy.py`, `fig_c_isolated_range.py` and
`fig_c_study1_seconds.py` read analysis results (`analysis/campaign_c/results/`,
`analysis/campaign_b/results/`, `analysis/stage0/stage0a_out.md`), per-run results and the
manuscript's tables, none of which are included. `TRIAL_OUT=<folder>` writes the images elsewhere.

## Known gaps

- **Stage-2 confirmation runs need the frozen protocol** and the inputs listed under "Running Stage 2",
  held by the authors.
- **Training data.** The general training data (`training_data/visu_arterial_general.npz`, a model row of
  `FROZEN.txt`, SHA-256 `62035b2ce3761a3fad1a469e58cd10150b9f35cb8eddb856adabd5fd3353cfc5`) is not
  included; `generate_arterial_data.py` records it. It is needed only to train models, and by the chains'
  row checks.
- **Result locations.** Scripts that read stored per-run results take their folder from the
  environment: `RUN_RESULTS` (laid out as the authors' results folder, default `vast_results`) for
  `analysis/stage0/stage0a.py`, `analysis/campaign_c/dev1_earlier.py`, `dev1_tuning_check.py`,
  `mh1_analysis.py` and `manuscript_c/figures/scripts/fig_c_study1_seconds.py`; `STORED_RUNS` for
  `rq3_stats.py` and `stored_vs_new.py`; `E5_MODEL_LOGS` for `paper_numbers.py`;
  `check_independent.py <runs.jsonl>`. In these scripts and in `fig_c_isolated_range.py` and
  `fig_networks.py`, workstation paths were replaced by these settings or by repository-relative paths.
  Besides that, `mh1_analysis.py` reads the Stage-2 value of its contrast d from
  `analysis/campaign_c/results/stage2_stats_dev1.json` instead of holding it, `fig_c_h_by_network.py`
  takes the value in one note from its data, and a comment of `vast/setup_stage1.sh` and one of
  `vast/stage1_chain.sh` were shortened. These are the only changes against the versions that ran.
- **Output folders.** `make_tables.py`, `make_log.py`, `paper_numbers.py` and `make_tables_b.py` write
  into `manuscript/src/tables`, `manuscript_short/src/tables` and `raw_materials/`. Create these folders
  first, or set `TRIAL_OUT` for `make_tables_b.py`.
- **City network.** The city network (built from OpenStreetMap data) and the two models trained on it
  are not included. Campaign A's E4 stages `fm_controls_cpu`, `fm_primary` and `fm_secondary` include
  runs on the condition `city` and the arms `cityft` and `cityscratch`, which fail. Everything on the
  streets in `arterial/`, `arterial_variants/` and `stage2_networks/` works.
- **Modules no study uses.** The freeze recorded every file of the code folder. Its 23 code rows that no
  study of either paper runs or imports are not included, as in the first release; `FROZEN.txt` keeps
  their SHA-256. They are the learned-policy controller (`policy.py`, `generate_policy_data.py`,
  `train_policy.py`; `network_sim.py` and `generalization_arterial.py` import `policy.py` only when that
  controller is chosen), demonstration and dashboard modules (`dashboard.py`, `arterial_dashboard.py`,
  `arterial_demo.py`, `arterial_overlays.py`, `sumo_overlays.py`, `local_sumo_client.py`,
  `compare_controllers.py`, `compare_arterial.py`, `tune_arterial.py`, `tune_controller.py`), the earlier
  intersection forecaster (`generate_training_data.py`, `train_visu_intersection.py`), the freeway
  forecaster (`pems_forecaster.py`, `forecast_replay.py`) and `src/model/feature_processor.py`,
  `src/model/model_loader.py`, `src/sumo/connection.py`, `src/sumo/data_collector.py`,
  `src/utils/__init__.py`, `src/utils/logger.py` (all in `cloud_integration/` unless a path is given).
  The chains' row checks (`rows_ok` in `vast/*_chain.sh`) report them missing, as they do the training
  data.
- **Re-trained models.** Of campaign A's re-trained models, only `general_s0..4` are included; the types
  `single`, `notime`, `turns` and `turnsnoside` are not (`vast/train_e5.sh` re-trains them).
- **References in docstrings.** Docstrings cite the protocols, planning and design notes
  (`experiments/*.md`, `PLAN.md`, `PLAN_GOOD_PAPER.md`, `cloud_integration/c_nolink.md`,
  `realdata/PROTOCOL.md`), build and review records (e.g. `b1_oracle.md`, `b2_policies.md`), the
  manuscripts' tables and numbers files and the authors' results folders, none of which are included.
- **Rented-machine scripts.** The `vast/` scripts assume the machine's folders: code copies in
  `/workspace/RD2002-exp` and, for Study 1, `/workspace/RD2002-fm`, `/workspace/RD2002-test` and
  `/workspace/t/c2`; Chronos-2's environment in `/workspace/chronosenv`; output in `/workspace/out` and
  `/workspace/logs`; `/workspace/env.sh`, written by `setup_a.sh` or `setup_stage1.sh`. They also assume
  a cost guard that stopped the machine when it fell idle; the guard and the scripts that create, reach
  or stop a machine are not included.
- **Files changed after Study 1's test began.** `campaign_b.py`, `shared_plans.py` and `standard.py`
  differ from the fingerprints recorded before Study 1's first test run. The differences in
  `shared_plans.py` and `standard.py`, and in `campaign_b.py` before deviation 1, are additions only: the
  `chronos2` and `projection1s` arms, the `--cycles` and `--kinds` options, Stage 0's `/g<seconds>` and
  the result fields `green_max` and `green_mean`. Deviation 1 then changed the arm `truth` in
  `campaign_b.py`.

## Fingerprints

Weights (paths relative to `weights/cloud_integration/`; all trained on simulated streets only; each
checkpoint also stores its training settings and its own accuracy on held-out simulated hours):

| File | SHA-256 |
|---|---|
| `models/visu_arterial_general.pth` | `7f3db3985eca327c820c23b46fc17f3ed77951b6a8089b6cd35d374843cdd4be` |
| `results/campaign/models/general_s0.pth` | `f384b67878851be205c798c731c4d0555819aee062bbf4929c012c5e8c3d1580` |
| `results/campaign/models/general_s1.pth` | `2343776a59be8a516c471ef243555c89bf17e8ac76f88846c5674651dfea397c` |
| `results/campaign/models/general_s2.pth` | `10aba43c1d7349a6f296f0d8af48d082a9f88ad5dbdbd410776381458a0cd317` |
| `results/campaign/models/general_s3.pth` | `6924dc46d0073f446fb04e29539e15ef65a0fdb7e78b6a1748cc9a03716c262e` |
| `results/campaign/models/general_s4.pth` | `733907d0b7113782009dbd0bfe803ee758299f6d8a67a37478940a1efa368d13` |
| `results/campaign/models/nolink_s0.pth` | `9bf16aa97908ee323dba2989c4429610906db2178480c063e55101b20b190a32` |
| `results/campaign/models/nolink_s1.pth` | `9fd74aca5735d8ba78fd350dc385acde0cb4fb118b98c37a4e6a5f2fe887d7ce` |
| `results/campaign/models/nolink_s2.pth` | `d8e547461a90953a1d8de5312a765d6e8e9324877b776c8114a9b0056a04cd94` |
| `results/campaign/models/nolink_s3.pth` | `771d38641494ca92fbb245a42767a55b2109f0d0142274efbf81872af2200ae7` |
| `results/campaign/models/nolink_s4.pth` | `69771e7c4d647fa575fef84cfec9bc96c941bcb44e2a200c290d72907279a481` |
| `results/campaign/ridge.npz` | `f98ca881d45b31d6d2f6e01ac3eed65e6a29b0830816fb1a1273ceb1213b3ba3` |

The weights other than `ridge.npz` are model rows of the Stage-2 freeze record.

Compiled planners of the Stage-2 machine (AMD EPYC 7763), used again by the repeats and MH1 (not
included; the file name carries the first 12 characters of the source's SHA-256):

| File | SHA-256 |
|---|---|
| `planner_e3f3cc8752e1.so` | `8edf548c366439761aed747bb63f9ff6b96afddba2c7b14569ff3804d1c98d31` |
| `planner_cap_122867463cca.so` | `dda15857524a73af7b8f0b0ac9ba2f5a9eee13f29ce63d8851d68d8f9cd93f17` |
| `schic_effcb10aed99.so` | `6f4bd7d6a1cf0309729c0f5c50b9ea0c949ff625444786f9a394655bf21b0c0f` |

## Licence

MIT; see `LICENSE`. SUMO, Timestral, Chronos-2 and the CityArtery data have their own licences: SUMO is
under the Eclipse Public License 2.0, Chronos-2 under Apache 2.0, the CityArtery data under CC BY 4.0,
and Timestral's weights under a licence that withholds rights from companies above a revenue threshold.
