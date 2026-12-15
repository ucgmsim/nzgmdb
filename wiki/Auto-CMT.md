# Auto CMT

`nzgmdb/scripts/run_auto_cmt.py` (CLI) with `nzgmdb/real_time/cmt/` (logic) runs an automated 1-D centroid moment tensor (CMT) inversion for one event. It first relocates the event with NonLinLoc in the 3-D NZ velocity model, then runs one BayesISOLA inversion from the relocated start (the "baseline") and lets BayesISOLA's automatic pruning try removing or adding stations. The inversion comes from the [`cmt_solutions`](https://github.com/ucgmsim/cmt_solutions) package (`auto_cmt.relocate_event` and `auto_cmt.run_event`). Relocation setup (NonLinLoc build, SFile) is described on the cmt_solutions [Auto relocation](https://github.com/ucgmsim/cmt_solutions/wiki/Auto-relocation) page.

The real-time pipeline (`real_time_eq_runs.py`) launches it in the background once an event is finalised in SeismicNow, and posts the result to the event's Slack thread. You can also run it by hand for any past event NZGMDB has processed.

## Workflow

1. **Relocation** (`auto_cmt.relocate_event`)
   - Uses NZGMDB's own PhaseNet picks from `flatfiles/phase_arrival_table.csv`, so PhaseNet does not run again. It keeps ground-level broadband records only (HH, then BH; one per station) and picks with score ≥ 0.30 (P) and ≥ 0.20 (S).
   - Screens the picks against iasp91 (max residual 5 s for P, 8 s for S), then locates with NonLinLoc (EDT_OT_WT) in travel-time grids built from the NZCVM SFile.
   - Writes `relocation/relocated_event.csv`. If it fails, the catalogue location is kept.
2. **Using the relocation** (`auto_cmt.relocation.apply_relocation`)
   - The epicentre is used when at least 4 stations located it and the 95% horizontal ellipse is ≤ 60 km.
   - The depth is used when its 95% interval is ≤ 10 km and it is ≥ 3 km. The decision is in `relocation_decision.csv`.
   - The centroid depth search is ± max(2 × depth95, 10 km) around the relocated depth, or 0.3–3 × the catalogue depth when the depth is not used.
3. **Baseline** (BayesISOLA `run_auto_cmt`)
   - Waveform QC removes clipped, gappy and flatlined stations, and mouse detection removes glitched components.
   - Azimuth control keeps at most 3 stations per sector (min 2 sectors). The rest become reserves with Green's functions computed.
   - A collective station jackknife checks whether the mechanism is stable (`consensus`, `ambiguous`, …).
4. **Pruning** (`BayesISOLA.cmt_prune.auto_prune`, VR target 0.70)
   - Tries removing stations that disagree with the consensus and adding reserves, as trials in `baseline/candidate_C#/`.
   - A trial is kept only if it improves the solution. The decision is in `baseline/pruning_decision.csv`.
5. The selected solution is written to `cmt_solution.csv`, and every run (baseline and trials) to `cmt_selection.csv`.

### Inversion settings

The settings are in `auto_cmt.run_event.CMT_SETTINGS`:

| Setting | Value |
|---|---|
| Frequency band | 0.04–0.08 Hz for M < 5, 0.02–0.05 Hz for M ≥ 5 |
| Location / time uncertainty | 6.0 km / 4.0 s |
| Grid step | 1 km horizontal and vertical, adaptive grid |
| Waveform QC | clipping (ClipNet 0.5), gaps, flatline, mouse detection |
| Azimuth control | max 3 stations per sector, min 2 sectors, min 4 stations |
| Jackknife | collective, consensus at 2/3 of stations within 20° Kagan |
| Inversion | deviatoric, noise covariance with cross-covariance |

## Usage

```bash
# Event already processed by NZGMDB (phase arrival table, StationXML and miniSEED in event_dir)
python -m nzgmdb.scripts.run_auto_cmt run-cmt-pipeline 2026p889813 /path/event_dir/cmt_1d \
    --event-csv /path/event_dir/flatfiles/earthquake_source_table.csv

# Just-happened event: use GeoNet's near-real-time FDSN service
python -m nzgmdb.scripts.run_auto_cmt run-cmt-pipeline <event_id> <event_dir>/cmt_1d --event-csv <csv> --real-time

# Without relocation (catalogue start)
python -m nzgmdb.scripts.run_auto_cmt run-cmt-pipeline <event_id> <event_dir>/cmt_1d --no-relocate
```

| Option | Default | Description |
|---|---|---|
| `--event-csv` | built from GeoNet | Event CSV (`evid, datetime, lat, lon, depth, mag`) |
| `--event-dir` | parent of the output folder | NZGMDB event folder with the picks, StationXML and miniSEED for the relocation |
| `--relocate` / `--no-relocate` | on | Relocate with NonLinLoc first |
| `--model-sfile` | `$RELOCATION_SFILE` | 3-D velocity model SFile for the relocation |
| `--nll-bin` | `$NLL_BIN`, else `PATH` | NonLinLoc `Grid2Time`/`NLLoc` folder |
| `--profile` | off (on for real-time launches) | Write a cProfile dump of the relocation and CMT to `cmt_profile.prof` |
| `--real-time` | off | Use GeoNet's near-real-time FDSN service |
| `--threads` | 16 | Axitra/inversion processes |
| `--nz-3dvm-path` | bundled `nz3dvm_2p3.csv` | 3-D NZ velocity model for the 1-D station models |
| `--skip-cleanup` | off | Keep all run files, for debugging |
| `--slack-thread-ts` | none | Slack thread of the event to reply into after the relocation and the solution. No Slack messages without it |
| `--slack-summary` | empty | Event summary shown in the Slack thread's parent message |
| `--update-seismic-now` | off | Ask SeismicNow to apply the new CMT solution once the pipeline has finished |

The relocation reads its SFile and NonLinLoc folder from environment variables, so the real-time service (and any manual run) needs:

```bash
export RELOCATION_SFILE=/scratch/SeismicNow/code/obs/reloc/nz_gmdb_1km_300km_ep_q.sfile  # Hypocentre
export NLL_BIN=/scratch/SeismicNow/code/obs/reloc/NonLinLoc/bin  # optional if Grid2Time/NLLoc are on PATH
```

Without `RELOCATION_SFILE` (or `--model-sfile`) the pipeline stops with an error naming the variable; use `--no-relocate` to run from the catalogue hypocentre.

Slack messages need the `SLACK_BOT_TOKEN` and `SLACK_CHANNEL` environment variables. Without them, Slack calls are logged as failures and skipped, and the pipeline carries on.

BayesISOLA needs numpy < 2.5 (`np.linalg.eig` returns complex values from 2.5), so NZGMDB pins `numpy==2.4.6` until that is fixed (ucgmsim/cmt_solutions#29).

## Outputs

```
cmt_1d/
├── event.csv                # event row used
├── relocation/
│   ├── relocated_event.csv  # relocated hypocentre, 95% intervals, quality
│   ├── stations.csv, skipped_records.csv
│   ├── picks/               # pick candidates, screening and selected picks
│   ├── network/             # NonLinLoc run: arrival residuals, scatter, hyp files
│   └── figures/             # location map, sections, residuals
├── relocation_decision.csv  # whether the relocated epicentre / depth were used, and why
├── baseline/                # BayesISOLA baseline run (cleaned)
│   ├── metadata/            # station_selection.csv (QC, azimuth sectors, reserves), mouse_qc.csv
│   ├── results/             # solution, station_df, jackknife tables, timings
│   ├── pruning_decision.csv, pruning_trials.csv
│   └── candidate_C#/        # pruning trials (cleaned)
├── cmt_selection.csv        # baseline and trials: VR, Mw, depth, stability, removed/added stations, selected
├── cmt_solution.csv         # the selected solution
├── timings.csv              # pipeline steps, baseline / pruning split, the baseline's BayesISOLA stages
├── cmt_profile.prof         # cProfile dump with --profile (real-time launches)
└── cmt_1d_run.log           # pipeline log (real-time launches only)
```

## Timing

`cmt_1d/timings.csv` combines:

- **`run = pipeline` rows:** event CSV, relocation, velocity grid, CMT (baseline and pruning) and the total.
- **`run = cmt` rows:** the CMT split into the baseline run and the pruning trials (also `baseline_s` / `prune_s` in `cmt_selection.csv`).
- **`run = baseline` rows:** BayesISOLA stage timings from `cmt_solutions` (download, Green's functions, MT inversion, jackknife, plots, …).

For real-time events the Slack completion message adds a timing line, e.g. `Timing: total 7m32s (relocation 1m43s, run_cmt 5m49s); slowest stages: plots 20%, greens_functions 17%`. On 2026p889813 (16 threads on Hypocentre) the pipeline took about 7.5 minutes when pruning was skipped, and 30.6 minutes with one pruning trial (relocation 1 min).

Real-time launches pass `--profile`, so `cmt_1d/cmt_profile.prof` profiles the relocation and CMT of the CMT process (BayesISOLA's worker processes show up only as waiting time). Only the baseline's BayesISOLA stages are timed; the trials' total is the `pruning` row.

The NZGMDB part of the real-time run (`real_time_eq_runs.py run-event`, up to the CMT launch) writes its own timings to `<event_dir>/nzgmdb_timings.csv`, one row per pipeline step. With `--profile` (the default) it also writes a cProfile dump of the main process to `<event_dir>/nzgmdb_profile.prof`. Steps that run in worker pools show up there only as waiting time, so use `nzgmdb_timings.csv` to see which step is slow.

View any profile with:

```bash
snakeviz <event_dir>/cmt_1d/cmt_profile.prof
```

## Cleanup

Each successful run is cleaned automatically. Cleanup keeps:

- `results/`, `figures/`, `html/` and `metadata/`
- `cmt_solution.csv`, `report.html`, `index.html`, `pruning_decision.csv` and `pruning_trials.csv`
- `log.txt`, `log_green.txt` and any `*.log` file
- the pruning trials (`candidate_*/`), each cleaned the same way

Everything else is deleted, including `green/` (around 10–40 GB), `raw/`, `mouse/`, `input/` and the top-level PNGs. The shared `gf_store/` and the relocation's travel-time grids (`relocation/grids/`, about 3 GB) are deleted too. Failed runs are left untouched so you can debug them.

To clean up past runs, point the command at a single run folder, an event's `cmt_1d` folder or a whole folder of events. It cleans every folder containing `results/solution_summary.csv`:

```bash
python -m nzgmdb.scripts.run_auto_cmt cleanup-cmt /path/to/cmt_runs --dry-run   # list what would be deleted
python -m nzgmdb.scripts.run_auto_cmt cleanup-cmt /path/to/cmt_runs
```

To tidy up old live event data, use `cleanup_old_cmts`. It checks a folder of live events (one sub folder per event ID) and looks for sub folders with `cmt` anywhere in their name, e.g. `cmt_1d` or `cmt_1d_deviatoric`. It cleans every completed run inside them. CMT folders with no completed run (e.g. failed runs) are listed but left untouched:

```bash
python -m nzgmdb.scripts.cleanup_old_cmts /path/to/live_data --dry-run
python -m nzgmdb.scripts.cleanup_old_cmts /path/to/live_data --event-ids 2026p450287 --event-ids 2026p455759
```
