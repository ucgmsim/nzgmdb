# ⏱️ Real-Time Runs

`nzgmdb/scripts/real_time_eq_runs.py` runs the NZGMDB pipeline for new GeoNet events in near-real-time. Each event gets its own NZGMDB output folder. Optionally, the results are pushed to [SeismicNow](https://quakecoresoft.canterbury.ac.nz/seismicnow/), the progress is posted to a Slack thread and the [Auto CMT](Auto-CMT.md) pipeline is launched once the event is final.

---

## 🚀 Entry Points

### Poll for new events

```bash
python -m nzgmdb.scripts.real_time_eq_runs poll-earthquake-data \
    <main_dir> <gm_classifier_dir> <conda_sh> <gmc_activate> <gmc_predict_activate> \
    <ko_matrix_path> <nzcvm_data_ffp> [--add-seismic-now] [--machine <machine>] [--no-profile]
```

Every minute, this checks the GeoNet catalogue for events at or above `real_time_min_mag` (M3.5) in the NZ bounding box over the last 10 minutes. It runs `run-event` for each new event in `<main_dir>/<event_id>/`. Events whose folder already exists are skipped. Events with no stations are remembered, so they are not run again.

The poller keeps going through errors. If GeoNet can't be reached, the same time window is retried on the next poll. If an event crashes, the error is logged (and posted to its Slack thread) and the event is not run again; its folder is kept for debugging.

### Run a single event

```bash
python -m nzgmdb.scripts.real_time_eq_runs run-event \
    <event_id> <event_dir> <gm_classifier_dir> <conda_sh> <gmc_activate> <gmc_predict_activate> \
    <ko_matrix_path> <nzcvm_data_ffp> [--add-seismic-now] [--machine <machine>] [--no-profile]
```

`<event_dir>` must already exist. Without `--add-seismic-now`, nothing is sent to SeismicNow or Slack and no CMT is launched, which is useful for testing:

```bash
mkdir -p /data/real_time_test/2026p886116
python -m nzgmdb.scripts.real_time_eq_runs run-event 2026p886116 /data/real_time_test/2026p886116 \
    ~/gm_classifier ~/anaconda3/etc/profile.d/conda.sh \
    "conda activate gmc_features" "conda activate gmc_predict" \
    /path/to/KO_matrices /path/to/nzcvm_data --machine local
```

**Arguments**
- **`<main_dir>`** / **`<event_dir>`** - Folder for all events (poll) or for this event (run-event)
- **`<gm_classifier_dir>`**, **`<conda_sh>`**, **`<gmc_activate>`**, **`<gmc_predict_activate>`**, **`<ko_matrix_path>`** - As for [Phase Arrival](Phase-Arrival.md) and [GMC](GMC.md). `<gmc_activate>` is used for GMC feature extraction (PhaseNet runs inside the NZGMDB environment)
- **`<nzcvm_data_ffp>`** - The `nzcvm_data` folder, as for [Fetching Site Table](Fetching-site-table.md)

**Options**
- **`--add-seismic-now`** - Add / update / remove the event on SeismicNow, post to Slack and launch the Auto CMT (default: off)
- **`--machine`** - Machine in `nzgmdb/config/machine_config.yaml` that sets the processes for each step (default: `local`)
- **`--profile` / `--no-profile`** - Write a cProfile dump to `<event_dir>/nzgmdb_profile.prof` (default: on)

---

## ⚙️ Process

`run-event` runs the pipeline twice: a fast basic pass so the event can be shown quickly, then the full pass with GMC.

### 🔹 1. Basic pass
1. [Fetching Site Table](Fetching-site-table.md)
2. [Parse Geonet](Parse-Geonet.md) for this event only, using GeoNet's near-real-time FDSN service (`real_time_url` in `config.yaml`)
3. [Waveform Extraction](Waveform-Extraction.md) with `--real-time`, which waits until each request's end time is at least `real_time_min_delay_s` (30 s) old
4. [Add Tectonic Domain](Add-Tectonic-Domain.md)
5. Basic processing of the mseeds, without GMC fmin / fmax
6. [IM Calculation](IM-Calculation.md) for every IM in `config.yaml` (including MMI)
7. [Calculate Distances](Calculate-Distances.md), [Merge Aftershocks](Merge-Aftershocks.md) and [Merge flatfiles](Merge-Flatfiles.md)

With `--add-seismic-now`, the event's latest GeoNet values are fetched, and it is added to SeismicNow at "basic" status with a Slack thread. Events at `best` quality below `seismic_now_min_mag` (M3.5) are not added. An event with no stations is skipped and its folder is removed.

### 🔹 2. Full pass
1. [Phase Arrival](Phase-Arrival.md), [Calculate SNR](Calculate-SNR.md) and [Calculate Fmax](Calculate-Fmax.md)
2. [GMC](GMC.md) with `--allow-empty`, so an event whose records all fail feature extraction still finishes
3. [Process records](Process-Records.md) with the GMC fmin and the fmax
4. IM Calculation again with `--force-recompute`, as the records were reprocessed under the same record IDs
5. Calculate Distances, Merge Aftershocks and Merge flatfiles

With `--add-seismic-now`, SeismicNow is updated with the final results. An event that has dropped below `seismic_now_min_mag` at `best` quality is removed instead. After a successful update, the [Auto CMT](Auto-CMT.md) pipeline is launched in the background in `<event_dir>/cmt_1d/`.

Records with too little pre-event noise (common for triggered HN recordings of small events) are skipped by SNR and GMC. They stay in the flatfiles at basic processing.

---

## 💬 Slack

Slack updates need two environment variables:

```bash
export SLACK_BOT_TOKEN=<bot token>
export SLACK_CHANNEL=<channel id>
```

Each event gets one parent message showing its status and summary, with timestamped replies in its thread for each stage, failure or SeismicNow change. Slack errors are logged and never stop the pipeline. A crash in `run-event` is reported in the thread before it is raised.

---

## 🔧 Configuration

The real-time settings are in `nzgmdb/config/config.yaml`:

| Key | Default | Description |
|-----|---------|-------------|
| `real_time_min_mag` | 3.5 | Lowest magnitude run by `poll-earthquake-data` |
| `seismic_now_min_mag` | 3.5 | Events at `best` quality below this are not kept on SeismicNow |
| `real_time_min_delay_s` | 30 | Seconds a waveform request's end time must be in the past |

Any `*_url` key can be overridden with an environment variable of the key in upper case, e.g. to point at a test SeismicNow:

```bash
export SEISMIC_NOW_API_URL=http://localhost:8000/api
```

| Env var | Default | Used for |
|---------|---------|----------|
| `SEISMIC_NOW_API_URL` | `https://quakecoresoft.canterbury.ac.nz/seismicnow/api` | Add / update / delete requests |
| `SEISMIC_NOW_MAP_URL` | `https://quakecoresoft.canterbury.ac.nz/seismic_now/map` | SeismicNow link in Slack |
| `GEONET_EVENT_URL` | `https://www.geonet.org.nz/earthquake` | GeoNet link in Slack |
| `GEONET_QUAKE_API_URL` | `https://api.geonet.org.nz/quake` | Latest magnitude, location and quality |
| `GEONET_URL` | `https://quakesearch.geonet.org.nz` | Polling for new events |
| `REAL_TIME_URL` | `https://service-nrt.geonet.org.nz` | Near-real-time FDSN service |

---

## 🧩 Code Layout

The real-time code is in the `nzgmdb/real_time/` package. The scripts in `nzgmdb/scripts/` are only the command line interfaces.

| Module | Role |
|--------|------|
| `real_time/pipeline.py` | `run_event` (basic and full passes) and `poll` |
| `real_time/seismic_now.py` | Every SeismicNow request and the magnitude threshold |
| `real_time/slack.py` | Slack API calls and the text of every Slack message |
| `real_time/cmt/pipeline.py` | The Auto CMT runs, outlier stations and selection |
| `real_time/cmt/launch.py` | Launches the Auto CMT in the background and reports when it finishes |
| `real_time/cmt/cleanup.py` | Cleans up CMT run folders and Green's function stores |
| `scripts/real_time_eq_runs.py` | CLI for `run-event` / `poll-earthquake-data` |
| `scripts/run_auto_cmt.py`, `scripts/cleanup_old_cmts.py` | CLIs for the Auto CMT and its cleanup |
| `management/timing.py` | Step timings and profiling (shared) |
| `data_retrieval/geonet.py` | `fetch_quake`, the GeoNet quake API |

Logs use Python `logging` at INFO level, with a timestamp on each line.

---

## 📦 Output

`<event_dir>/` holds a normal NZGMDB output folder for one event (see File Structure on [Home](Home.md)), plus:

| File | Description |
|------|-------------|
| `nzgmdb_timings.csv` | Seconds and percentage for each pipeline step, written even when the run fails |
| `nzgmdb_profile.prof` | cProfile dump of the main process (with `--profile`) |
| `cmt_1d/` | Auto CMT results (with `--add-seismic-now`, once the event is final) |

Old CMT run folders can be cleaned up with `cleanup_old_cmts`, see [Auto CMT](Auto-CMT.md#cleanup).
