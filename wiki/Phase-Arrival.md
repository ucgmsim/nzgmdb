# 📍 Phase Arrival

This step in the NZGMDB pipeline generates P and S wave arrival times for seismic records using PhaseNet, a deep learning model for automated seismic phase picking. PhaseNet processes three-component waveform data to identify P and S wave arrivals with associated confidence probabilities.

PhaseNet runs inside the NZGMDB environment with a NumPy port of the original model (Zhu & Beroza 2019, weights `190703-214543`), so no separate conda environment, TensorFlow or PyTorch is needed. The port gives the same picks and probability series as the GMC PhaseNet fork previously run in the `gmc_features` environment.

---

## 🚀 Entry Point

To generate the phase arrival table, run the following Python script:

```bash
python -m nzgmdb.scripts.run_nzgmdb make-phase-arrival-table <main_dir> --n-procs <n_procs> --n-batches <n_batches> --bypass-records-ffp <bypass_records_ffp>
```

- **<main_dir>** is the top-level output directory where NZGMDB stores its results
- **--n-procs** (optional) is the number of processes to use (default: 1)
- **--n-batches** (optional) is the number of batches to split the records into, each processed by one worker and checkpointed (default: n_procs)
- **--bypass-records-ffp** (optional) is the path to a file containing custom P-wave index values for specific records

Example:
```bash
python -m nzgmdb.scripts.run_nzgmdb make-phase-arrival-table nzgmdb_output/ --n-procs 6
```

This will create the files:

```bash
nzgmdb_output/flatfiles/phase_arrival_table_all.csv
nzgmdb_output/flatfiles/phase_arrival_skipped_records.csv
nzgmdb_output/flatfiles/prob_series.h5
nzgmdb_output/phase_arrival/batch_*/phase_arrival_table.csv
nzgmdb_output/phase_arrival/batch_*/skipped_records.csv
nzgmdb_output/phase_arrival/batch_*/prob_series.h5
```

## ⚙️ Process

### 🔹 Batch Processing Setup
- Recursively finds all `.mseed` files in the main directory
- Splits the mseed files into even batches based on the number of available processes
- Creates batch directories (`batch_0`, `batch_1`, etc.) under the `phase_arrival` folder based on the number of processes
- Each batch contains a text file listing the mseed files to process

### 🔹 PhaseNet Processing
PhaseNet is a convolutional neural network that processes three-component seismic waveforms to identify P and S wave arrivals:

- **Input Requirements**: Three-component waveform data (vertical, north-south, east-west)
- **Sampling Rate**: PhaseNet requires 100 Hz sampling rate - automatic resampling is performed if needed
- **Normalisation**: Each component is demeaned and divided by its standard deviation over the whole record
- **Processing**: The model outputs probability time series for P and S wave arrivals
- **Model**: `nzgmdb/phase_arrival/phasenet_numpy.py` with weights in `phasenet2018.npz` (1 MB). Batch norm is folded into the convolutions and TensorFlow 'same' padding is reproduced, so results match the original TensorFlow model
- **Picking**: see *P and S Wave Picking* below

### 🔹 P and S Wave Picking
The P pick is guided by the theoretical P arrival (`ptime_est`, TauP iasp91 from the catalogue origin) saved in `station_extraction_table_geonet.csv` by the GeoNet step. This follows the TauP screening used for automated relocation, with a fallback so every record still gets a pick:

1. **Candidates**: local P-probability peaks ≥ 0.3, ignoring the first and last 1 s of the record (PhaseNet often gives a false P peak at the record start)
2. **Nearest to `ptime_est`**: the candidate closest to `ptime_est` within ±5 s is taken, ties going to the higher probability (`p_wave_source = phasenet`)
3. **Weaker signal**: if no candidate is within ±5 s, the highest P probability inside the ±5 s window is used if ≥ 0.1 (`phasenet_low_prob`)
4. **Theoretical arrival**: otherwise `ptime_est` itself is used (`ptime_est`)
5. **No `ptime_est`** (e.g. records without a GeoNet extraction row): the first candidate peak, or the highest masked probability (`phasenet_first_peak`)

The S pick is the highest S probability after the P pick.

Against GeoNet manual picks on a 2,952-record test subset, this cut gross P errors (> 3 s) from 12.7 % (highest P probability) to 1.2 %. The previous behaviour can be restored with `phase_pick_method: argmax` in `nzgmdb/config/config.yaml` (`p_wave_source = phasenet_argmax`). Bypass records keep their given times (`bypass`).

### 🔹 Probability Series Storage
- P and S wave probability time series are saved in HDF5 format (`prob_series.h5`)
- Data is compressed using LZF compression and stored as float32 to optimise storage
- Each record's probability series is stored in a separate group within the HDF5 file

### 🔹 Datetime Conversion
- Converts arrival time indices to absolute UTC datetime stamps
- Uses the mseed file's start time and sampling rate to calculate precise arrival times
- Stores both index positions and datetime stamps for P and S waves

### 🔹 Quality Control
Records are skipped if they encounter processing errors such as:
- Zero size arrays after resampling
- Missing or corrupted three-component data
- Issues with processing the record such as missing Inventory information from the FDSN Client or no sensitivity values

### 🔹 Merge with Event Information
- Extracts event ID from record names using the naming convention
- Merges phase arrival results with earthquake source table to add event datetime information
- Final phase arrival table includes both arrival times and event metadata

---

## 📦 Output

The phase arrival processing generates several output files:

### Phase Arrival Table (`phase_arrival_table_all.csv`)
Contains phase picking results for all successfully processed records:

| Column              | Description                                               |
|--------------------|-----------------------------------------------------------|
| `record_id`        | Unique identifier for the seismic record                 |
| `p_wave_ix`        | Sample index of P wave arrival                           |
| `p_wave_datetime`  | UTC datetime of P wave arrival                           |
| `p_wave_prob`      | PhaseNet P probability at the P wave pick                |
| `p_wave_source`    | Where the P pick came from: `phasenet`, `phasenet_low_prob`, `ptime_est`, `phasenet_first_peak`, `phasenet_argmax` or `bypass` |
| `s_wave_ix`        | Sample index of S wave arrival                           |
| `s_wave_datetime`  | UTC datetime of S wave arrival                           |
| `s_wave_prob`      | PhaseNet confidence probability for S wave pick          |
| `evid_datetime`    | Event origin time from earthquake source table           |

### Skipped Records (`phase_arrival_skipped_records.csv`)
Documents records that could not be processed:

| Column       | Description                                                |
|-------------|-----------------------------------------------------------|
| `record_id` | Unique identifier for the skipped record                  |
| `reason`    | Explanation for why the record was skipped                |

### Probability Series (`prob_series.h5`)
HDF5 file containing the full PhaseNet probability time series for each record:
- **p_prob_series**: P wave probability time series (float32, LZF compressed)
- **s_prob_series**: S wave probability time series (float32, LZF compressed)

---

### Bypass Records
The optional `bypass_records_ffp` parameter allows you to specify custom P-wave arrival times for specific records:
- Useful for records where PhaseNet picks may be inaccurate
- Allows manual override of automated picks
- Should contain record IDs and corresponding custom P-wave index values

---

## 📋 Prerequisites

- **MSEED files**: Waveform data must be downloaded and available in the directory structure
- **Three-component data**: Records must contain vertical, north-south, and east-west components
- **Earthquake source table**: Required for merging event datetime information (After Tectonic Domain Step)
- **Station extraction table** (`station_extraction_table_geonet.csv`): Provides `ptime_est` to guide the P pick (without it, picks fall back to the first PhaseNet peak)

---

## 🔗 Related Steps

- **Previous**: [Add Tectonic Domain](Add-Tectonic-Domain.md) - Enhances earthquake source table with tectonic domain information
- **Next**: [Calculate SNR](Calculate-SNR.md) - Uses the phase arrivals to calculate signal-to-noise ratios 
- **Related**: [GMC](GMC.md) - Uses PhaseNet inputs for waveform classification and scoring