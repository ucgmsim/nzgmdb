# 🤖 Ground Motion Classification (GMC)

This step in the NZGMDB pipeline uses machine learning to classify seismic records and generate quality scores and minimum usable frequency (Fmin) values. It uses the model from [`gm_classifier`](https://github.com/ucgmsim/gm_classifier) (Dupuis et al. 2023): features are extracted from the waveform data and passed to a trained neural network.

Both parts run inside the NZGMDB environment, so no `gm_classifier` checkout or conda environments are needed:
- **Feature extraction** (`nzgmdb/gmc/features.py`) is ported from gm_classifier and gives the same features for the same acceleration and phase picks. The record is pre-processed the same way as for PhaseNet and SNR (`waveform_manipulation.initial_preprocessing`)
- **Classification** (`nzgmdb/gmc/gmc_numpy.py`) is a NumPy port of the Keras model, with the weights and feature scaling in `nzgmdb/gmc/gmc_model.npz` (230 KB). It matches the TensorFlow model to ~1e-6

---

## 🚀 Entry Point

To run GMC processing, use the following Python script:

```bash
python -m nzgmdb.scripts.run_gmc <main_dir> --n-procs <n_procs> --gmc-n-batches <n_batches> --waveform-dir <waveform_dir> --output-dir <output_dir> --bypass-records-ffp <bypass_records_ffp>
```

**Required Parameters:**
- **<main_dir>** - The main directory for NZGMDB output

**Optional Parameters:**
- **--n-procs** - Number of processes for parallel processing (default: 1)
- **--gmc-n-batches** - Number of batches to split the records into, each checkpointed (default: n_procs)
- **--waveform-dir** - Custom directory containing waveform files (default: uses main_dir/waveforms)
- **--output-dir** - Custom output directory for GMC predictions (default: uses main_dir/flatfiles)
- **--bypass-records-ffp** - Path to bypass records file containing custom Fmin / Score values
- **--allow-empty** - If a batch has no features (e.g. no record could be processed), write an empty predictions file instead of failing. Used by the real-time pipeline (default: False)

**Example:**
```bash
python -m nzgmdb.scripts.run_gmc nzgmdb_output/ --n-procs 4
```

This will create the following output files:
```bash
nzgmdb_output/flatfiles/gmc_predictions.csv
nzgmdb_output/flatfiles/gmc_skipped_records.csv
nzgmdb_output/gmc/batch_*/gmc_predictions.csv
nzgmdb_output/gmc/batch_*/features_comp_*.csv
nzgmdb_output/gmc/batch_*/gmc_skipped_records.csv
```

### 🔹 KO matrices

The features use Konno-Ohmachi smoothing with bandwidth 30, one matrix per FFT size. No KO matrix files are needed: each worker builds the matrices it needs with [IM_calculation](https://github.com/ucgmsim/IM_calculation) (`IM.konno_ohmachi.MatrixStore`) the first time a size comes up, and keeps them for the rest of its batch. They match the gm_classifier `KO_<size>.npy` files to float32 precision.

Building one takes ~0.8 s for 8192 frequencies (256 MB) and ~3 s for 16384 (1 GB). Matrices bigger than the memory budget (2 GB per worker by default, `IM_CALCULATION_KO_MEMORY_BUDGET` in bytes) are written to a temporary file in `IM_CALCULATION_SCRATCH_DIR` (default the system temp folder) and memory mapped. A record whose matrix fits in neither is skipped with reason `ko_matrix_too_large`.

---

## 🎯 Scores for a Few Records (`estimate-gmc`)

To see the GMC score, Fmin and multi-earthquake probability of a few mseed files without a full NZGMDB run, use `estimate-gmc`. It writes no batch folders, phase table or `prob_series.h5`.

```bash
python -m nzgmdb.scripts.run_nzgmdb estimate-gmc 2025p985153_FXBS_HN_20.mseed [more.mseed ...] \
    [--output-ffp scores.csv] [--features-ffp features.csv] [--xml-dir <dir>]
```

From Python:

```python
from nzgmdb.gmc import estimate

results_df, features_df, skipped_df = estimate.estimate_gmc(mseed_files)
```

- **Picks:** made as in [`estimate-p-wave`](Phase-Arrival.md), so they match a full run. The theoretical P guiding the pick comes from `--origin-time` / `--origin-lat` / `--origin-lon` / `--origin-depth-km`, a `--station-extraction-ffp` table, or the event id looked up with the FDSN `event_providers`.
- **Station metadata:** the StationXML in `--xml-dir`, otherwise the network's FDSN provider.
- **Output:** one row per record component with `score`, `fmin`, `multi`, the P and S picks (`p_wave_ix`, `s_wave_ix`, their datetimes, `p_wave_source`) and `ptime_source`.
- **Skipped records:** listed with the `reason` and the `step` that skipped them (`phase_arrival` or `gmc`, same reasons as `gmc_skipped_records.csv`).
- **Features:** `--features-ffp` saves the 29 scalar and 100 SNR features of each component, to see why a record scored low.

---

## 📋 Prerequisites

The GMC step requires the following inputs from previous pipeline steps:
- **[Waveform Extraction](Waveform-Extraction.md)** - Provides MSEED waveform files and the `NET.STA.xml` station files
- **[Phase Arrival](Phase-Arrival.md)** - Generates the phase arrival table and probability series files

---

## ⚙️ Process

### 🔹 Batch Processing Setup

The GMC processing is optimised for parallel execution:

1. **Locate MSEED Files** - Recursively finds all `.mseed` files in the waveform directory
2. **Create Batches** - Splits files into even batches (`--gmc-n-batches`, default `n_procs`)
3. **Generate Batch Directories** - Creates `batch_0`, `batch_1`, etc. under the `gmc/` folder
4. **Checkpointing** - Batches with a `gmc_predictions.csv` are skipped, and batches with features but no predictions only re-run the prediction

### 🔹 Feature Extraction Phase

For each record in a batch:
- **Pre-processing** - The same as PhaseNet and SNR (`waveform_manipulation.initial_preprocessing`, no taper or zero padding): demean and detrend, then remove the response using the station xml (or only the sensitivity, if the response has no poles and zeros or its sensitivity is not consistent), rotate to ZNE and divide by g (`g` in config.yaml). Broadband records are pre-filtered, removed to velocity and differentiated. X is the east component and Y the north
- **Feature pre-processing** - Each component is demeaned and detrended again, as in gm_classifier
- **P-wave Arrival** - P and S picks come from the phase arrival table and the PhaseNet probability series from `prob_series.h5`. Records missing from either are re-run through PhaseNet
- **Konno-Ohmachi Smoothing** - Signal and pre-event noise spectra are smoothed with the Konno-Ohmachi matrices to get the SNR
- **Multi-component Analysis** - Extracts features for X, Y and Z components:
  - Amplitude ratios (pre-event noise, head and tail to PGA), significant durations
  - SNR and FAS ratios, and the SNR at 100 frequencies between 0.01 and 25 Hz (input to the model's SNR branch)
  - Malfunction detectors (spikes, jerks, low resolution, gain jumps, flat lines)
  - Multiple earthquake detectors from the PhaseNet P and S probability series

Records are skipped (see `gmc_skipped_records.csv`) when the P-wave is less than 2.5 s from the start of the record, the signal after the P-wave is 10.24 s or shorter, a component has zero PGA, components are missing or of different lengths, or the pre-processing fails (the same records the phase arrival and SNR steps skip).

**Output Files per Batch:**
- `features_comp_X.csv`, `features_comp_Y.csv`, `features_comp_Z.csv` - Features for each component
- `gmc_skipped_records.csv` - Records with no features and the reason

### 🔹 Machine Learning Prediction Phase

The features are passed to the GMC model:
- **Scalar branch** - 29 standardised scalar features through two dense (SELU) layers
- **SNR branch** - log SNR at 100 frequencies through two convolution + max pooling layers and three bidirectional LSTMs
- **Outputs** - Combined dense layers then separate heads for the quality score, Fmin and the multiple earthquake score

Component rows with a nan feature get no prediction. The model has no dropout, so it gives the same output on every run and the `*_std` columns are 0 (they are kept for compatibility with older versions).

**Model Outputs:**
- **Quality Scores** - Numerical scores (0-1) indicating waveform quality for each component
- **Fmin Values** - Minimum usable frequency (0.01-10 Hz) for each component
- **Multi-Earthquake Score** - Likelihood (0-1) of more than one earthquake in the record

### 🔹 Result Aggregation

After all batches complete processing:
1. **Combine Batch Results** - Merges `gmc_predictions.csv` from all batch directories
2. **Collect Skipped Records** - Combines the batch `gmc_skipped_records.csv` files
3. **Apply Bypass Records** - Incorporates any custom Fmin / score values from the bypass file
4. **Generate Final Output** - Creates consolidated `gmc_predictions.csv` in flatfiles directory

---

## 📦 Output

### 🔹 Primary Output: `gmc_predictions.csv`

Located in the flatfiles directory with the following columns:

| Column | Description                                                                     |
|--------|---------------------------------------------------------------------------------|
| `record_id` | Unique identifier including component (evid_station_channel_location_component) |
| `score_mean` | Mean quality score for this component [0-1]                                     |
| `score_std` | Standard deviation of quality score prediction (0, the model is deterministic)  |
| `fmin_mean` | Mean minimum usable frequency for this component (Hz)                           |
| `fmin_std` | Standard deviation of Fmin prediction (0)                                       |
| `multi_mean` | Multi-Mean classification score [0-1]                                           |
| `multi_std` | Standard deviation of Multi-Mean classification (0)                             |
| `record` | Base record identifier (evid_station_channel_location)                          |
| `component` | Component identifier (X, Y, Z)                                                  |
| `station` | Station code (from the record id)                                               |
| `event_id` | Event identifier (from the record id)                                           |

### 🔹 Secondary Outputs

**Batch-level Results (`gmc/batch_*/`):**
- `gmc_predictions.csv` - Predictions for records in this batch
- `features_comp_*.csv` - Extracted features for each component
- `gmc_skipped_records.csv` - Records in this batch with no features and the reason

**Summary of Skipped Records (`flatfiles/gmc_skipped_records.csv`):**
- `record_id` and `reason` for every record with no features. Reasons: `early_p_pick`, `short_signal_duration`, `pga_zero`, `ko_matrix_too_large`, `invalid_mseed`, `missing_response`, `detrend`, `remove_sensitivity`, `differentiate`, `rotation`, `missing_components`, `components_lengths`, `dt`, `record_duration`, `empty`, `unknown` (the traceback is printed in the run output)

---

## 🔗 Related Steps

- **Previous**: [Calculate Fmax](Calculate-Fmax.md) - Provides maximum usable frequency data that complements GMC Fmin predictions
- **Next**: [Process Records](Process-Records.md) - Uses GMC quality scores and Fmin values to filter records for waveform processing
- **Related**: [Phase Arrival](Phase-Arrival.md) - Provides P-wave picks essential for GMC feature extraction