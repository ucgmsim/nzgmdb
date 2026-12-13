# NZGMDB Changelog

## Version 4.4.1
* PhaseNet now runs in-process with a NumPy port of the original model (no separate TensorFlow/conda environment), using the same pre-processing as the SNR step
* PhaseNet input is resampled to 100 Hz with an anti-alias filter (was linear interpolation) and normalised in 30 s windows (was the whole record); probability series change
* P picks are guided by the theoretical P arrival (ptime_est) with a fallback, and S picks follow P; new `p_wave_source` column (gross P errors vs GeoNet manual picks 12.7 % → 0.6 % on a test subset)
* GMC now runs in-process: feature extraction is ported from gm_classifier and the classifier is a NumPy port of the Keras model (no gm_classifier checkout or gmc_features / gmc_predict conda environments). Scores and Fmin match the TensorFlow model to ~1e-6; `score_std`, `fmin_std` and `multi_std` are 0 as the model is deterministic
* `run-full-nzgmdb`, `run_gmc` and the real-time scripts no longer take `gm_classifier_dir`, `conda_sh`, `gmc_activate`, `gmc_predict_activate` or the KO matrix folder; the GMC Konno-Ohmachi matrices are built by IM_calculation as needed
* GMC pre-processing is now the same as PhaseNet and SNR (`initial_preprocessing`: detrend before response removal, rotation to ZNE, g = 9.81), so X/Y are now E/N (was the stream order). Most scores change by < 0.01, a few HN records by up to ~0.2; records that fail rotation are skipped (`rotation`), as in the other steps
* Response removal falls back to `remove_sensitivity` for responses without poles and zeros (obspy `get_paz` raises, so these records were skipped as sensitivity removal failures before)
* New `estimate-gmc` command and `nzgmdb.gmc.estimate.estimate_gmc` function give the GMC score, Fmin and multi-earthquake probability of a few mseed files (picks as in `estimate-p-wave`), without a full run
* GMC `event_id` and `station` columns are taken from the record id (old numeric event ids got the year folder as `event_id`)
* New `estimate-p-wave` command and `estimate.estimate_p_wave` function pick P and S for a few mseed files. The theoretical P comes from a given origin, the station extraction table, or the event id looked up in the FDSN `event_providers` set in config.yaml
* SNR now scales the noise FAS by sqrt(Dn/Ds) (was Dn/Ds) via im-calculation 2026.12.1; SNR values and SNR-based fmin/fmax change
* **Breaking CLI change:** `make-phase-arrival-table` now only takes `<main_dir> [--n-procs]` (no PhaseNet script or conda arguments)

## Version 4.4 - Dec 26 **2000-01-01 to 2025-12-31**
* Adding Broadband data (HH, BH) to the database
* New Quality Filter to remove Broadband data during certain time periods due to sensitivity issues
* New Quality Filter to compare against an empirical GMPE (Atkinson 2022) to remove significant outliers
* Add ability to generate a report to compare NZGMDB versions
* Add GMC skipped reasons
* Update to use the new NZCVM 2.09 basins
* TPVZ calculation fix
* New script for converting ascii to common at2 format
* Multi-trace handling with new waveform extraction step and file
* Use a priority phase arrival list for estimated p-waves for extraction
* Update to use NGA-West3 method of waveform extraction using ds595 + 3 * std
* Adds installation dates for sites
* New Quality Filter to check for Jerk in the waveform from ClipNet
* Adjust magnitude filters: full ≥ 2.5; quality-filtered ≥ 3.5.
* Added Hyp_depth to geometry table
* Adjusted is_ground_level logic by adding in FDSN Inventory data
* Add XML inventory information per station
* Temporary array tooling (`nzgmdb/tmp_array`, `scripts/tmp_arrays.py`) to find, bulk download (any date window, added to existing data), check and back up temporary array data, with embargoed data tracked in a pending list and `recheck-pending` to add it once released
* Change processing to use remove response instead of remove sensitivity
* Updated CMT solutions for domain regions
* Increased date range to end of 2025
* Vs30 and Z1.0 / 2.5 for missing station metadata
* Station data from multiple FDSN providers (GeoNet plus temporary arrays from AUSPASS and IRIS) set in `config.yaml`
* Added PGD to the IMs
* IM results saved as batched parquet files and merged into the flatfiles
* New multi-event detection using STA/LTA triggers, replacing the previous multi-mean quality filter
* Station record report showing why sites in the full database were rejected from the quality database
* Real-time pipeline for near-real-time NZGMDB runs, with Slack event threads, SeismicNow updates and an automated CMT (`nzgmdb/real_time`)
* Packaged for PyPI as `nzgmdb`, with exact dependency versions in `requirements.txt` and the version taken from git tags

## Version 4.3 - July 25 **2000-01-01 to 2024-12-31**
* Sensitivity Fix (previously always taking first value not for actual datetime expected)
* Add back Reyners Relocations for Domain (Non FF or CMT solution) Earthquakes
* Seperation of fmin and fmax to horizontal and vertical components for filtering
* 7 new Finite Fault Models added
* Big speed increase with custom n_procs per process

---

## Version 4.2 - Feb 25 **2000-01-01 to 2024-12-31**
* PhaseNet for p-wave picking, save prob series as input for GMC
* GMC filter change to not include Vertical component
* Introduced the concept of a full database vs a quality database
* Save plane info from CCLD to source table, include avg strike, dip rake for srf's based on slip weighted average
* Remove records from the quality db if they have no station info, for full db add lon lat values
* Aftershocks
* New IM distribution over components
* Increased date range to full 24

---

## Version 4.1 - Nov 24 **2000-01-01 to 2024-6-30**
* Ds window increased from 1.2 to 2
* Fixed a run problem that skipped some events in 2016
* Fix duplicated SNZO site
* Increased date range to mid 24

---

## Version 4.0 - Oct 24 **2000-01-01 to 2022-12-31**
* Automated pipeline from v3.5
* Change to Openquake Afshari and Stewart model for Ds Window
* new file structure and waveform format
* CCLD for distances
* is_ground_level added and used as a filter (loc_elev and is_ground_level cols added)
* Filter down duplicate records with HN / BN for the same evid_sta combo (we prioritize HN over BN)
* Use fmin / 1.25 for HPF
* Include all GMC fmin values for each component in the flatfiles

---