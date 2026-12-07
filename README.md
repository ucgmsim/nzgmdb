# NZGMDB

## 📌 Overview

The **NZGMDB** (New Zealand Ground Motion Database) repository contains a set of tools that automates the full pipeline for generating a quality-assured ground motion database for New Zealand. It processes raw data downloaded from the Geonet FDSN client (https://www.geonet.org.nz/data/access/FDSN) and processes it using the following steps:
- Extract seismic waveforms  
- Perform signal processing  
- Calculate intensity measures (IMs)  
- Produce standardised flatfiles for analysis

This tool is designed for researchers working with strong motion records.

This codebase and documentation is currently up-to-date with NZGMDB **Version 4.4** (see the [changelog](changelog.md)).
The same pipeline can also run in near-real-time for new GeoNet events, see [Real-Time Runs](https://github.com/ucgmsim/nzgmdb/wiki/Real-Time-Runs).
More information on the NZGMDB and the steps involved can be found on the [NZGMDB Wiki](https://github.com/ucgmsim/nzgmdb/wiki).

---

## 🛠️ Installation

### 1. Clone the NZGMDB Repository

NZGMDB requires **Python 3.12**. Clone the repository and install in editable mode:

```bash
git clone https://github.com/ucgmsim/nzgmdb.git
cd nzgmdb
pip install -e .
```

### 2. Generate the KO (Konno-Ohmachi) matrices

PhaseNet P-wave picking and the GMC ground motion classification both run inside the NZGMDB environment (NumPy ports of the models), so no separate `gm_classifier` checkout or Conda environments are needed.

The GMC step needs pre-computed Konno-Ohmachi smoothing matrices. Generate them once (the largest sizes take a while and need a lot of memory):

```bash
python -m nzgmdb.scripts.run_nzgmdb gen-ko-matrices /path/to/KO_matrices
```

### 3. Grab the NZCVM Basin data

The NZGMDB pipeline requires basin outlines from the `nzcvm_data` repository to assign basin names to stations.

To fetch the data, run the following in the NZGMDB activated environment:

```bash
nzcvm-data-helper ensure --no-full --path /path/to/nzcvm_data
```

The `--no-full` flag ensures that large files are skipped, as they are not needed for NZGMDB.
As we just need the basin outlines, this is sufficient.
The `--path` argument specifies where to clone the repository.
This is useful if you want to keep the data in a specific location and the location is used as an argument when running the pipeline.

## ✅ Pre-requisites

Before running the full pipeline, ensure the following:

- Your Python environment has the `nzgmdb` package installed

- You have generated the **KO (Konno-Ohmachi) matrices** (see above). These are only needed by the GMC step.

- You know the paths to:
  - The `nzcvm_data` directory
  - The directory containing the generated KO matrices

## 🚀 Running the Pipeline

To run the NZGMDB pipeline you can look in the scripts
directory and locate [run_nzgmdb.py](nzgmdb/scripts/run_nzgmdb.py). This script will contain all the
functions to run the automated pipeline. You can run the entire automated pipeline
by running the following command:

```bash
python -m nzgmdb.scripts.run_nzgmdb run-full-nzgmdb \
  /output_dir \
  2000-01-01 \
  2024-12-31 \
  /path/to/nzcvm_data \
  /path/to/KO_matrices
```

### 🔍 Argument Breakdown

| Argument                         | Description                                                                 |
|----------------------------------|-----------------------------------------------------------------------------|
| `/output_dir`                   | Output directory for processed results                                      |
| `2000-01-01`                    | Start date for event selection                                              |
| `2024-12-31`                    | End date for event selection                                                |
| `/path/to/nzcvm_data`           | Path to the cloned `nzcvm_data` repository                                  |
| `/path/to/KO_matrices`          | Directory containing the pre-generated KO matrices (used by GMC)            |

### 📝 Additional Arguments

There are also a variety of extra arguments that can be passed to the script, allowing control and modification of different steps, such as event / site filtering, `--create-quality-db`, `--upload`, or `--machine` to use the per-step process counts for a known machine in `nzgmdb/config/machine_config.yaml`.
For a full list of arguments and their descriptions, run:

```bash
python -m nzgmdb.scripts.run_nzgmdb run-full-nzgmdb --help
```

## 📄 Documentation

For detailed documentation on the NZGMDB pipeline, including how to configure and run each step and some more scientific details, refer to the [NZGMDB Wiki](https://github.com/ucgmsim/nzgmdb/wiki)