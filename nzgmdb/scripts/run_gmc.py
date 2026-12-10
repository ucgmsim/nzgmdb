"""
Script to run the GMC processing for the NZGMDB.
"""

import functools
import multiprocessing
import sys
import traceback
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer

from nzgmdb.gmc import features, gmc_numpy
from nzgmdb.management import file_structure
from qcore import cli

app = typer.Typer(pretty_exceptions_enable=False)

# Per batch files
FEATURES_FILENAME = "features_comp_{}.csv"
BATCH_SKIPPED_FILENAME = file_structure.SkippedRecordFilenames.GMC_SKIPPED_RECORDS
COMPONENTS = ("X", "Y", "Z")

# Loaded on first use, once per process
_GMC_MODEL: gmc_numpy.GMCModel | None = None


def get_gmc_errors(batch_dirs: list[Path]) -> pd.DataFrame:
    """
    Get all the records that GMC skipped and why

    Parameters
    ----------
    batch_dirs : list[Path]
        The GMC batch directories of the current run.

    Returns
    -------
    pd.DataFrame
        A dataframe containing the record_id and reason for each error.
    """
    dfs = [
        pd.read_csv(batch_dir / BATCH_SKIPPED_FILENAME, dtype=str)
        for batch_dir in batch_dirs
        if (batch_dir / BATCH_SKIPPED_FILENAME).is_file()
    ]
    if not dfs:
        return pd.DataFrame(columns=["record_id", "reason"])
    return pd.concat(dfs, ignore_index=True)[["record_id", "reason"]]


def extract_batch_features(
    mseed_batch: list[Path],
    xml_dir: Path,
    ko_matrices_dir: Path,
    phase_table: pd.DataFrame,
    prob_series_ffp: Path,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """
    Extract the GMC features for a batch of mseed files

    Parameters
    ----------
    mseed_batch : list[Path]
        The mseed files to process.
    xml_dir : Path
        The directory containing the NET.STA.xml station files.
    ko_matrices_dir : Path
        The directory containing the KO matrices.
    phase_table : pd.DataFrame
        The phase arrival table indexed by record_id.
    prob_series_ffp : Path
        The full file path to the prob_series hdf5 file.

    Returns
    -------
    dict[str, pd.DataFrame]
        Features for each component (X, Y, Z), indexed by record_id
    pd.DataFrame
        Skipped records with record_id and reason
    """
    rows = {comp: [] for comp in COMPONENTS}
    skipped = []
    for ix, mseed_ffp in enumerate(mseed_batch):
        record_id = mseed_ffp.stem
        print(f"Processing record {record_id}, {ix + 1}/{len(mseed_batch)}")
        try:
            record_features = features.get_record_features(
                mseed_ffp, xml_dir, ko_matrices_dir, phase_table, prob_series_ffp
            )
        except features.GMCFeatureError as ex:
            print(f"Record {record_id} - {ex}")
            skipped.append({"record_id": record_id, "reason": str(ex.reason)})
            continue
        except Exception:  # noqa: BLE001
            print(f"Record {record_id} failed due to the error:")
            traceback.print_exc()
            skipped.append(
                {"record_id": record_id, "reason": str(features.GMCSkipReason.UNKNOWN)}
            )
            continue

        # Record ids are evid_sta_chan_loc
        event_id, station = record_id.split("_")[:2]
        for comp in COMPONENTS:
            rows[comp].append(
                {
                    "record_id": record_id,
                    **record_features[comp],
                    "event_id": event_id,
                    "station": station,
                }
            )

    feature_dfs = {
        comp: pd.DataFrame(
            rows[comp], columns=None if rows[comp] else ["record_id"]
        ).set_index("record_id")
        for comp in COMPONENTS
    }
    return feature_dfs, pd.DataFrame(skipped, columns=["record_id", "reason"])


def predict_features(feature_dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Run the GMC model on the features of each component

    Records with a nan feature for a component get no prediction for that component.

    Parameters
    ----------
    feature_dfs : dict[str, pd.DataFrame]
        Features for each component (X, Y, Z), indexed by record_id

    Returns
    -------
    pd.DataFrame
        The GMC predictions for each record component
    """
    global _GMC_MODEL
    if _GMC_MODEL is None:
        _GMC_MODEL = gmc_numpy.GMCModel()

    comp_dfs = []
    for comp in COMPONENTS:
        comp_df = feature_dfs[comp]
        comp_df = comp_df.loc[~comp_df.index.duplicated(keep="first")]
        feature_cols = comp_df.columns.difference(["event_id", "station"])
        comp_df = comp_df.loc[~comp_df[feature_cols].isna().any(axis=1)]
        comp_df.index = [f"{record_id}_{comp}" for record_id in comp_df.index]
        comp_dfs.append(comp_df)
    feature_df = pd.concat(comp_dfs)
    if feature_df.empty:
        # Keep the columns the model needs so an empty batch still predicts
        feature_df = feature_df.reindex(
            columns=[
                *_GMC_MODEL.scalar_names,
                *gmc_numpy.SNR_FEATURE_NAMES,
                "event_id",
                "station",
            ]
        )
    return _GMC_MODEL.predict_df(feature_df)


def process_batch(
    mseed_batch: list[Path],
    gmc_dir: Path,
    ko_matrices_dir: Path,
    phase_arrival_table_ffp: Path,
    prob_series_ffp: Path,
    xml_dir: Path,
    allow_empty: bool = False,
):
    """
    Process a single batch: extract features and run predictions.

    Parameters
    ----------
    mseed_batch : list[Path]
        The list of mseed files to process.
    gmc_dir : Path
        The directory to store the GMC results for the current batch.
    ko_matrices_dir : Path
        The directory containing the KO matrices.
    phase_arrival_table_ffp : Path
        The full file path to the phase arrival table
    prob_series_ffp : Path
        The full file path to the prob_series hdf5 file.
    xml_dir : Path
        The directory containing the stationxml files.
    allow_empty : bool, optional
        Whether to allow an empty run if records are not able to be processed.

    Raises
    ------
    ValueError
        If no record in the batch has features and allow_empty is False.
    """
    batch_num = gmc_dir.name.split("_")[-1]
    gmc_dir.mkdir(exist_ok=True, parents=True)
    try:
        feature_ffps = {
            comp: gmc_dir / FEATURES_FILENAME.format(comp) for comp in COMPONENTS
        }
        skipped_ffp = gmc_dir / BATCH_SKIPPED_FILENAME

        # Re-use the features of an earlier run of this batch
        if skipped_ffp.is_file() and all(
            ffp.is_file() for ffp in feature_ffps.values()
        ):
            print(
                f"Skipping extract features for Batch {batch_num} as features already exist"
            )
            feature_dfs = {
                comp: pd.read_csv(
                    ffp, index_col="record_id", dtype={"event_id": str, "station": str}
                )
                for comp, ffp in feature_ffps.items()
            }
        else:
            phase_table = (
                pd.read_csv(phase_arrival_table_ffp)
                .drop_duplicates("record_id")
                .set_index("record_id")
            )
            feature_dfs, skipped_df = extract_batch_features(
                mseed_batch, xml_dir, ko_matrices_dir, phase_table, prob_series_ffp
            )
            for comp, ffp in feature_ffps.items():
                feature_dfs[comp].to_csv(ffp, index_label="record_id")
            # Written last, marks the features as complete
            skipped_df.to_csv(skipped_ffp, index=False)

        if feature_dfs["Z"].empty:
            if not allow_empty:
                raise ValueError(
                    f"No records in Batch {batch_num} could be processed for features"
                )
            print(
                f"Features file is empty for batch {batch_num}, allow empty is True so will create empty predictions file"
            )

        predict_features(feature_dfs).to_csv(
            gmc_dir / file_structure.FlatfileNames.GMC_PREDICTIONS, index=False
        )
        print(f"Successfully processed Batch {batch_num}")
    except Exception as e:  # noqa: BLE001
        print(f"Failed to process Batch {batch_num}: {str(e)}")
    finally:
        # Pool workers are terminated on exit, so flush their output first
        sys.stdout.flush()
        sys.stderr.flush()


@cli.from_docstring(app)
def run_gmc_processing(
    main_dir: Annotated[
        Path,
        typer.Argument(
            file_okay=False,
        ),
    ],
    ko_matrices_dir: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
    n_procs: Annotated[
        int,
        typer.Option(),
    ] = 1,
    gmc_n_batches: Annotated[
        int,
        typer.Option(),
    ] = None,
    waveform_dir: Annotated[
        Path,
        typer.Option(
            exists=True,
            file_okay=False,
        ),
    ] = None,
    output_dir: Annotated[
        Path,
        typer.Option(
            exists=True,
            file_okay=False,
        ),
    ] = None,
    bypass_records_ffp: Annotated[
        Path,
        typer.Option(),
    ] = None,
    allow_empty: Annotated[bool, typer.Option()] = False,
):
    """
    Run GMC processing for the NZGMDB pipeline.

    Extracts the GMC features from the waveforms and runs the GMC model (NumPy port)
    to get the quality score and Fmin of each record component.

    Parameters
    ----------
    main_dir : Path
        The main directory for gmdb.
    ko_matrices_dir : Path
        Directory for KO matrices.
    n_procs : int, optional
        Number of processes to use for multiprocessing (default is 1).
    gmc_n_batches : int, optional
        Number of batches to split the mseed files into for processing.
        If None, it will be set to the number of processes (default is None).
    waveform_dir : Path, optional
        Directory containing all waveform files.
    output_dir : Path, optional
        Output directory for the GMC predictions.
    bypass_records_ffp : Path, optional
        The full file path to the bypass records file, which includes a custom fmin.
    allow_empty : bool, optional
        Whether to allow an empty run if records are not able to be processed (default is False).

    Raises
    ------
    FileNotFoundError
        If a batch has no gmc_predictions.csv after processing.
    """
    # Obtain other paths
    gmc_dir = file_structure.get_gmc_dir(main_dir)
    gmc_dir.mkdir(exist_ok=True, parents=True)
    waveform_dir = (
        file_structure.get_waveform_dir(main_dir)
        if waveform_dir is None
        else waveform_dir
    )
    output_dir = (
        file_structure.get_flatfile_dir(main_dir) if output_dir is None else output_dir
    )
    final_predictions_output = output_dir / file_structure.FlatfileNames.GMC_PREDICTIONS
    gmc_errors_output = (
        output_dir / file_structure.SkippedRecordFilenames.GMC_SKIPPED_RECORDS
    )

    # Get the phase arrival table
    flatfile_dir = file_structure.get_flatfile_dir(main_dir)
    phase_arrival_table_ffp = (
        flatfile_dir / file_structure.PreFlatfileNames.PHASE_ARRIVAL_TABLE
    )
    prob_series_ffp = flatfile_dir / file_structure.PreFlatfileNames.PROB_SERIES

    # Get all the mseed files (sorted so the batches are the same on a re-run)
    mseed_files = sorted(waveform_dir.rglob("*.mseed"))

    # Ensure that n_procs and n_batches is equal too or less than the number of mseed files
    n_procs = min(n_procs, len(mseed_files))
    n_batches = gmc_n_batches or n_procs
    n_batches = min(n_batches, len(mseed_files))

    # Split them into even batches based on number of mseeds and n_batches
    mseed_batches = np.array_split(mseed_files, n_batches)

    # Create a partial function with common arguments pre-filled
    process_partial = functools.partial(
        process_batch,
        ko_matrices_dir=ko_matrices_dir,
        phase_arrival_table_ffp=phase_arrival_table_ffp,
        prob_series_ffp=prob_series_ffp,
        xml_dir=file_structure.get_stationxml_dir(main_dir),
        allow_empty=allow_empty,
    )

    batch_dirs = [gmc_dir / f"batch_{idx}" for idx in range(len(mseed_batches))]

    pending_jobs = []
    for idx, (batch, batch_dir) in enumerate(zip(mseed_batches, batch_dirs)):
        predictions_output = batch_dir / file_structure.FlatfileNames.GMC_PREDICTIONS

        if predictions_output.exists():
            print(f"Skipping Batch {idx} (found existing gmc_predictions.csv)")
            continue

        pending_jobs.append((list(batch), batch_dir))

    if not pending_jobs:
        print("All batches already have gmc_predictions.csv; nothing to run.")
    else:
        # Use multiprocessing with starmap and the partial function (pending only)
        with multiprocessing.get_context("forkserver").Pool(n_procs) as p:
            p.starmap(process_partial, pending_jobs)

    # Combine only this run's batches, so batches from a run with a different gmc_n_batches are not mixed in
    dfs = []
    for gmc_subfolder in batch_dirs:
        predictions_output = (
            gmc_subfolder / file_structure.FlatfileNames.GMC_PREDICTIONS
        )
        if predictions_output.exists():
            df = pd.read_csv(predictions_output)
            dfs.append(df)
        else:
            raise FileNotFoundError(
                f"Failed to find {predictions_output} for {gmc_subfolder}. Please check the output of this batch or try a re-run"
            )
    combined_df = pd.concat(dfs)

    # Get the gmc errors
    gmc_errors_df = get_gmc_errors(batch_dirs)

    # Check if the bypass records file exists
    if bypass_records_ffp is not None:
        bypass_df = pd.read_csv(bypass_records_ffp)
        # Merge in the bypass fmin values
        combined_df = combined_df.merge(
            bypass_df[
                [
                    "record_id",
                    "fmin_000",
                    "fmin_090",
                    "fmin_ver",
                    "score_000",
                    "score_090",
                    "score_ver",
                ]
            ],
            left_on="record",
            right_on="record_id",
            how="left",
            suffixes=("", "_bypass"),
        )
        # Replace the fmin values with the bypass values if they are not nan
        mask_000 = combined_df["component"] == "X"
        combined_df.loc[mask_000, "fmin_mean"] = combined_df.loc[
            mask_000, "fmin_000"
        ].fillna(combined_df.loc[mask_000, "fmin_mean"])
        mask_090 = combined_df["component"] == "Y"
        combined_df.loc[mask_090, "fmin_mean"] = combined_df.loc[
            mask_090, "fmin_090"
        ].fillna(combined_df.loc[mask_090, "fmin_mean"])
        mask_ver = combined_df["component"] == "Z"
        combined_df.loc[mask_ver, "fmin_mean"] = combined_df.loc[
            mask_ver, "fmin_ver"
        ].fillna(combined_df.loc[mask_ver, "fmin_mean"])

        # Replace the score values with the bypass values if they are not nan
        combined_df.loc[mask_000, "score_mean"] = combined_df.loc[
            mask_000, "score_000"
        ].fillna(combined_df.loc[mask_000, "score_mean"])
        combined_df.loc[mask_090, "score_mean"] = combined_df.loc[
            mask_090, "score_090"
        ].fillna(combined_df.loc[mask_090, "score_mean"])
        combined_df.loc[mask_ver, "score_mean"] = combined_df.loc[
            mask_ver, "score_ver"
        ].fillna(combined_df.loc[mask_ver, "score_mean"])

        # Remove the bypass columns
        combined_df = combined_df.drop(
            columns=[
                "fmin_000",
                "fmin_090",
                "fmin_ver",
                "record_id_bypass",
                "score_000",
                "score_090",
                "score_ver",
            ]
        )

    combined_df.to_csv(final_predictions_output, index=False)
    gmc_errors_df.to_csv(gmc_errors_output, index=False)


if __name__ == "__main__":
    app()
