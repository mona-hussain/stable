#
# Copyright(c) 2026 Mona Y. Hussain. Licensed under the MIT License <http://opensource.org/licenses/MIT>.
#

import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import struct
import numpy as np
import subprocess
import pandas as pd
import matplotlib.gridspec as gridspec
from scipy import integrate, signal, stats
import shutil
import uuid

from core.utils.mechanographe_utils import *


# Export MDB to CSV using mdb-export
def export_table_to_csv(mdb_file, table_name, output_csv):
    """
    Export a table from an MDB file to a CSV file using mdb-export.

    Args:
        mdb_file (str): The path to the MDB file.
        table_name (str): The name of the table to export.
        output_csv (str): The path to the output CSV file.
    """
    subprocess.run(["mdb-export", mdb_file, table_name], stdout=open(output_csv, "w"))


# Function to normalize the apkPatientID field
def normalize_apkPatientID(patient_id: str) -> Optional[str]:
    """
    Normalize the apkPatientID field to a standard format.

    Args:
        patient_id (str): The original patient ID to normalize.

    Returns:
        str: The normalized patient ID in the format BT0XX, or None if invalid.
    """
    if pd.isnull(patient_id):
        return None

    patient_id = patient_id.upper()  # Convert to uppercase

    # Replace TB with BT at the start
    patient_id = re.sub(r"^TB", "BT", patient_id)

    # Extract the numeric part after BT
    match = re.match(r"^BT(0*)(\d+)$", patient_id)
    if match:
        # Extract the numeric part and remove leading zeros
        number = match.group(2).lstrip("0") or "0"
        # Ensure the number has exactly two digits
        number = number.zfill(2)
        # Reconstruct the patient ID
        patient_id = f"BT0{number}"
        return patient_id
    else:
        print("Invalid patient ID:", patient_id)
        return None


def map_experiment_type(row, discard_falls=True):
    """
    Map the experiment type based on the TestComments and TSubType fields.

    Args:
        row (pd.Series): A row from the DataFrame containing TestComments and TSubType.
        discard_falls (bool): If True, discard tests with "fall" in the comments.
    Returns:
        str: The mapped experiment type, or None if it cannot be determined.
    """
    # Extract relevant fields from the row
    comment = str(row["TestComments"]).lower()
    subtype = int(row["TSubType"])

    # Discard fall tests
    if "fall" in comment and discard_falls:
        return None

    def get_eyes_status():
        """
        Determine the eyes status based on the comment and subtype.

        Returns:
            str: "EO" for eyes open, "EC" for eyes closed, or "???" if not determined.
        """
        if "eo" in comment or "open" in comment:
            return "EO"
        elif "ec" in comment or "close" in comment:
            return "EC"
        elif subtype in [1, 3, 5, 7, 9, 10]:
            return "EO"
        elif subtype in [2, 4, 6, 8, 11]:
            return "EC"
        else:
            return "???"

    def has_balance_pad():
        """
        Check if the comment indicates the use of a balance pad.

        Returns:
            bool: True if the comment indicates a balance pad, False otherwise.
        """
        # Define keywords that indicate the use of a balance pad
        balance_pad_keywords = ["bp", "pb", "balance", "balance pad", "pad"]
        return any(keyword in comment for keyword in balance_pad_keywords)

    def get_exp_type():
        """
        Determine the experiment type based on the comment and subtype.

        Returns:
            str: The experiment type, or None if it cannot be determined.
        """
        # Define the mapping of subtypes to experiment types
        # O=other
        # 1=RomEO (Romberg stand eyes open)
        # 2=RomEC (Romberg stand eyes closed)
        # 3=SemTanEO (Semi-tandem eyes open)
        # 4=SemtanEC (Semi-tandem eyes closed)
        # 5=TanEO (Tandem stand eyes open)
        # 6=TanEC (Tandem stand eyes closed)
        # 7=1L_EO one leg eyes open)
        # 8=1L_EC one leg eyes closed)
        # 9=LoS (Limits of Stability Sway Angle)
        # 10=SitEO (Sitting, eyes open)
        # 11=SitEC (Sitting, eyes closed)

        # Mapping conditions for ExperimentType
        # Note: the comment field should preempt the subtype field which is sometimes incorrect
        # Ensure comment is a string to avoid AttributeError if None
        comment_lower = comment.lower() if comment else ""

        if "cog" in comment_lower or "cg" in comment_lower:
            exp_type = "Cog"
        elif any(keyword in comment_lower for keyword in ["motor", "mot", "mtor"]):
            exp_type = "Mot"
        elif "1l" in comment_lower or "one leg" in comment_lower:
            exp_type = "1L"
        elif "rom" in comment_lower:
            exp_type = "Rom"
        elif "tan" in comment_lower:
            exp_type = "Tan"
        elif subtype in [1, 2]:
            exp_type = "Rom"
        elif subtype in [3, 4]:
            exp_type = "SemTan"
        elif subtype in [5, 6]:
            exp_type = "Tan"
        elif subtype in [7, 8]:
            exp_type = "1L"
        elif subtype == 9:
            exp_type = "LoS"
        elif subtype in [10, 11]:
            exp_type = "Sit"
        else:
            exp_type = None

        return exp_type

    eyes_status = get_eyes_status()
    exp_type = get_exp_type()
    balance_pad = has_balance_pad() and exp_type != "Mot" and exp_type != "Cog"

    experiment = f"{exp_type}_{eyes_status}"
    if balance_pad:
        experiment += "_BP"
    return experiment


def move_files_and_cleanup(root_directory):
    """
    Move all files from immediate subdirectories to the root directory and remove empty folders.

    Args:
        root_directory (str): The path to the root directory where files will be moved.
    """
    # List all immediate subdirectories in the root directory
    folders_to_process = [
        name
        for name in os.listdir(root_directory)
        if os.path.isdir(os.path.join(root_directory, name))
    ]

    for folder_name in folders_to_process:
        if folder_name == "RawData":
            continue

        folder_path = os.path.join(root_directory, folder_name)

        # Skip the root directory itself if it's included
        if folder_path == root_directory:
            continue

        # List all files in the immediate subfolder
        files_in_folder = os.listdir(folder_path)
        for filename in files_in_folder:
            file_path = os.path.join(folder_path, filename)

            # Check if it's a file (ignore subdirectories)
            if os.path.isfile(file_path):
                destination_path = os.path.join(root_directory, filename)

                # Handle filename conflicts
                if os.path.exists(destination_path):
                    # Generate a unique filename
                    name, extension = os.path.splitext(filename)
                    unique_id = uuid.uuid4().hex[
                        :8
                    ]  # Generate an 8-character unique ID
                    new_filename = f"{name}_{unique_id}{extension}"
                    destination_path = os.path.join(root_directory, new_filename)
                    print(
                        f"Filename conflict for '{filename}'. Renaming to '{new_filename}'."
                    )

                # Move the file to the root directory
                shutil.move(file_path, destination_path)
                print(f"Moved '{file_path}' to '{destination_path}'.")

        # After moving files, check if the folder is empty
        if not os.listdir(folder_path):
            # Remove the empty folder
            os.rmdir(folder_path)
            print(f"Removed empty folder '{folder_path}'.")
        else:
            print(f"Folder '{folder_path}' is not empty after moving files.")


def generate_patient_database(
    database_file: str = None,
    patient_metadata_file: str = "patient_data.csv",
) -> None:
    """
    Generate a .csv file with patient metadata from the MDC table in the database.

    Args:
        database_file (str): The path to the database file.
        patient_metadata_file (str): The path to the output CSV file.
    """
    # Export the MDC table from the database to a CSV file
    export_table_to_csv(database_file, "MDC", patient_metadata_file)
    df = pd.read_csv(patient_metadata_file)

    # Select relevant fields
    columns_to_select = [
        "apkSysMID",
        "apkPatientID",
        "TestType",
        "TSubType",
        "TestDate",
        "TestTime",
        "TestComments",
        "AgeExact",
        "Gender",
        "BodyMass",
        "BMI",
        "PatHeight",
        "LR",
        "DomSide",
        "DataFileName",
        "tTot",
        "NoOfChannels",
        "Errors",
        "Warnings",
    ]

    df = df[columns_to_select]

    # Ensure 'TestDate' is in datetime format
    df["TestDate"] = pd.to_datetime(df["TestDate"], format="%m/%d/%y %H:%M:%S")
    df["TestTime"] = pd.to_datetime(df["TestTime"], format="%m/%d/%y %H:%M:%S").dt.time

    # Filter out tests performed before the date_threshold
    date_threshold = pd.to_datetime("2023-11-01")
    df = df[df["TestDate"] >= date_threshold]

    # Create masks based on data type and values
    mask_no_errors = df["Errors"].isna()
    mask_no_warnings = df["Warnings"].isna()

    # Combine masks
    mask_no_errors_warnings = mask_no_errors & mask_no_warnings

    # Apply mask to DataFrame
    # df_valid = df[mask_no_errors_warnings].copy()
    df_valid = df.copy()

    # Drop rows where DataFileName is either None or an empty string ("")
    df_cleaned = df_valid.loc[
        df["DataFileName"].notna()
        & (df["DataFileName"] != "")
        & (df["DataFileName"] != " ")
    ].copy()

    # Apply the normalization and filter out invalid rows
    df_cleaned.loc[:, "apkPatientID"] = df_cleaned["apkPatientID"].apply(
        normalize_apkPatientID
    )

    # Apply experiment type mapping
    df_cleaned.loc[:, "ExperimentType"] = df_cleaned.apply(map_experiment_type, axis=1)

    # # Drop rows with invalid apkPatientID or ExperimentType values
    df_filtered = df_cleaned.dropna(
        subset=["apkPatientID", "ExperimentType", "DataFileName"]
    ).copy()

    # Sort by patient ID, ExperimentType, and date to correctly identify versions and repetitions
    df_filtered = df_filtered.sort_values(
        by=["apkPatientID", "ExperimentType", "TestDate"]
    )

    # Assign 'Version' based on unique dates per patient and experiment type
    df_filtered["Version"] = df_filtered.groupby(["apkPatientID", "ExperimentType"])[
        "TestDate"
    ].transform(lambda x: 3 * pd.factorize(x)[0])

    # Assign 'Repetition' within each date
    df_filtered["Repetition"] = df_filtered.groupby(
        ["apkPatientID", "ExperimentType", "TestDate"]
    ).cumcount()

    # Save the selected and transformed data to a new CSV file
    df_filtered.to_csv(patient_metadata_file, index=False)


def identify_hold_tight_domain(debug=False):
    pass


def discriminate_and_extract_one_leg_data():
    pass


def _process_single_patient(args):
    """
    Process a single patient's data and export to Excel.

    This is a helper function for parallel processing.

    Args:
        args: Tuple of (patient_id, patient_data_dict, input_directory, output_directory)

    Returns:
        Tuple of (patient_id, sheet_count, success, message)
    """
    from core.utils.mechanographe_utils import read_leonardo_file

    patient_id, patient_rows, input_directory, output_directory = args

    # Construct output filename: BT00XX.xlsx
    output_filename = f"{patient_id}.xlsx"
    output_path = os.path.join(output_directory, output_filename)

    sheet_count = 0
    try:
        # Create Excel writer for this patient
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            # Process each measurement for this patient
            for row_dict in patient_rows:
                try:
                    # Extract metadata
                    input_file = row_dict["DataFileName"]
                    exp = row_dict["ExperimentType"]
                    visit = row_dict["Version"]
                    version = row_dict["Repetition"]

                    # Construct full path to the raw data file
                    input_path = os.path.join(input_directory, input_file)

                    # Check if file exists
                    if not os.path.exists(input_path):
                        continue

                    # Read the raw force plate data
                    _, force_data = read_leonardo_file(input_path, num_channels=5)

                    # Create DataFrame with channel names
                    force_df = pd.DataFrame(
                        force_data,
                        columns=[
                            "Channel_0_Force_kN",
                            "Channel_1_Force_kN",
                            "Channel_2_Force_kN",
                            "Channel_3_Force_kN",
                            "Channel_4_Unknown",
                        ],
                    )

                    # Add time column (assuming 500 Hz sample rate)
                    sample_rate = 500  # Hz
                    force_df.insert(0, "Time_s", np.arange(len(force_df)) / sample_rate)

                    # Add computed total force columns
                    force_df["Total_Force_kN"] = (
                        force_df["Channel_0_Force_kN"]
                        + force_df["Channel_1_Force_kN"]
                        + force_df["Channel_2_Force_kN"]
                        + force_df["Channel_3_Force_kN"]
                    )
                    force_df["Left_Force_kN"] = (
                        force_df["Channel_0_Force_kN"] + force_df["Channel_3_Force_kN"]
                    )
                    force_df["Right_Force_kN"] = (
                        force_df["Channel_1_Force_kN"] + force_df["Channel_2_Force_kN"]
                    )

                    # Construct sheet name: XXX_VY_Z (e.g., Rom_EO_V0_0)
                    # Excel sheet names have a 31-character limit and cannot contain certain characters
                    sheet_name = f"{exp}_V{visit}_{version}"

                    # Remove invalid characters for Excel sheet names: : \ / ? * [ ]
                    invalid_chars = [':', '\\', '/', '?', '*', '[', ']']
                    for char in invalid_chars:
                        sheet_name = sheet_name.replace(char, '_')

                    # Truncate if too long
                    if len(sheet_name) > 31:
                        sheet_name = sheet_name[:31]

                    # Export to Excel sheet
                    force_df.to_excel(writer, index=False, sheet_name=sheet_name)
                    sheet_count += 1

                except Exception as e:
                    # Silently skip errors for individual measurements
                    continue

        # Successfully saved the file with at least one sheet
        return (patient_id, sheet_count, True, f"Exported: {output_filename} ({sheet_count} sheets)")

    except IndexError as e:
        # This occurs when trying to save an Excel file with no sheets
        if "At least one sheet must be visible" in str(e):
            # Remove the empty file
            if os.path.exists(output_path):
                os.remove(output_path)
            return (patient_id, 0, False, f"Warning: No data exported for {patient_id}, file not created")
        else:
            return (patient_id, 0, False, f"Error: {str(e)}")
    except Exception as e:
        return (patient_id, 0, False, f"Error processing {patient_id}: {str(e)}")


def export_raw_force_measurements_to_excel(
    input_directory: str,
    patient_metadata_file: str,
    output_directory: str,
    patient_list: list = None,
    experiment_list: list = None,
    n_jobs: int = None,
) -> None:
    """
    Export raw force measurements from the database to Excel files.

    This function reads the patient metadata, loads raw force plate data files,
    and exports the raw force measurements (5 channels) to Excel files with one file
    per patient. Each measurement is stored in a separate sheet within the patient's file.

    Processing is done in parallel to speed up the export.

    File naming convention: BT00XX.xlsx
    Sheet naming convention: XXX_VY_Z (e.g., Rom_EO_V0_0)

    Args:
        input_directory (str): Path to the directory containing raw data files (.mld).
        patient_metadata_file (str): Path to the patient metadata CSV file.
        output_directory (str): Path to the directory where Excel files will be saved.
        patient_list (list, optional): List of patient IDs to export. If None, exports all.
        experiment_list (list, optional): List of experiments to export. If None, exports all.
        n_jobs (int, optional): Number of parallel jobs. If None, uses all available CPUs.
    """
    from tqdm import tqdm
    from multiprocessing import Pool, cpu_count

    # Create output directory if it doesn't exist
    os.makedirs(output_directory, exist_ok=True)

    # Read patient metadata
    df = pd.read_csv(patient_metadata_file)

    # Filter by patient and experiment if specified
    if patient_list and patient_list != ["all"]:
        df = df[df["apkPatientID"].isin(patient_list)]
    if experiment_list and experiment_list != ["all"]:
        df = df[df["ExperimentType"].isin(experiment_list)]

    print(f"Exporting raw force measurements for {len(df)} entries...")

    # Group by patient ID and prepare arguments for parallel processing
    grouped_by_patient = df.groupby("apkPatientID")

    # Convert each patient's data to a list of dictionaries for serialization
    patient_args = []
    for patient_id, patient_df in grouped_by_patient:
        # Convert DataFrame rows to list of dicts for multiprocessing
        patient_rows = patient_df.to_dict('records')
        patient_args.append((patient_id, patient_rows, input_directory, output_directory))

    # Determine number of processes
    if n_jobs is None:
        n_jobs = cpu_count()

    print(f"Processing {len(patient_args)} patients using {n_jobs} parallel workers...")

    # Process patients in parallel
    with Pool(processes=n_jobs) as pool:
        results = list(tqdm(
            pool.imap(_process_single_patient, patient_args),
            total=len(patient_args),
            desc="Exporting patients"
        ))

    # Print results
    for patient_id, sheet_count, success, message in results:
        print(message)

    print(f"\nExport complete! Files saved to: {output_directory}")


if __name__ == "__main__":
    generate_patient_database()

    df = pd.read_csv("data/BrainTrain/patient_data.csv")
    data_file_paths = df["DataFileName"]
    for input_file, patient_id, exp, visit, version in zip(
        df["DataFileName"],
        df["apkPatientID"],
        df["ExperimentType"],
        df["Version"],
        df["Repetition"],
    ):
        file_name = os.path.basename(input_file).split(".")[0]
        print(file_name, " ", patient_id, " ", exp, " ", visit, " ", version)
