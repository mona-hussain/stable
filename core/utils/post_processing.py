#
# Copyright(c) 2026 Mona Y. Hussain. Licensed under the MIT License <http://opensource.org/licenses/MIT>.
#

import argparse
import os
import pandas as pd
import logging
from rich.console import Console
import sys
import re


# Function to extract the base test name
def extract_Experiment(test_name):
    # Remove the trailing version number and underscore
    return re.sub(r"_\d+$", "", test_name)


# Function to sanitize Excel sheet names
def sanitize_sheet_name(name):
    """
    Sanitize sheet name to comply with Excel requirements:
    - Remove invalid characters: [ ] : * ? / \
    - Truncate to 31 characters max
    - Ensure non-empty
    """
    # Replace invalid characters with underscore
    sanitized = re.sub(r'[\[\]:*?/\\]', '_', str(name))
    # Truncate to 31 characters (Excel limit)
    sanitized = sanitized[:31]
    # Ensure non-empty
    if not sanitized:
        sanitized = "Sheet"
    return sanitized


# Function to process each sheet
def process_sheet(sheet_df):
    # Create a new column with the base test names
    sheet_df["Experiment"] = sheet_df["Test"].apply(extract_Experiment)

    # Group by 'Patient_ID' and 'Experiment'
    grouped = sheet_df.groupby(["Patient_ID", "Experiment"])

    # For aggregation, only consider numeric columns
    numeric_cols = sheet_df.select_dtypes(include="number").columns

    # Compute the mean of the numeric columns
    mean_df = grouped[numeric_cols].mean().reset_index()

    # Merge the mean DataFrame with the original unique base test names
    unique_tests = sheet_df[["Patient_ID", "Experiment", "Test"]].drop_duplicates(
        ["Patient_ID", "Experiment"]
    )

    # Merge the unique test names with the mean values
    result_df = pd.merge(mean_df, unique_tests, on=["Patient_ID", "Experiment"])

    # Drop the 'Test' column
    result_df = result_df.drop(columns=["Test"])

    return result_df


# Function to process each sheet
def process_sheet_exp(sheet_df):
    # Create a new column with the base test names
    sheet_df["Experiment"] = sheet_df["Test"].apply(extract_Experiment)

    # Group by 'Patient_ID' and 'Experiment'
    grouped = sheet_df.groupby(["Patient_ID", "Experiment"])

    # For aggregation, only consider numeric columns
    numeric_cols = sheet_df.select_dtypes(include="number").columns

    # Compute the mean of the numeric columns
    mean_df = grouped[numeric_cols].mean().reset_index()

    # Merge the mean DataFrame with the original unique base test names
    unique_tests = sheet_df[["Patient_ID", "Experiment", "Test"]].drop_duplicates(
        ["Patient_ID", "Experiment"]
    )

    # Merge the unique test names with the mean values
    result_df = pd.merge(mean_df, unique_tests, on=["Patient_ID", "Experiment"])

    # Drop the 'Test' column as it's no longer needed
    result_df = result_df.drop(columns=["Test"])

    return result_df


def run_post_processing(exp_dir, input_file):
    # Load the Excel file into a pandas ExcelFile object
    xls = pd.ExcelFile(os.path.join(exp_dir, input_file))

    # Create a dictionary to hold the processed data for each sheet
    processed_data = {}
    processed_data_exp = {}

    # Iterate through each sheet
    for sheet_name in xls.sheet_names:
        # Read the sheet into a DataFrame
        df = pd.read_excel(xls, sheet_name=sheet_name)

        # Process the DataFrame
        processed_df = process_sheet(df)
        processed_df_exp = process_sheet_exp(df)

        # Store the processed DataFrame in the dictionary by experiment
        for experiment, group_df in processed_df_exp.groupby("Experiment"):
            if experiment not in processed_data_exp:
                processed_data_exp[experiment] = []
            processed_data_exp[experiment].append(group_df)

        # Store the processed DataFrame in the dictionary
        processed_data[sheet_name] = processed_df

    # Write the processed data to a new Excel file
    output_file_path = os.path.join(exp_dir, "results_processed.xlsx")
    with pd.ExcelWriter(output_file_path) as writer:
        for sheet_name, processed_df in processed_data.items():
            sanitized_name = sanitize_sheet_name(sheet_name)
            processed_df.to_excel(writer, sheet_name=sanitized_name, index=False)

    output_file_path = os.path.join(exp_dir, "results_processed_exp.xlsx")
    with pd.ExcelWriter(output_file_path) as writer:
        for experiment, dataframes in processed_data_exp.items():
            combined_df = pd.concat(dataframes).reset_index(drop=True)
            sanitized_name = sanitize_sheet_name(experiment)
            combined_df.to_excel(writer, sheet_name=sanitized_name, index=False)


def main(argv):
    """
    Main function to process biomechanical data files.
    """

    console = Console()
    console.rule("[bold]Starting data post-processing...")

    # Setting up logging and argument parsing
    parser = argparse.ArgumentParser(
        description="Post-Process the data files of my baby."
    )
    parser.add_argument(
        "--exp_dir",
        default="output",
        help="Path to the experiment directory.",
    )
    parser.add_argument(
        "--input_file",
        default="results.xlsx",
        help="Name of the excel file to be processed.",
    )
    args = parser.parse_args(argv)

    # Run the post-processing
    run_post_processing(args.exp_dir, args.input_file)

    console.rule("[bold]Done.")


if __name__ == "__main__":
    main(sys.argv[1:])
