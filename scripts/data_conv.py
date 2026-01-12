#
# Copyright(c) 2026 Mona Y. Hussain. Licensed under the MIT License <http://opensource.org/licenses/MIT>.
#

import os
import re
import shutil
from pathlib import Path
import difflib

# Define the mapping of experiments to their correct names, including special cases for Cognitive
correct_names = [
    "Cognitive",
    "Motor",
    "One_Leg_EC",
    "One_Leg_EC_BP",
    "One_Leg_EO",
    "One_Leg_EO_BP",
    "Rom_EC",
    "Rom_EO",
    "Tan_EC",
    "Tan_EO",
]


def correct_name(name, correct_names):
    # Convert the input name to lower case
    name_lower = name.lower()

    # Convert the correct names to lower case for comparison
    correct_names_lower = [cn.lower() for cn in correct_names]

    # Find the closest match using difflib
    closest_match = difflib.get_close_matches(name_lower, correct_names_lower, n=1)

    if closest_match:
        # Find the index of the closest match in the lower case list
        closest_index = correct_names_lower.index(closest_match[0])
        # Return the correct name from the original list
        return correct_names[closest_index]
    else:
        # If no match is found, return the original name
        return name


def reorganize_exp_data(input_data_dir, output_data_dir):
    # Reset output directory
    shutil.rmtree(output_data_dir, ignore_errors=True)

    for dirpath, _, filenames in os.walk(input_data_dir):
        for filename in filenames:
            if filename.endswith(".csv"):
                elements = list(Path(dirpath).parts)
                patient_id = elements[-3]
                version = elements[-2]
                experiment = elements[-1]

    counter = 0
    # Process data files
    for participant in os.listdir(input_data_dir):
        participant_path = os.path.join(input_data_dir, participant)
        if os.path.isdir(participant_path) and participant.startswith("BT"):
            # Create participant directory in preprocessed folder
            new_participant_path = os.path.join(output_data_dir, participant)
            if not os.path.exists(new_participant_path):
                os.makedirs(new_participant_path, exist_ok=True)

            # For each of the visits
            for visit in os.listdir(participant_path):
                visit_path = os.path.join(participant_path, visit)
                if os.path.isdir(visit_path) and visit.startswith("V"):
                    for experiment_name in os.listdir(visit_path):
                        experiment_path = os.path.join(visit_path, experiment_name)
                        if os.path.isdir(experiment_path):
                            closest_correct_experiment_name = correct_name(
                                experiment_name, correct_names
                            )

                            if closest_correct_experiment_name == "Cognitive":
                                new_experiment_path_EO = os.path.join(
                                    new_participant_path, "Cog_EO"
                                )
                                if not os.path.exists(new_experiment_path_EO):
                                    os.makedirs(new_experiment_path_EO)

                                new_visit_path_EO = os.path.join(
                                    new_experiment_path_EO, visit
                                )
                                if not os.path.exists(new_visit_path_EO):
                                    os.makedirs(new_visit_path_EO)

                                new_experiment_path_EC = os.path.join(
                                    new_participant_path, "Cog_EC"
                                )
                                if not os.path.exists(new_experiment_path_EC):
                                    os.makedirs(new_experiment_path_EC)

                                new_visit_path_EC = os.path.join(
                                    new_experiment_path_EC, visit
                                )
                                if not os.path.exists(new_visit_path_EC):
                                    os.makedirs(new_visit_path_EC)

                                files_EO_csv = []
                                files_EC_csv = []
                                for file in os.listdir(experiment_path):
                                    old_file_path = os.path.join(experiment_path, file)
                                    if os.path.isfile(old_file_path):
                                        if file.endswith(".csv"):
                                            if "EC" in file:
                                                files_EC_csv.append(old_file_path)
                                            elif "EO" in file:
                                                files_EO_csv.append(old_file_path)
                                            else:
                                                print("Error, bullshit name!")
                                        else:
                                            print("Unknown extension")

                                trial_index = 0
                                for csv_file in sorted(files_EO_csv):
                                    new_csv_name = f"{participant}_Cog_EO_{visit}_{trial_index}.csv"
                                    new_csv_path = os.path.join(
                                        new_visit_path_EO, new_csv_name
                                    )
                                    shutil.copy(csv_file, new_csv_path)
                                    trial_index += 1
                                    counter += 1

                                trial_index = 0
                                for csv_file in sorted(files_EC_csv):
                                    new_csv_name = f"{participant}_Cog_EC_{visit}_{trial_index}.csv"
                                    new_csv_path = os.path.join(
                                        new_visit_path_EC, new_csv_name
                                    )
                                    shutil.copy(csv_file, new_csv_path)
                                    trial_index += 1
                                    counter += 1

                            elif closest_correct_experiment_name == "Motor":
                                new_experiment_path_EO = os.path.join(
                                    new_participant_path, "Mot_EO"
                                )
                                if not os.path.exists(new_experiment_path_EO):
                                    os.makedirs(new_experiment_path_EO)

                                new_visit_path_EO = os.path.join(
                                    new_experiment_path_EO, visit
                                )
                                if not os.path.exists(new_visit_path_EO):
                                    os.makedirs(new_visit_path_EO)

                                new_experiment_path_EC = os.path.join(
                                    new_participant_path, "Mot_EC"
                                )
                                if not os.path.exists(new_experiment_path_EC):
                                    os.makedirs(new_experiment_path_EC)

                                new_visit_path_EC = os.path.join(
                                    new_experiment_path_EC, visit
                                )
                                if not os.path.exists(new_visit_path_EC):
                                    os.makedirs(new_visit_path_EC)

                                files_EO_csv = []
                                files_EC_csv = []
                                for file in os.listdir(experiment_path):
                                    old_file_path = os.path.join(experiment_path, file)
                                    if os.path.isfile(old_file_path):
                                        if file.endswith(".csv"):
                                            if "EC" in file:
                                                files_EC_csv.append(old_file_path)
                                            elif "EO" in file:
                                                files_EO_csv.append(old_file_path)
                                            else:
                                                print("Error, bullshit name!")
                                        else:
                                            print("Unknown extension")

                                trial_index = 0
                                for csv_file in sorted(files_EO_csv):
                                    new_csv_name = f"{participant}_Mot_EO_{visit}_{trial_index}.csv"
                                    new_csv_path = os.path.join(
                                        new_visit_path_EO, new_csv_name
                                    )
                                    shutil.copy(csv_file, new_csv_path)
                                    trial_index += 1
                                    counter += 1

                                trial_index = 0
                                for csv_file in sorted(files_EC_csv):
                                    new_csv_name = f"{participant}_Mot_EC_{visit}_{trial_index}.csv"
                                    new_csv_path = os.path.join(
                                        new_visit_path_EC, new_csv_name
                                    )
                                    shutil.copy(csv_file, new_csv_path)
                                    trial_index += 1
                                    counter += 1

                            else:
                                new_experiment_path = os.path.join(
                                    new_participant_path,
                                    closest_correct_experiment_name,
                                )
                                if not os.path.exists(new_experiment_path):
                                    os.makedirs(new_experiment_path)

                                new_visit_path = os.path.join(
                                    new_experiment_path, visit
                                )
                                if not os.path.exists(new_visit_path):
                                    os.makedirs(new_visit_path)

                                files_csv = []
                                files_pdf = []
                                for file in os.listdir(experiment_path):
                                    old_file_path = os.path.join(experiment_path, file)
                                    if os.path.isfile(old_file_path):
                                        if file.endswith(".csv"):
                                            files_csv.append(old_file_path)
                                        elif file.endswith(".pdf"):
                                            files_pdf.append(old_file_path)
                                        else:
                                            print("Unknown extension")

                                trial_index = 0
                                for csv_file in sorted(files_csv):
                                    new_csv_name = f"{participant}_{closest_correct_experiment_name}_{visit}_{trial_index}.csv"
                                    new_csv_path = os.path.join(
                                        new_visit_path, new_csv_name
                                    )
                                    shutil.copy(csv_file, new_csv_path)
                                    trial_index += 1
                                    counter += 1
    print(counter)
    print("Data reorganization complete!")


if __name__ == "__main__":
    reorganize_exp_data("data/raw", "data/preprocessed")
