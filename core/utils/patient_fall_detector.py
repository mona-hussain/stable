"""
Some patients used their hands to stabilize themselves during the test, introducing bias in the data.
This issue is identifiable in the force plate data as total force bias and standard deviation abnormalities.
The following function resolves this issue by retaining data from the longest period during which the patient did not use their hands.

Key Points to Address:

•	Holding Still:
        •	The force signal is relatively stable with low oscillations.
        •	There is a bias relative to the expected force due to the patient holding onto a support.
•	Not Holding Still:
        •	Moderate oscillations as the patient tries to maintain equilibrium without support.

Approach:

1.	Compute the Moving Standard Deviation of the Force Signal:
        •	Use a rolling window to calculate the standard deviation of F_tot.
        •	Low standard deviation indicates stability (holding still).
2.	Identify Intervals with Low Variability:
        •	Define a threshold for the standard deviation to detect holding still.
3.	Optional - Include CoP Velocity as an Additional Criterion:
        •	Low CoP velocity may also indicate that the patient is holding still.

"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import gridspec
from copy import deepcopy

from core.utils.plot_utils import *


def resolve_hold_tight_domain(
    data_original,
    file_name,
    dataset_output_directory,
    patient_mass,
    window_duration=1.0,
    plot=False,
):
    """
    Plots the hold tight domain and highlights regions where the patient is:
    - Holding Still
    - Not Holding
    Additionally, highlights the largest 'Not Holding' interval in green on all plots.

    Args:
        data (dict): Dictionary containing data arrays.
        file_name (str): Name of the file to save the plot.
        dataset_output_directory (str): Directory where the plot will be saved.
        patient_mass (float): Mass of the patient in kilograms.
        window_duration (float): Duration of the rolling window in seconds.
    """
    # Create a copy of the original data to avoid modifying it
    data = deepcopy(data_original)

    # Create a DataFrame for easier manipulation
    df = pd.DataFrame(
        {
            "t": data["t"],
            "F_tot": data["F_tot"],
            "CoP_X": data["CoP_X"],
            "CoP_Y": data["CoP_Y"],
            "CoP_vel": data["CoP_vel"],
        }
    )

    # Ensure time is sorted
    df = df.sort_values("t").reset_index(drop=True)

    # Estimate sampling frequency
    dt = df["t"].diff().median()  # Use median to mitigate outliers
    Fs = 1 / dt

    # Calculate expected force (in kN)
    F_expected = patient_mass * 9.81 / 1000  # Convert to kN

    # Define bias threshold
    bias_threshold = F_expected * 0.003  # 0.1% of expected force
    F_upper = F_expected + bias_threshold
    F_lower = F_expected - bias_threshold

    # Compute rolling standard deviation and variance of total force
    window_size = int(window_duration * Fs)
    df["F_tot_mu"] = df["F_tot"].rolling(window=window_size, center=True).mean()
    df["F_tot_std"] = df["F_tot"].rolling(window=window_size, center=True).std()
    # df["F_tot_var"] = df["F_tot"].rolling(window=window_size, center=True).var()
    mean_std = 0.75 * df["F_tot_std"].mean()

    # Calculate force difference (absolute value)
    df["Force_diff"] = np.abs(df["F_tot_mu"] - F_expected)

    # Define holding condition based on mean variance and bias threshold
    condition_holding_help = (df["Force_diff"] > bias_threshold) & (
        df["F_tot_std"] < mean_std
    )

    # Assign 'State' based on the new condition
    df["State"] = np.where(condition_holding_help, "Holding Still", "Not Holding")

    # Enforce minimum state duration of 0.5 seconds
    df = enforce_minimum_duration(df, min_duration=1.0)

    # Identify the largest 'Not Holding' interval
    not_holding_intervals = get_state_intervals(df, "Not Holding")

    if not_holding_intervals:
        # Find the interval with the maximum duration
        max_interval = max(
            not_holding_intervals, key=lambda x: x[2]
        )  # x[2] is the duration
        start_max_interval, end_max_interval, _ = max_interval

        # Create a boolean mask for the selected interval
        df["In_Selected_Interval"] = (df["t"] >= start_max_interval) & (
            df["t"] <= end_max_interval
        )
    else:
        print("No 'Not Holding' intervals found.")
        # Optionally, you can proceed without highlighting
        start_max_interval, end_max_interval = None, None
        df["In_Selected_Interval"] = False  # No points in selected interval

    if plot:
        os.makedirs(dataset_output_directory, exist_ok=True)
        # Plotting
        fig = plt.figure(figsize=(11, 14))
        gs = gridspec.GridSpec(3, 1)

        # Scatter Plot: CoP with Force
        ax0 = fig.add_subplot(gs[0, 0])

        # Update state colors (exclude 'Not Holding' from being green)
        state_colors = {
            "Holding Still": "magenta",
            "Not Holding": "blue",
        }

        # Plot all data points with light gray color for context
        ax0.scatter(
            df["CoP_X"],
            df["CoP_Y"],
            c="lightgray",
            alpha=0.3,
            marker=".",
            label="All Data",
        )

        # Plot states on the CoP scatter plot (excluding points in the selected interval)
        for state, color in state_colors.items():
            mask = (df["State"] == state) & (~df["In_Selected_Interval"])
            ax0.scatter(
                df["CoP_X"][mask],
                df["CoP_Y"][mask],
                c=color,
                alpha=0.3,
                marker=".",
                label=state,
            )

        # Plot points within the selected interval in green
        if start_max_interval is not None and end_max_interval is not None:
            mask_selected = df["In_Selected_Interval"]
            ax0.scatter(
                df["CoP_X"][mask_selected],
                df["CoP_Y"][mask_selected],
                c="green",
                alpha=0.5,
                marker=".",
                label="Selected Interval",
            )

        ax0.axis("equal")
        ax0.grid(True)
        ax0.legend(loc="upper right")

        # Plot Total Force over Time
        ax1 = fig.add_subplot(gs[1, 0])
        line_plot(
            ax=ax1,
            x=df["t"],
            y=df["F_tot"],
            title="Total Force over Time",
            xlabel="Time (s)",
            ylabel="Total Force (kN)",
        )
        # Plot expected force line
        (expected_line,) = ax1.plot(
            df["t"],
            [F_expected] * len(df["t"]),
            color="red",
            linestyle="--",
            label="Expected Force",
        )
        ax1.plot(df["t"], df["F_tot_mu"], color="blue", linestyle="-")
        ax1.fill_between(
            df["t"],
            df["F_tot_mu"] - df["F_tot_std"],
            df["F_tot_mu"] + df["F_tot_std"],
            alpha=0.3,
        )
        ax1.fill_between(
            df["t"],
            df["F_tot_mu"] - mean_std,
            df["F_tot_mu"] + mean_std,
            color="red",
            alpha=0.3,
        )

        # Plot bias thresholds
        (upper_line,) = ax1.plot(
            df["t"],
            [F_upper] * len(df["t"]),
            color="red",
            linestyle=":",
            label="Bias Thresholds",
        )
        (lower_line,) = ax1.plot(
            df["t"], [F_lower] * len(df["t"]), color="red", linestyle=":"
        )

        # Highlight different states and the selected interval
        if start_max_interval is not None and end_max_interval is not None:
            plot_state_regions(
                ax1,
                df,
                state_colors,
                highlight_interval=(start_max_interval, end_max_interval),
            )
        else:
            plot_state_regions(ax1, df, state_colors)
        # Adjust legend to include all items
        handles, labels = ax1.get_legend_handles_labels()
        custom_handles = [
            expected_line,
            upper_line,
        ]
        custom_labels = [
            "Expected Force",
            "Bias Thresholds",
        ]
        # Include state colors and selected interval in legend
        for state, color in state_colors.items():
            custom_handles.append(plt.Rectangle((0, 0), 1, 1, color=color, alpha=0.3))
            custom_labels.append(state)
        if start_max_interval is not None and end_max_interval is not None:
            custom_handles.append(plt.Rectangle((0, 0), 1, 1, color="green", alpha=0.5))
            custom_labels.append("Selected Interval")
        ax1.legend(custom_handles, custom_labels, loc="upper right")
        ax1.set_xlim(df["t"].min(), df["t"].max())

        # Plot CoP Velocity over Time
        ax2 = fig.add_subplot(gs[2, 0])
        line_plot(
            ax=ax2,
            x=df["t"],
            y=df["CoP_vel"],
            title="CoP Velocity over Time",
            xlabel="Time (s)",
            ylabel="CoP Velocity (m/s)",
        )
        # Highlight different states and the selected interval
        if start_max_interval is not None and end_max_interval is not None:
            plot_state_regions(
                ax2,
                df,
                state_colors,
                highlight_interval=(start_max_interval, end_max_interval),
            )
        else:
            plot_state_regions(ax2, df, state_colors)
        # Add legend for states
        ax2.legend(custom_handles[2:], custom_labels[2:], loc="upper right")
        ax2.set_xlim(df["t"].min(), df["t"].max())

        plt.tight_layout(pad=3.0)
        save_plot(
            fig, dataset_output_directory, file_name + "_hold_tight_domain", "pdf"
        )

    # Create a time mask based on the selected interval
    time_mask = (data_original["t"] >= start_max_interval) & (
        data_original["t"] <= end_max_interval
    )

    # Apply the time mask to all arrays in data_original to create data_truncated
    data_truncated = {}
    for key in data_original.keys():
        data_truncated[key] = data_original[key][time_mask]

    return data_truncated


def enforce_minimum_duration(df, min_duration):
    """
    Adjusts the 'State' column in the DataFrame so that no state sequence
    is shorter than the specified minimum duration.

    Args:
        df (pd.DataFrame): DataFrame containing 't' (time) and 'State' columns.
        min_duration (float): Minimum duration for each state sequence in seconds.

    Returns:
        pd.DataFrame: DataFrame with adjusted 'State' column.
    """
    # Create a copy to avoid modifying the original DataFrame
    df = df.copy()

    # Identify where the state changes and assign group numbers
    df["State_Change"] = df["State"] != df["State"].shift()
    df["State_Group"] = df["State_Change"].cumsum()

    while True:
        # Calculate the duration of each state group
        group_durations = df.groupby("State_Group")["t"].agg(["first", "last"])
        group_durations["Duration"] = group_durations["last"] - group_durations["first"]

        # Find groups shorter than the minimum duration
        short_groups = group_durations[group_durations["Duration"] < min_duration].index

        if len(short_groups) == 0:
            break  # All sequences meet the minimum duration

        for group in short_groups:
            # Indices of the current short group
            idx = df["State_Group"] == group
            idx_positions = df[idx].index

            # Get current group's state
            current_state = df.loc[idx_positions, "State"].iloc[0]

            # Determine previous and next groups
            prev_group = group - 1 if group - 1 in group_durations.index else None
            next_group = group + 1 if group + 1 in group_durations.index else None

            # Get durations of neighboring groups
            prev_duration = (
                group_durations.loc[prev_group, "Duration"]
                if prev_group is not None
                else 0
            )
            next_duration = (
                group_durations.loc[next_group, "Duration"]
                if next_group is not None
                else 0
            )

            # Decide which group to merge with
            if prev_duration >= next_duration and prev_group is not None:
                # Merge with previous group
                merge_state = df.loc[df["State_Group"] == prev_group, "State"].iloc[0]
            elif next_group is not None:
                # Merge with next group
                merge_state = df.loc[df["State_Group"] == next_group, "State"].iloc[0]
            else:
                # Edge case: Only one group exists
                continue  # Cannot merge, skip adjustment

            # Adjust the state of the short group
            df.loc[idx_positions, "State"] = merge_state

        # Recompute state changes and groups after adjustment
        df["State_Change"] = df["State"] != df["State"].shift()
        df["State_Group"] = df["State_Change"].cumsum()

    # Clean up temporary columns
    df = df.drop(columns=["State_Change", "State_Group"])

    return df


def plot_state_regions(ax, df, state_colors, highlight_interval=None):
    """
    Highlights different states on a time-series plot.

    Args:
        ax (matplotlib.axes.Axes): Axes object to plot on.
        df (pd.DataFrame): DataFrame containing 't' and 'State'.
        state_colors (dict): Dictionary mapping states to colors.
        highlight_interval (Tuple[float, float], optional): Start and end time of the interval to highlight.
    """
    unique_states = df["State"].unique()
    for state in unique_states:
        if state in ["Undefined"]:
            continue  # Skip undefined states
        mask = df["State"] == state
        intervals = get_intervals(df["t"], mask)[0]
        for start, end in intervals:
            ax.axvspan(start, end, color=state_colors[state], alpha=0.3)
    # Highlight the largest 'Not Holding' interval in green
    if highlight_interval is not None:
        start, end = highlight_interval
        ax.axvspan(start, end, color="green", alpha=0.5, label="Selected Interval")


def get_intervals(time_array, condition_array):
    """
    Returns the list of (start, end) time intervals where condition_array is True.

    Args:
        time_array (array-like): Array of time values.
        condition_array (array-like): Boolean array where True indicates the condition is met.

    Returns:
        intervals (List of tuples): Each tuple contains (start_time, end_time) of the interval.
    """
    time_array = np.array(time_array)
    condition_array = np.array(condition_array)
    intervals = []
    in_interval = False
    for i in range(len(condition_array)):
        if condition_array[i] and not in_interval:
            # Start of an interval
            start_time = time_array[i]
            in_interval = True
        elif not condition_array[i] and in_interval:
            # End of an interval
            end_time = time_array[i]
            intervals.append((start_time, end_time))
            in_interval = False
    # Check if the last interval goes till the end
    if in_interval:
        intervals.append((start_time, time_array[-1]))
    return intervals, None  # Return None for compatibility


def get_state_intervals(df, state_label):
    """
    Returns a list of (start_time, end_time, duration) tuples for continuous intervals where 'State' == state_label.

    Args:
        df (pd.DataFrame): DataFrame containing 't' and 'State' columns.
        state_label (str): The state label to filter by (e.g., 'Not Holding').

    Returns:
        List[Tuple[float, float, float]]: List of intervals with start time, end time, and duration.
    """
    intervals = []
    in_interval = False
    start_time = None

    for idx, row in df.iterrows():
        if row["State"] == state_label and not in_interval:
            # Start of a new interval
            in_interval = True
            start_time = row["t"]
        elif row["State"] != state_label and in_interval:
            # End of the current interval
            end_time = row["t"]
            duration = end_time - start_time
            intervals.append((start_time, end_time, duration))
            in_interval = False
    # Check if the last interval goes till the end
    if in_interval:
        end_time = df["t"].iloc[-1]
        duration = end_time - start_time
        intervals.append((start_time, end_time, duration))
    return intervals
