#
# Copyright(c) 2026 Mona Y. Hussain. Licensed under the MIT License <http://opensource.org/licenses/MIT>.
#

import os
import re
from importlib.resources import files
import matplotlib.pyplot as plt
import struct
import numpy as np
import subprocess
import pandas as pd
import matplotlib.gridspec as gridspec
from scipy import integrate, signal, stats, optimize
from core.utils.io_utils import read_csv_data


def read_leonardo_file(file_path, num_channels=5):
    """
    Read a Leonardo forceplate raw data file and extract the header, raw data content, and CalibCh information.

    Args:
        file_path: The path to the Leonardo file.

    Returns:
        A tuple containing:
            - The parsed header (as a dictionary)
            - The raw data content (as bytes)
            - A list of dictionaries with CalibCh data
    """
    with open(file_path, "rb") as file:
        # Read the entire file into a variable
        file_content = file.read()

        # Find where the header ends by looking for a known header field
        header_end = file_content.find(b"RawData:")
        if header_end == -1:
            raise ValueError("Raw data section not found")

        # Read the header section and decode it as ASCII
        header_content = file_content[:header_end].decode("ascii", errors="ignore")
        raw_data_content = file_content[header_end + len("RawData:") :]

        # Process the header by splitting into key-value pairs
        header_lines = header_content.splitlines()
        parsed_header = {}

        for line in header_lines:
            if ":" in line:
                key, value = map(str.strip, line.split(":", 1))
                parsed_header[key] = value

        # Extract CalibCh data from the header and store it in a dictionary of dictionaries
        calib_data = {}
        calib_pattern = re.compile(
            r"CalibCh(\d):\s*(\d+);\s*(\d+);\s*([\d.]+);\s*([\d.]+);\s*(\d+);"
        )

        for line in header_lines:
            match = calib_pattern.search(line)
            if match:
                channel_id = int(match.group(1))
                calib_data[channel_id] = {
                    "unknown1": int(match.group(2)),
                    "unknown2": int(match.group(3)),
                    "value1": float(match.group(4)),
                    "value2": float(match.group(5)),
                    "unknown3": int(match.group(6)),
                }

        force_data = parse_all_channels(raw_data_content, calib_data, num_channels)

        return parsed_header, force_data


def clean_data_block(data_block):
    """
    Clean the data block by removing non-numeric characters and ensuring even length.

    Args:
        data_block: The raw data block as a byte string.

    Returns:
        The cleaned data block as a byte string.
    """
    # Strip non-numeric characters like newlines and padding
    data_block = data_block.strip()

    # If the length is odd, truncate the last byte (might be padding or misalignment)
    if len(data_block) % 2 != 0:
        data_block = data_block[:-1]

    return data_block


def parse_channel_data(raw_data_content, channel_id):
    """
    Extract and parse the data for a specific channel.

    Args:
        raw_data_content: The raw data content as bytes.
        channel_id: The ID of the channel to parse.

    Returns:
        A NumPy array containing the parsed data for the channel.
    """
    # Find the start of the channel data
    start_marker = f"\r\nChanl{channel_id:03}\r\n".encode("ascii")
    start_pos = raw_data_content.find(start_marker) + len(start_marker)
    if start_pos == -1:
        raise ValueError(f"Channel {channel_id} not found.")

    # Find the next channel marker or end of the file
    next_channel_marker = f"\r\nChanl{channel_id + 1:03}".encode("ascii")
    end_pos = raw_data_content.find(next_channel_marker, start_pos)

    if end_pos == -1:
        end_pos = len(raw_data_content)

    # Extract the data block between the start and end positions
    data_block = raw_data_content[start_pos:end_pos]

    # If the data block size is not divisible by 2, truncate the last byte
    if len(data_block) % 2 != 0:
        # print(f"Warning: Channel {channel_id} has an odd-sized data block, truncating the last byte.")
        data_block = data_block[:-1]

    # Assuming the data is stored as big-endian 16-bit integers
    num_samples = len(data_block) // 2  # Each sample is 2 bytes
    data_format = f">{num_samples}H"  # '>' stands for big-endian, 'H' stands for 16-bit unsigned integer

    # Unpack the data in big-endian format
    channel_data = struct.unpack(data_format, data_block)

    # Print the first few unpacked values in hexadecimal for debugging
    # print(f"First few unpacked values for channel {channel_id}: {[hex(val) for val in channel_data[:10]]}")

    return np.array(channel_data)


def apply_calibration(raw_data, calib_data, channel_id=0):
    """
    Apply calibration to raw 16-bit force measurements.

    Args:
        raw_data: A numpy array of raw 16-bit measurements for all channels.
        calib_data: A dictionary where each key is the channel_id and contains calibration coefficients.
        channel_id: The ID of the channel to calibrate (default 0).

    Returns:
        A numpy array of calibrated force measurements.
    """
    calibrated_data = np.zeros_like(raw_data, dtype=np.float64)

    value1 = calib_data[channel_id]["value1"]
    value2 = calib_data[channel_id]["value2"]

    # Apply the calibration formula to each sample in the channel
    calibrated_data = value2 * (raw_data - value1) / 1000

    return calibrated_data


def parse_all_channels(raw_data_content, calib_data, num_channels=5):
    """
    Parse all channels and combine the data into a single array.

    Args:
        raw_data_content: The raw data content as bytes.
        num_channels: The number of channels to parse (default 4).

    Returns:
        A NumPy array containing the parsed data for all channels.
    """
    all_channel_data = []
    min_samples = None

    # Parse each channel and track the minimum number of samples
    for channel_id in range(num_channels):
        raw_data = parse_channel_data(raw_data_content, channel_id)
        channel_data = apply_calibration(raw_data, calib_data, channel_id)
        all_channel_data.append(channel_data)
        if min_samples is None or len(channel_data) < min_samples:
            min_samples = len(channel_data)

    # Truncate all channels to the length of the shortest one
    truncated_channel_data = [channel[:min_samples] for channel in all_channel_data]

    # Stack all channels together (transpose so that each row is a sample, each column is a channel)
    combined_data = np.vstack(truncated_channel_data).T
    return combined_data  # Since force sensors have a 16-bit resolution, the values are between 0 and 65535


def print_hex(data_block, label):
    """
    Print the data block in hexadecimal for debugging.

    Args:
        data_block: The data block as a byte string.
        label: A label to display before the hex representation.

    Returns:
        None
    """
    hex_representation = " ".join(f"{byte:02x}" for byte in data_block)
    print(f"{label} (hex): {hex_representation}")


def print_parsed_data(parsed_header, force_data, sample_rate=500) -> None:
    """
    Print the parsed header information and a small portion of the force data.

    Args:
        parsed_header: The parsed header information as a dictionary.
        force_data: The parsed force data as a NumPy array.
        sample_rate: The sample rate used for acquisition (default 500 Hz).

    Returns:
        None
    """
    # Display the parsed header
    print("Header Information:")
    for key, value in parsed_header.items():
        print(f"{key}: {value}")

    # Display a small portion of the force data (first 10 samples)
    print("\nSampled Force Data (First 10 samples):")
    for i in range(min(10, len(force_data))):
        print(
            f"Sample {i}: Channel 1: {force_data[i][0]:.6f}, Channel 2: {force_data[i][1]:.6f}, "
            f"Channel 3: {force_data[i][2]:.6f}, Channel 4: {force_data[i][3]:.6f}"
        )

    print(f"\nTotal samples: {len(force_data)}")
    print(f"Acquisition duration: {len(force_data) / sample_rate:.2f} seconds")


def line_plot(ax, x, y, title, xlabel, ylabel):
    """
    Helper function to create a line plot.

    Args:
        ax (matplotlib.axes.Axes): Axes object to plot on.
        x (array-like): Data for x-axis.
        y (array-like): Data for y-axis.
        title (str): Title of the plot.
        xlabel (str): Label for x-axis.
        ylabel (str): Label for y-axis.
    """
    ax.plot(x, y, linestyle="-")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True)


def plot_force_histogram(data):
    """
    Plots the force histogram showing CoP distributions colored by different parameters.

    Args:
        data (dict): Dictionary containing data arrays.
        file_name (str): Name of the file to save the plot.
        dataset_output_directory (str): Directory where the plot will be saved.
    """
    fig = plt.figure(figsize=(11, 11))
    gs = gridspec.GridSpec(3, 1)

    # Plot CoP Force Distribution
    ax0 = fig.add_subplot(gs[0, 0])
    scatter_plot(
        ax=ax0,
        x=data["CoP_X"],
        y=data["CoP_Y"],
        c=np.abs(data["F_tot"]),
        title="CoP (X-Y) Force Distribution",
        xlabel="CoP X (m)",
        ylabel="CoP Y (m)",
        cmap="inferno",
        cbar_label="Total Force (kN)",
        equal_axis=True,
    )

    # Plot CoP Velocity Distribution
    ax1 = fig.add_subplot(gs[1, 0])
    scatter_plot(
        ax=ax1,
        x=data["CoP_X"],
        y=data["CoP_Y"],
        c=np.abs(data["CoP_vel"]),
        title="CoP (X-Y) Velocity Distribution",
        xlabel="CoP X (m)",
        ylabel="CoP Y (m)",
        cmap="plasma",
        cbar_label="Velocity (m/s)",
        equal_axis=True,
    )

    # Plot CoP Power Distribution
    ax2 = fig.add_subplot(gs[2, 0])
    scatter_plot(
        ax=ax2,
        x=data["CoP_X"],
        y=data["CoP_Y"],
        c=np.abs(data["P_tot"]),
        title="CoP (X-Y) Power Distribution",
        xlabel="CoP X (m)",
        ylabel="CoP Y (m)",
        cmap="viridis",
        cbar_label="Total Power (kW)",
        equal_axis=True,
    )

    plt.tight_layout(pad=3.0)
    plt.show()


def scatter_plot(
    ax, x, y, c, title, xlabel, ylabel, cmap, cbar_label, equal_axis=False
):
    """
    Helper function to create a scatter plot with a colorbar.

    Args:
        ax (matplotlib.axes.Axes): Axes object to plot on.
        x (array-like): Data for x-axis.
        y (array-like): Data for y-axis.
        c (array-like): Data for color mapping.
        title (str): Title of the plot.
        xlabel (str): Label for x-axis.
        ylabel (str): Label for y-axis.
        cmap (str): Colormap to use.
        cbar_label (str): Label for the colorbar.
        equal_axis (bool): Whether to set equal aspect ratio.
    """
    scatter = ax.scatter(x, y, marker=".", c=c, cmap=cmap)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if equal_axis:
        ax.axis("equal")
    ax.grid(True)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label(cbar_label)


def plot_force_data(parsed_header, force_data, ref_data, sample_rate=500) -> None:
    """
    Plot the force data for all channels.

    Args:
        parsed_header: The parsed header information as a dictionary.
        force_data: The parsed force data as a NumPy array.
        sample_rate: The sample rate used for acquisition (default 500 Hz).

    Returns:
        None
    """
    time = (
        np.arange(force_data.shape[0]) / sample_rate
    )  # Generate time axis based on sample rate

    fig = plt.figure(figsize=(11, 11))
    gs = gridspec.GridSpec(5, 1)

    # Plot Force
    ax0 = fig.add_subplot(gs[0, 0])
    line_plot(
        ax=ax0,
        x=time,
        y=force_data[:, 0],
        title="Channel 0",
        xlabel="Time (s)",
        ylabel="F (kN)",
    )
    ax1 = fig.add_subplot(gs[1, 0])
    line_plot(
        ax=ax1,
        x=time,
        y=force_data[:, 1],
        title="Channel 1",
        xlabel="Time (s)",
        ylabel="F (kN)",
    )
    ax2 = fig.add_subplot(gs[2, 0])
    line_plot(
        ax=ax2,
        x=time,
        y=force_data[:, 2],
        title="Channel 2",
        xlabel="Time (s)",
        ylabel="F (kN)",
    )

    ax3 = fig.add_subplot(gs[3, 0])
    line_plot(
        ax=ax3,
        x=time,
        y=force_data[:, 3],
        title="Channel 3",
        xlabel="Time (s)",
        ylabel="F (kN)",
    )

    ax4 = fig.add_subplot(gs[4, 0])
    line_plot(
        ax=ax4,
        x=time,
        y=force_data[:, 4],
        title="Channel 4",
        xlabel="Time (s)",
        ylabel="???",
    )

    plt.tight_layout()
    plt.show()

    fig = plt.figure(figsize=(11, 11))
    gs = gridspec.GridSpec(2, 1)

    # Plot Force
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.plot(time, force_data[:, 0] + force_data[:, 3], linestyle="-")
    ax0.plot(time, force_data[:, 1] + force_data[:, 2], linestyle="-")
    ax0.plot(time, ref_data["F_left_kN"], linestyle="-")
    ax0.plot(time, ref_data["F_right_kN"], linestyle="-")
    ax0.set_title("Force L/R over Time")
    ax0.set_xlabel("Time (s)")
    ax0.set_ylabel("F (kN)")
    ax0.grid(True)
    ax1 = fig.add_subplot(gs[1, 0])
    line_plot(
        ax=ax1,
        x=time,
        y=force_data[:, 0] + force_data[:, 1] + force_data[:, 2] + force_data[:, 3],
        title="Total force over Time",
        xlabel="Time (s)",
        ylabel="F (kN)",
    )

    plt.tight_layout()
    plt.show()


def compute_CoP(force_data, sensor_positions, sample_rate=500, cutoff_freq=10.0):
    """
    Compute the Center of Pressure (CoP) from force data and sensor positions.

    Args:
        force_data (np.ndarray): Array of shape (N, 4) containing force data for 4 sensors.
        sensor_positions (np.ndarray): Array of shape (4, 2) containing x, y positions of each sensor.
        sample_rate (int): Sample rate in Hz (default 500).
        cutoff_freq (float): Cutoff frequency for the lowpass Butterworth filter in Hz (default 10.0).
            The default value of 10 Hz is based on biomechanics literature for filtering raw force
            plate data (Winter, 2009, "Biomechanics and Motor Control of Human Movement"). This
            frequency effectively removes high-frequency noise while preserving the physiologically
            relevant force signals. For reference:
            - Force plate data: 10-15 Hz is typical
            - CoP trajectories: 3-7 Hz is typical
            - Postural sway (using inverted pendulum model): 0.5-2 Hz

    Returns:
        np.ndarray: Array of shape (N, 2) containing the filtered CoP coordinates.
    """
    # Forward-backward Butterworth filter
    b, a = signal.butter(N=4, Wn=cutoff_freq, btype="lowpass", fs=sample_rate)

    forces = 0 * force_data  # shape (N, 4)
    forces[:, 0] = signal.filtfilt(b, a, force_data[:, 0])
    forces[:, 1] = signal.filtfilt(b, a, force_data[:, 1])
    forces[:, 2] = signal.filtfilt(b, a, force_data[:, 2])
    forces[:, 3] = signal.filtfilt(b, a, force_data[:, 3])
    total_force = np.sum(forces, axis=1, keepdims=True)  # shape (N, 1)

    # Prevent division by zero
    total_force[total_force < 1e-3] = 1e-3

    # Compute CoP
    CoP = np.dot(forces, sensor_positions) / total_force  # shape (N, 2)

    # Forward-backward Butterworth filter
    # b, a = signal.butter(N=1, Wn=150, btype="lowpass", fs=sample_rate)

    # # # Lag compensation using forward-backward filtering
    # CoP_X_f = signal.filtfilt(b, a, CoP[:, 0])
    # CoP_Y_f = signal.filtfilt(b, a, CoP[:, 1])

    return CoP  # np.column_stack((CoP_X_f, CoP_Y_f))


# shape (N, 2)
def cost_function(params, force_data, CoP_ref, sample_rate=500, cutoff_freq=10.0):
    """
    Cost function for sensor position calibration.

    Args:
        params (np.ndarray): Flattened array of sensor positions (length 8).
        force_data (np.ndarray): Array of shape (N, 4) containing force data.
        CoP_ref (np.ndarray): Reference CoP data of shape (N, 2).
        sample_rate (int): Sample rate in Hz (default 500).
        cutoff_freq (float): Cutoff frequency for filtering in Hz (default 10.0).

    Returns:
        np.ndarray: Flattened residuals between computed and reference CoP.
    """
    # params should be length 8
    sensor_positions = params.reshape((4, 2))
    CoP_computed = compute_CoP(force_data, sensor_positions, sample_rate, cutoff_freq)
    border = 100
    residuals = (
        CoP_computed[border:-border, ...] - CoP_ref[border:-border, ...]
    ).flatten()
    return residuals


def calibrate_sensor_positions(plot_result=False, sample_rate=500, cutoff_freq=10.0):
    """
    Calibrate sensor positions using reference CoP data from multiple trials.

    Args:
        plot_result (bool): Whether to plot the results (default False).
        sample_rate (int): Sample rate in Hz (default 500).
        cutoff_freq (float): Cutoff frequency for filtering in Hz (default 10.0).
            See compute_CoP documentation for guidance on selecting appropriate values.

    Returns:
        np.ndarray: Optimized sensor positions array of shape (4, 2).
    """

    ref_path = files("data.calibration_data.ref")
    mes_path = files("data.calibration_data.mes")
    ref_file = [ref_path.joinpath(f"{i}.csv") for i in range(5)]
    mes_file = [mes_path.joinpath(f"{i}.mld") for i in range(5)]

    # Lists to accumulate data across all trials
    force_data_list = []
    cop_ref_list = []

    for idx, (ref, mes) in enumerate(zip(ref_file, mes_file)):
        # Load reference data
        ref_data = read_csv_data(ref)

        # Parse force data
        parsed_header, force_data = read_leonardo_file(mes, num_channels=5)

        # (Optional) Inspect or plot each file’s data individually
        # print_parsed_data(parsed_header, force_data)
        # plot_force_data(parsed_header, force_data, ref_data)

        # Keep only 4 channels for CoP calculations (0..3).
        # Channel 4 might not be relevant for the CoP or is unknown usage.
        force_4ch = force_data[:, 0:4]

        # Build reference CoP for this dataset (convert cm -> m)
        CoP_ref = np.array([ref_data["CoF_X_cm"], ref_data["CoF_Y_cm"]]).T / 100

        # We must ensure force_4ch.shape[0] == CoP_ref.shape[0]
        # If there's slight mismatch, you may want to trim or interpolate data
        n = min(force_4ch.shape[0], CoP_ref.shape[0])
        border = 100
        shift = 14
        force_4ch = force_4ch[border : n - border]
        CoP_ref = CoP_ref[border + shift : n - border + shift]

        force_data_list.append(force_4ch)
        cop_ref_list.append(CoP_ref)

    # Concatenate all runs/trials
    force_data = np.concatenate(force_data_list, axis=0)  # shape (N_total, 4)
    CoP_ref = np.concatenate(cop_ref_list, axis=0)  # shape (N_total, 2)

    # Initial guesses for sensor positions (flattened array)
    dx_initial = 0.7125  # Distance between sensors in cm (identified from the data)
    dy_initial = 0.7125  # Distance between sensors in cm (identified from the data)
    initial_guess = np.array(
        [
            0.0,
            dy_initial,  # Sensor 0
            dx_initial,
            dy_initial,  # Sensor 1
            dx_initial,
            0.0,  # Sensor 2
            0.0,
            0.0,  # Sensor 3
        ]
    )

    # Bounds for sensor positions
    lower_bounds = np.array([0.0, 0.0] * 4)
    upper_bounds = np.array([0.88, 0.88] * 4)

    result = optimize.least_squares(
        cost_function,
        x0=initial_guess,
        args=(force_data, CoP_ref, sample_rate, cutoff_freq),
        bounds=(lower_bounds, upper_bounds),
        method="trf",
        tr_solver="exact",
        loss="linear",
        max_nfev=1000,
        verbose=2,
    )

    optimized_params = result.x
    sensor_positions_opt = optimized_params.reshape((4, 2))

    # 3) Plot CoP with the new, unified sensor positions
    if plot_result:
        for idx, (fdata, cref) in enumerate(zip(force_data_list, cop_ref_list)):
            # Recompute CoP with final optimized sensor positions
            CoP_data = compute_CoP(fdata, sensor_positions_opt, sample_rate, cutoff_freq)

            plot_CoP(
                CoP_data,
                cop_ref_list[idx],
                sample_rate=sample_rate,
                title_suffix=f"(Dataset #{idx} with Reference)",
            )

    return sensor_positions_opt


def plot_CoP(CoP_data, ref_data, sample_rate=500, title_suffix=""):
    time = np.arange(CoP_data.shape[0]) / sample_rate
    CoP_norm = np.sqrt(CoP_data[:, 0] ** 2 + CoP_data[:, 1] ** 2)
    CoP_vel = np.gradient(CoP_norm, 1.0 / sample_rate)

    fig = plt.figure(figsize=(10, 8))
    gs = gridspec.GridSpec(2, 1)

    ax0 = fig.add_subplot(gs[0, 0])
    scatter = ax0.scatter(
        CoP_data[:, 0], CoP_data[:, 1], c=np.abs(CoP_vel), cmap="viridis", marker="."
    )
    ax0.set_title(f"CoP (X-Y) {title_suffix}")
    ax0.set_xlabel("CoP X (m)")
    ax0.set_ylabel("CoP Y (m)")
    ax0.axis("equal")
    ax0.grid(True)
    cbar = plt.colorbar(scatter, ax=ax0)
    cbar.set_label("Velocity (m/s)")

    # Plot reference if available
    if ref_data is not None:
        # Convert ref CoF from cm to m
        ax0.scatter(
            ref_data[:, 0], ref_data[:, 1], c="red", label="Ref CoF", marker="."
        )
        ax0.legend()

    ax1 = fig.add_subplot(gs[1, 0])
    line_plot(
        ax1, time, CoP_vel, f"CoP Velocity {title_suffix}", "Time (s)", "Vel (m/s)"
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    # Perform calibration once using the entire dataset
    sensor_positions_optimized = calibrate_sensor_positions()
    print("Optimized Sensor Positions (m):\n", sensor_positions_optimized)
