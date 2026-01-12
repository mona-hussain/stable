#
# Copyright(c) 2026 Mona Y. Hussain. Licensed under the MIT License <http://opensource.org/licenses/MIT>.
#
# pyright: reportMissingImports=false, reportMissingModuleSource=false

import glob
import matplotlib

# matplotlib.use("Agg")
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.figure import Figure
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Ellipse
from matplotlib.projections.polar import PolarAxes
from sklearn.decomposition import PCA
from scipy import signal
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation
import logging
from rich.console import Console
from tqdm import tqdm
import sys
from typing import Any, Dict, List, Tuple, cast
from scipy.signal import savgol_filter, find_peaks
from scipy.stats import gaussian_kde
from sklearn.neighbors import KernelDensity


def log_base(x, base: float = 10.0):
    return np.log(x) / np.log(base)


def print_info():
    stable = """
    Mona Y. Hussain proudly presents:
    
    #######################################################################################################################################
    
       SSSSSSSSSSSSSSS TTTTTTTTTTTTTTTTTTTTTTT         AAA               BBBBBBBBBBBBBBBBB   LLLLLLLLLLL             EEEEEEEEEEEEEEEEEEEEEE
     SS:::::::::::::::ST:::::::::::::::::::::T        A:::A              B::::::::::::::::B  L:::::::::L             E::::::::::::::::::::E
    S:::::SSSSSS::::::ST:::::::::::::::::::::T       A:::::A             B::::::BBBBBB:::::B L:::::::::L             E::::::::::::::::::::E
    S:::::S     SSSSSSST:::::TT:::::::TT:::::T      A:::::::A            BB:::::B     B:::::BLL:::::::LL             EE::::::EEEEEEEEE::::E
    S:::::S            TTTTTT  T:::::T  TTTTTT     A:::::::::A             B::::B     B:::::B  L:::::L                 E:::::E       EEEEEE
    S:::::S                    T:::::T            A:::::A:::::A            B::::B     B:::::B  L:::::L                 E:::::E             
     S::::SSSS                 T:::::T           A:::::A A:::::A           B::::BBBBBB:::::B   L:::::L                 E::::::EEEEEEEEEE   
      SS::::::SSSSS            T:::::T          A:::::A   A:::::A          B:::::::::::::BB    L:::::L                 E:::::::::::::::E   
        SSS::::::::SS          T:::::T         A:::::A     A:::::A         B::::BBBBBB:::::B   L:::::L                 E:::::::::::::::E   
           SSSSSS::::S         T:::::T        A:::::AAAAAAAAA:::::A        B::::B     B:::::B  L:::::L                 E::::::EEEEEEEEEE   
                S:::::S        T:::::T       A:::::::::::::::::::::A       B::::B     B:::::B  L:::::L                 E:::::E             
                S:::::S        T:::::T      A:::::AAAAAAAAAAAAA:::::A      B::::B     B:::::B  L:::::L         LLLLLL  E:::::E       EEEEEE
    SSSSSSS     S:::::S      TT:::::::TT   A:::::A             A:::::A   BB:::::BBBBBB::::::BLL:::::::LLLLLLLLL:::::LEE::::::EEEEEEEE:::::E
    S::::::SSSSSS:::::S      T:::::::::T  A:::::A               A:::::A  B:::::::::::::::::B L::::::::::::::::::::::LE::::::::::::::::::::E
    S:::::::::::::::SS       T:::::::::T A:::::A                 A:::::A B::::::::::::::::B  L::::::::::::::::::::::LE::::::::::::::::::::E
     SSSSSSSSSSSSSSS         TTTTTTTTTTTAAAAAAA                   AAAAAAABBBBBBBBBBBBBBBBB   LLLLLLLLLLLLLLLLLLLLLLLLEEEEEEEEEEEEEEEEEEEEEE
                                                                                                                                       
    #######################################################################################################################################
    
    ###############################       Sway Toolkit for Analysis of Balance Laboratory Experiments       ###############################
    
    #######################################################################################################################################
    """
    print(stable)


def _polar_subplot(fig: Figure, *args: Any, **kwargs: Any) -> PolarAxes:
    """Create a polar subplot with proper typing."""

    kwargs["polar"] = True
    axis = fig.add_subplot(*args, **kwargs)
    return cast(PolarAxes, axis)


def _marker_style(marker: MarkerStyle | str) -> MarkerStyle:
    """Normalize marker inputs for scatter/plot APIs."""

    if isinstance(marker, MarkerStyle):
        return marker
    return MarkerStyle(marker)


def plot_mse_results(
    mse_results: Dict[str, Dict[str, Any]], output_directory: str
) -> None:
    """Render multiscale entropy curves."""

    os.makedirs(output_directory, exist_ok=True)

    for key, summary in mse_results.items():
        scales = np.asarray(summary.get("scales", []), dtype=float)
        values = np.asarray(summary.get("values", []), dtype=float)
        if scales.size == 0 or values.size == 0:
            logging.warning("MSE entry '%s' missing data; skipping.", key)
            continue

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(scales, values, marker="o", linestyle="-", linewidth=1.4)
        ax.set_xlabel("Scale Factor τ")
        ax.set_ylabel("Sample Entropy")
        ax.set_title(f"Multiscale Entropy – {key.replace('mse_', '')}")
        ax.grid(True)
        fig.tight_layout()
        save_plot(fig, output_directory, key, "pdf")


def plot_fourier_results(
    fourier_quantities: Dict[str, Dict[str, Any]],
    output_directory: str,
    fft_freq_max: float | None = None,
    fft_db_range: tuple[float, float] = (-80.0, 20.0),
    spectro_freq_max: float = 50.0,
    cmap: str = "viridis",
) -> None:
    """Render FFT, STFT, and coherence diagnostics emitted by the spectral pipeline."""

    os.makedirs(output_directory, exist_ok=True)

    for key, payload in fourier_quantities.items():
        if key.startswith("FFT_"):
            freq = np.asarray(payload.get("F(Hz)", []), dtype=float)
            amp_db = np.asarray(payload.get("AMP(Db)", []), dtype=float)
            phase = np.asarray(payload.get("PHI(Rad)", []), dtype=float)
            if freq.size == 0 or amp_db.size == 0:
                logging.warning("FFT entry '%s' missing data; skipping.", key)
                continue

            if fft_freq_max is not None:
                mask = freq <= float(fft_freq_max)
                freq = freq[mask]
                amp_db = amp_db[mask]
                if phase.size:
                    phase = phase[mask]

            fig, ax1 = plt.subplots(figsize=(8, 4))
            ax1.plot(freq, amp_db, lw=1.4)
            ax1.set_ylim(*fft_db_range)
            ax1.set_xlabel("Frequency [Hz]")
            ax1.set_ylabel("Amplitude [dB]")
            ax1.grid(True, which="both", ls="--", alpha=0.4)

            if phase.size:
                ax2 = ax1.twinx()
                ax2.plot(freq, phase, color="tab:orange", alpha=0.7, lw=1.0)
                ax2.set_ylabel("Phase [rad]")

            fig.tight_layout()
            save_plot(fig, output_directory, key, "pdf")
            continue

        if key.startswith("STFT_"):
            times = np.asarray(payload.get("T(s)", []), dtype=float)
            freqs = np.asarray(payload.get("F(Hz)", []), dtype=float)
            magnitude = np.asarray(payload.get("AMP(Db)", []), dtype=float)
            if times.size == 0 or freqs.size == 0 or magnitude.size == 0:
                logging.warning("STFT entry '%s' missing data; skipping.", key)
                continue

            fig, ax = plt.subplots(figsize=(8, 4))
            pcm = ax.pcolormesh(
                times,
                freqs,
                magnitude,
                shading="auto",
                cmap=cmap,
            )
            cbar = fig.colorbar(pcm, ax=ax, pad=0.02)
            cbar.set_label("Magnitude [dB]")
            ax.set_xlabel("Time [s]")
            ax.set_ylabel("Frequency [Hz]")
            ax.set_ylim(0, spectro_freq_max)
            fig.tight_layout()
            save_plot(fig, output_directory, key, "pdf")
            continue

        if key.startswith("COHERENCE_"):
            freq = np.asarray(payload.get("F(Hz)", []), dtype=float)
            coherence = np.asarray(payload.get("Cxy", []), dtype=float)
            if freq.size == 0 or coherence.size == 0:
                logging.warning("Coherence entry '%s' missing data; skipping.", key)
                continue

            fig, ax = plt.subplots(figsize=(8, 3.5))
            ax.semilogy(freq, coherence, lw=1.4)
            ax.set_xlabel("Frequency [Hz]")
            ax.set_ylabel("Coherence")
            ax.set_ylim(1e-3, 1.0)
            ax.grid(True, which="both", ls="--", alpha=0.4)
            fig.tight_layout()
            save_plot(fig, output_directory, key, "pdf")


def plot_psd_results(
    psd_results: Dict[str, Dict[str, Any]], output_directory: str
) -> None:
    """Visualise power spectral density diagnostics produced by the spectral pipeline."""

    os.makedirs(output_directory, exist_ok=True)

    for key, summary in psd_results.items():
        freq = np.asarray(summary.get("F(Hz)", []), dtype=float)
        density = np.asarray(summary.get("SPTRL_DST(U^2/Hz)", []), dtype=float)
        if freq.size == 0 or density.size == 0:
            logging.warning(
                "PSD entry '%s' is missing frequency or density data; skipping.", key
            )
            continue

        freq_percentiles = np.asarray(summary.get("F_PCN(Hz)", []), dtype=float)
        mpf = summary.get("MPF(Hz)")
        fmax = summary.get("F_MAX(Hz)")

        # Restrict to the canonical sway band [0, 20] Hz for better readability.
        mask = (freq >= 0.0) & (freq <= 20.0)
        if mask.any():
            freq = freq[mask]
            density = density[mask]

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.loglog(freq, density, linewidth=2)
        ax.set_xlabel("Frequency [Hz]")
        ax.set_ylabel("Spectral Density [U²/Hz]")
        ax.set_title(f"Power Spectral Density – {key.replace('PSD_', '')}")
        ax.grid(True, which="both", ls="-")

        ymax = float(np.nanmax(density)) if density.size else np.nan

        def _maybe_plot_freq_line(
            value: Any, style: str, label: str, color: str = "tab:red"
        ) -> None:
            if value is None:
                return
            try:
                val = float(value)
            except (TypeError, ValueError):
                return
            if not np.isfinite(val):
                return
            ax.axvline(val, linestyle=style, color=color, linewidth=1.4, label=label)

        if np.isfinite(ymax) and freq_percentiles.size >= 96:
            _maybe_plot_freq_line(
                freq_percentiles[50],
                style="--",
                label=f"F₅₀ = {freq_percentiles[50]:.2f} Hz",
                color="tab:blue",
            )
            _maybe_plot_freq_line(
                freq_percentiles[95],
                style="--",
                label=f"F₉₅ = {freq_percentiles[95]:.2f} Hz",
                color="tab:green",
            )

        _maybe_plot_freq_line(
            mpf, style="--", label=f"MPF = {float(mpf):.2f} Hz" if mpf else "MPF"
        )
        _maybe_plot_freq_line(
            fmax, style=":", label=f"Fₘₐₓ = {float(fmax):.2f} Hz" if fmax else "Fₘₐₓ"
        )

        ax.legend(loc="best", framealpha=0.6)
        fig.tight_layout()
        save_plot(fig, output_directory, key, "pdf")


def plot_dfa_results(
    dfa_results: Dict[str, Dict[str, Any]],
    output_directory: str,
    logBase: float = np.e,
) -> None:
    """Plot frequency-specific DFA results for proprioceptive and vestibular bands."""

    os.makedirs(output_directory, exist_ok=True)

    for key, payload in dfa_results.items():
        proprio = payload.get("proprioception")
        vestib = payload.get("vestibular")
        if proprio is None or vestib is None:
            logging.warning(
                "DFA entry '%s' missing proprioception/vestibular data; skipping.", key
            )
            continue

        n_prop = np.asarray(proprio.get("window_sizes", []), dtype=float)
        F_prop = np.asarray(proprio.get("fluctuations", []), dtype=float)
        n_vest = np.asarray(vestib.get("window_sizes", []), dtype=float)
        F_vest = np.asarray(vestib.get("fluctuations", []), dtype=float)

        if n_prop.size == 0 or F_prop.size == 0 or n_vest.size == 0 or F_vest.size == 0:
            logging.warning(
                "DFA entry '%s' contains empty fluctuation data; skipping.", key
            )
            continue

        hurst_prop = float(np.squeeze(proprio.get("hurst", np.nan)))
        intercept_prop = float(np.squeeze(proprio.get("hurst_intercept", np.nan)))
        hurst_vest = float(np.squeeze(vestib.get("hurst", np.nan)))
        intercept_vest = float(np.squeeze(vestib.get("hurst_intercept", np.nan)))

        freq_prop = proprio.get("frequency_range_hz") or (np.nan, np.nan)
        freq_vest = vestib.get("frequency_range_hz") or (np.nan, np.nan)

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.scatter(
            n_prop,
            F_prop,
            s=24,
            marker=MarkerStyle("o"),
            color="#1f77b4",
            alpha=0.6,
            label=f"Proprioception ({freq_prop[0]:.1f}-{freq_prop[1]:.1f} Hz)",
        )
        ax.scatter(
            n_vest,
            F_vest,
            s=24,
            marker=MarkerStyle("+"),
            color="#ff7f0e",
            alpha=0.6,
            label=f"Vestibular ({freq_vest[0]:.1f}-{freq_vest[1]:.1f} Hz)",
        )

        def _dfa_fit(
            window_sizes: np.ndarray, hurst: float, intercept: float
        ) -> np.ndarray:
            if not np.isfinite(hurst) or not np.isfinite(intercept):
                return np.full_like(window_sizes, np.nan, dtype=float)
            return (window_sizes**hurst) * (logBase**intercept)

        n_prop_fit = np.linspace(n_prop.min(), n_prop.max(), 200)
        n_vest_fit = np.linspace(n_vest.min(), n_vest.max(), 200)

        ax.plot(
            n_prop_fit,
            _dfa_fit(n_prop_fit, hurst_prop, intercept_prop),
            linestyle="--",
            color="#1f77b4",
            linewidth=2,
            label=f"Fit Proprioception: H = {hurst_prop:.2f}",
        )
        ax.plot(
            n_vest_fit,
            _dfa_fit(n_vest_fit, hurst_vest, intercept_vest),
            linestyle="--",
            color="#ff7f0e",
            linewidth=2,
            label=f"Fit Vestibular: H = {hurst_vest:.2f}",
        )

        ax.set_title(f"Detrended Fluctuation Analysis – {key.replace('dfa_', '')}")
        ax.set_xlabel("Window Size n")
        ax.set_ylabel("F(n)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="both", ls="-")
        ax.legend(loc="best")

        fig.tight_layout()
        save_plot(fig, output_directory, key, "pdf")


def plot_dfa_ac_results(
    dfa_results: Dict[str, Dict[str, Any]],
    output_directory: str,
    logBase: float = np.e,
) -> None:
    """Visualise DFA-AC following Fig. 5 (Fluctuation, S-G derivative, KDE)."""

    os.makedirs(output_directory, exist_ok=True)

    for key, payload in dfa_results.items():
        n_corr = np.asarray(payload.get("window_sizes", []), dtype=float).ravel()
        F_vals = np.asarray(payload.get("fluctuations", []), dtype=float).ravel()
        if n_corr.size == 0 or F_vals.size == 0:
            logging.warning("DFA-AC entry '%s' missing data; skipping.", key)
            continue

        # Positive finite mask
        m = (n_corr > 0) & (F_vals > 0) & np.isfinite(F_vals)
        n_corr = n_corr[m]
        F_vals = F_vals[m]
        if n_corr.size < 8:
            logging.warning(
                "DFA-AC entry '%s' has insufficient samples; skipping.", key
            )
            continue

        x = log_base(n_corr, base=logBase)
        y = log_base(F_vals, base=logBase)

        # Uniform resampling in x (as in the paper) for S-G differentiation
        M = max(64, min(512, int(len(x) * 8)))
        x_uniform = np.linspace(x.min(), x.max(), M)
        y_uniform = np.interp(x_uniform, x, y)
        dx = x_uniform[1] - x_uniform[0]

        # Window lengths (odd). Use analysis payload if present.
        wl_payload = payload.get("sg_window_lengths")
        if wl_payload is not None and len(wl_payload) > 0:
            window_lengths = [
                int(w)
                for w in np.asarray(wl_payload).ravel()
                if int(w) % 2 == 1 and int(w) >= 5 and int(w) <= M
            ]
        else:
            window_lengths = [w for w in (7, 11, 15, 19, 23, 27) if w <= M]

        # Derivatives by window length
        d1_list: List[np.ndarray] = []
        for wl in window_lengths:
            try:
                d1 = savgol_filter(
                    y_uniform, window_length=wl, polyorder=3, deriv=1, delta=dx
                )
                d1_list.append(d1)
            except ValueError:
                continue

        if not d1_list:
            logging.warning(
                "DFA-AC entry '%s': unable to compute SG derivatives; skipping.", key
            )
            continue

        # KDE per width (triangular kernel) on common derivative grid
        d_all = np.concatenate([d for d in d1_list])
        dmin, dmax = float(np.min(d_all)), float(np.max(d_all))
        kde_y = np.linspace(dmin, dmax, 300)
        pdfs = []
        for d1 in d1_list:
            n_pts = len(d1)
            sigma = float(np.std(d1, ddof=1))
            if not np.isfinite(sigma) or sigma <= 0:
                sigma = 0.1
            bandwidth = sigma * (n_pts ** (-1 / 5))
            try:
                kde = KernelDensity(kernel="linear", bandwidth=bandwidth)
                kde.fit(d1.reshape(-1, 1))
                pdf = np.exp(kde.score_samples(kde_y.reshape(-1, 1)))
            except Exception:
                hist, edges = np.histogram(
                    d1, bins=50, range=(dmin, dmax), density=True
                )
                centers = 0.5 * (edges[:-1] + edges[1:])
                pdf = np.interp(kde_y, centers, hist)
            pdfs.append(pdf)

        avg_pdf = np.mean(np.stack(pdfs, axis=0), axis=0)

        # Use analysis-provided thresholds and crossovers when available
        thresholds = np.asarray(
            payload.get("derivative_thresholds", []), dtype=float
        ).ravel()
        crossovers = np.asarray(payload.get("crossovers", []), dtype=float).ravel()
        if thresholds.size == 0 or crossovers.size == 0:
            # Re-derive thresholds from KDE valleys between tallest peaks
            peak_idx, _ = find_peaks(avg_pdf)
            if peak_idx.size >= 2:
                heights = avg_pdf[peak_idx]
                order = np.argsort(heights)[::-1]
                p1, p2 = sorted([peak_idx[order[0]], peak_idx[order[1]]])
                valley = np.argmin(avg_pdf[p1 : p2 + 1]) + p1
                thresholds = np.array([kde_y[valley]])
                # Map to crossover on median derivative curve
                mid = len(d1_list) // 2
                idx = int(np.argmin(np.abs(d1_list[mid] - thresholds[0])))
                x_c = float(x_uniform[idx])
                crossovers = np.array([float(logBase**x_c)])
            else:
                thresholds = np.array([float(np.median(d_all))])
                mid = len(d1_list) // 2
                idx = int(np.argmin(np.abs(d1_list[mid] - thresholds[0])))
                x_c = float(x_uniform[idx])
                crossovers = np.array([float(logBase**x_c)])

        # Prepare segment slopes (from analysis if provided)
        segs = payload.get("segments") or []
        segment_slopes = [float(s.get("slope", np.nan)) for s in segs if "slope" in s]
        if not segment_slopes and crossovers.size > 0:
            # compute two segments around crossover as fallback
            idx_c = int(np.argmin(np.abs(n_corr - crossovers[0])))
            bounds = [0, idx_c, len(n_corr) - 1]
            for i in range(2):
                lo, hi = bounds[i], bounds[i + 1]
                if hi - lo + 1 >= 4:
                    coef = np.polyfit(x[lo : hi + 1], y[lo : hi + 1], 1)
                    segment_slopes.append(float(coef[0]))

        # Convert crossovers to log domain for plotting
        x_cross = [log_base(np.array([c]), base=logBase)[0] for c in crossovers]

        # --- Build Fig.5-like panels ---
        fig, axs = plt.subplots(1, 3, figsize=(18, 5))

        # (a) Fluctuation function with vertical lines at s_c and piecewise fits
        axs[0].plot(x, y, "o", ms=3, alpha=0.7, label="F(s)")
        for xc in x_cross:
            axs[0].axvline(x=xc, color="k", linestyle=":", linewidth=1.5, alpha=0.8)

        # Optionally draw piecewise segments if provided
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        if segs:
            for i, seg in enumerate(segs):
                lo, hi = seg["start_index"], seg["end_index"]
                xs = x[lo : hi + 1]
                ys = y[lo : hi + 1]
                coef = np.polyfit(xs, ys, 1)
                axs[0].plot(
                    xs,
                    np.poly1d(coef)(xs),
                    "--",
                    color=colors[i % len(colors)],
                    linewidth=2,
                )

        axs[0].set_xlabel(f"log_{logBase:g}(s)")
        axs[0].set_ylabel(f"log_{logBase:g}(F(s))")
        axs[0].set_title("Fluctuation Function")
        axs[0].grid(True)

        # (b) S-G filtering: derivative vs log s for multiple widths
        for wl, d1 in zip(window_lengths, d1_list):
            axs[1].plot(x_uniform, d1, label=f"w={wl}", alpha=0.7)
        for xc in x_cross:
            axs[1].axvline(x=xc, color="k", linestyle=":", linewidth=1.5, alpha=0.8)
        # Horizontal lines at segment slopes (alpha-hat)
        for i, slope in enumerate(segment_slopes):
            axs[1].axhline(
                y=slope, color="magenta", linestyle="--", alpha=0.7, linewidth=1.5
            )
        axs[1].set_xlabel(f"log_{logBase:g}(s)")
        axs[1].set_ylabel("1st derivative coefficient")
        axs[1].set_title("S-G filtering")
        axs[1].legend(fontsize="small")
        axs[1].grid(True)

        # (c) KDE of derivative
        for pdf in pdfs:
            axs[2].plot(pdf, kde_y, "-", linewidth=1, alpha=0.6)
        axs[2].plot(avg_pdf, kde_y, "b-", linewidth=2, alpha=0.8, label="KDE avg")
        # Horizontal lines at alphas and thresholds
        for slope in segment_slopes:
            axs[2].axhline(
                y=slope, color="magenta", linestyle="--", linewidth=1.5, alpha=0.7
            )
        for dthr in np.asarray(thresholds).ravel():
            axs[2].axhline(
                y=float(dthr), color="k", linestyle=":", linewidth=1.5, alpha=0.8
            )
        axs[2].set_xlabel("Density")
        axs[2].set_ylabel("1st derivative coefficient")
        axs[2].set_title("KDE")
        axs[2].legend()
        axs[2].grid(True)

        fig.tight_layout()
        save_plot(fig, output_directory, key, "pdf")
        plt.close(fig)


def plot_ofsca_results(ofsca_results: Dict[str, Any], output_directory: str):
    """
    Plots FS-OFSCA results with:
    - A half-polar contour plot of F(θ, r) with overlaid scaled H(θ) and radial lines
      at theta_min and theta_max.
    - A Cartesian plot of H vs. θ with markers at points of minimum and maximum H.

    Args:
        ofsca_results (dict): Results from the _full_ofsca function.
        output_directory (str): Directory to save the plots as PDF.
    """
    for key, result in ofsca_results.items():
        angles = np.asarray(result.get("angles_rad", []), dtype=float).flatten()
        if angles.size == 0:
            print(f"Warning: No angle data for key {key}. Skipping.")
            continue

        hurst_array = np.asarray(result.get("hurst", []), dtype=float).flatten()
        if hurst_array.size == 0:
            print(f"Warning: No Hurst data for key {key}. Skipping.")
            continue

        if hurst_array.shape[0] != angles.shape[0]:
            print(
                f"Warning: Hurst array length {hurst_array.shape[0]} does not match angle count {angles.shape[0]} for key {key}. Skipping."
            )
            continue

        window_sizes_list = result.get("window_sizes", [])
        fluctuations = result.get("fluctuations", [])
        if not window_sizes_list or not fluctuations:
            print(f"Warning: Missing fluctuation data for key {key}. Skipping.")
            continue

        window_sizes = np.asarray(window_sizes_list[0], dtype=float).flatten()
        if window_sizes.size == 0:
            print(f"Warning: Empty window sizes for key {key}. Skipping.")
            continue

        consistent_windows = all(
            np.array_equal(np.asarray(ws).flatten(), window_sizes)
            for ws in window_sizes_list
        )

        z_matrix: np.ndarray | None = None
        theta_grid: np.ndarray | None = None
        r_grid: np.ndarray | None = None
        if consistent_windows:
            try:
                z_matrix = np.vstack(
                    [np.asarray(f, dtype=float).flatten() for f in fluctuations]
                ).T
            except ValueError:
                print(
                    f"Warning: Unable to stack fluctuation data for key {key}. Skipping."
                )
                continue
            theta_grid, r_grid = np.meshgrid(angles, window_sizes)

        hurst_std_value: float | None = None
        hurst_std_raw = result.get("hurst_std")
        if hurst_std_raw is not None:
            try:
                hurst_std_value = float(hurst_std_raw)
            except (TypeError, ValueError):
                hurst_std_value = None

        idx_min = int(np.argmin(hurst_array))
        idx_max = int(np.argmax(hurst_array))
        theta_min = float(angles[idx_min])
        theta_max = float(angles[idx_max])
        # Optional principal component orientations (90° offsets)
        principal = result.get("principal") or {}
        theta_comp_max = principal.get("theta_component_max")
        theta_comp_min = principal.get("theta_component_min")
        H_min = float(hurst_array[idx_min])
        H_max = float(hurst_array[idx_max])

        fig = plt.figure(figsize=(14, 6))

        ax_polar = _polar_subplot(fig, 1, 2, 1)
        ax_polar.set_thetalim(0.0, np.pi)
        ax_polar.set_title(f"Half-Polar Contour\n{key}", fontsize=14)

        if z_matrix is not None and theta_grid is not None and r_grid is not None:
            contour_levels = 15
            cf = ax_polar.contourf(
                theta_grid,
                r_grid,
                z_matrix,
                levels=contour_levels,
                cmap="viridis",
                alpha=0.8,
            )
            cbar = fig.colorbar(cf, ax=ax_polar, pad=0.1, shrink=0.9)
            cbar.set_label("F(θ, r)", fontsize=12)
        else:
            ax_polar.text(
                0.5,
                0.5,
                "Contour Not Available",
                transform=ax_polar.transAxes,
                ha="center",
                va="center",
                fontsize=12,
                color="red",
            )

        max_r = float(np.max(window_sizes)) if window_sizes.size else 1.0
        max_H = H_max if hurst_array.size > 0 else 1e-6
        scale_factor = max_r / max_H if max_H != 0 else 1.0
        ax_polar.plot(
            angles,
            hurst_array * scale_factor,
            color="red",
            marker="o",
            linestyle="--",
            markersize=4,
            label="Scaled H",
        )

        for theta_val, color, lbl in [
            (theta_min, "blue", "θ_min"),
            (theta_max, "green", "θ_max"),
        ]:
            ax_polar.plot(
                [theta_val, theta_val],
                [0, max_r],
                color=color,
                linestyle=":",
                linewidth=2,
                label=lbl,
            )

        # Show 90°-offset component orientations if available
        if isinstance(theta_comp_max, (int, float)) and np.isfinite(theta_comp_max):
            ax_polar.plot(
                [theta_comp_max, theta_comp_max],
                [0, max_r],
                color="magenta",
                linestyle="-.",
                linewidth=2,
                label=r"θ_component(min) = θ̂_min + 90°",
            )
        if isinstance(theta_comp_min, (int, float)) and np.isfinite(theta_comp_min):
            ax_polar.plot(
                [theta_comp_min, theta_comp_min],
                [0, max_r],
                color="orange",
                linestyle="-.",
                linewidth=2,
                label=r"θ_component(max) = θ̂_max + 90°",
            )

        ax_polar.legend(loc="upper right", fontsize=10)

        if hurst_std_value is not None and not np.isnan(hurst_std_value):
            ax_polar.text(
                0.05,
                0.95,
                f"σ_H = {hurst_std_value:.3f}",
                transform=ax_polar.transAxes,
                ha="left",
                va="top",
                fontsize=10,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
            )

        ax_cart = fig.add_subplot(1, 2, 2)
        ax_cart.set_title(f"H vs. θ\n{key}", fontsize=14)
        ax_cart.plot(angles, hurst_array, "o-", color="blue", label="H(θ)")
        ax_cart.axvline(theta_min, color="blue", linestyle="--", alpha=0.7)
        ax_cart.axvline(theta_max, color="green", linestyle="--", alpha=0.7)
        # 90°-offset component orientations
        if isinstance(theta_comp_max, (int, float)) and np.isfinite(theta_comp_max):
            ax_cart.axvline(theta_comp_max, color="magenta", linestyle="-.", alpha=0.8)
        if isinstance(theta_comp_min, (int, float)) and np.isfinite(theta_comp_min):
            ax_cart.axvline(theta_comp_min, color="orange", linestyle="-.", alpha=0.8)
        ax_cart.plot(
            [theta_min],
            [H_min],
            marker="*",
            markersize=12,
            color="blue",
            markeredgecolor="black",
            linestyle="none",
        )
        ax_cart.plot(
            [theta_max],
            [H_max],
            marker="*",
            markersize=12,
            color="green",
            markeredgecolor="black",
            linestyle="none",
        )
        ax_cart.text(
            theta_min,
            H_min,
            f"θ_min={theta_min:.2f}",
            color="blue",
            va="bottom",
            ha="left",
            fontsize=12,
            fontweight="bold",
        )
        ax_cart.text(
            theta_max,
            H_max,
            f"θ_max={theta_max:.2f}",
            color="green",
            va="top",
            ha="right",
            fontsize=12,
            fontweight="bold",
        )
        # Add small legend entries for component lines if present
        if isinstance(theta_comp_max, (int, float)) and np.isfinite(theta_comp_max):
            ax_cart.plot(
                [], [], color="magenta", linestyle="-.", label="θ_component(max)"
            )
        if isinstance(theta_comp_min, (int, float)) and np.isfinite(theta_comp_min):
            ax_cart.plot(
                [], [], color="orange", linestyle="-.", label="θ_component(min)"
            )
        ax_cart.set_xlabel("Theta (radians)", fontsize=12)
        ax_cart.set_ylabel("Hurst Exponent H", fontsize=12)
        ax_cart.legend(fontsize=10)
        ax_cart.grid(True)

        fig.tight_layout()
        save_plot(fig, output_directory, key, "pdf")


def auto_offset_angle(theta, offset=0.25, theta_tol=0.1):
    """
    Returns an angular offset for text placement.
    - If theta is very small (< theta_tol), shift text to the right (positive offset).
    - If theta is close to pi (i.e., > pi - theta_tol), shift text to the left (negative offset).
    Otherwise, no offset (or a smaller offset).
    """
    # half polar goes from 0 to pi
    if theta < theta_tol:
        return offset
    else:
        return -offset


def _draw_polar_cursor(
    ax: PolarAxes,
    theta: float,
    r0: float,
    r1: float,
    color: str,
    label: str | None = None,
    alpha: float = 0.75,
    lw: float = 5.0,
) -> None:
    """Draw a radial cursor on a polar axis using annotate.

    - Uses data coordinates (theta, radius) for start/end.
    - Adds a single legend handle if `label` is provided (invisible proxy line).
    - Guards against invalid radii (e.g., 0 on log-scale) by clamping to epsilon.
    """
    if not (isinstance(theta, (int, float)) and np.isfinite(theta)):
        return
    # If an angle looks like degrees (e.g., > 2π by a margin, but ≤ 360), convert to radians
    theta_val = float(theta)
    if abs(theta_val) > (2 * np.pi + 1.0) and abs(theta_val) <= 360.0 + 1e-6:
        theta_val = float(np.deg2rad(theta_val % 360.0))
    # Clamp radii to a small positive epsilon to avoid issues on log r-scale
    eps = 1e-12
    r0c = (
        float(max(r0, eps))
        if isinstance(r0, (int, float)) and np.isfinite(r0)
        else None
    )
    r1c = (
        float(max(r1, eps))
        if isinstance(r1, (int, float)) and np.isfinite(r1)
        else None
    )
    if r0c is None or r1c is None:
        return

    ax.annotate(
        "",
        xy=(theta_val, r1c),
        xytext=(theta_val, r0c),
        arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, alpha=alpha),
        zorder=10,
    )
    if label:
        # Invisible proxy for legend
        ax.plot(
            [theta_val, theta_val],
            [r0c, r0c],
            color=color,
            lw=lw,
            alpha=0.0,
            label=label,
        )


def _curved_shift(
    ax: PolarAxes,
    th0: float,
    th1: float,
    r_arc: float,
    color: str,
    *,
    alpha: float = 0.6,
    label_text: str | None = None,
) -> None:
    """Draw a circular arc arrow on a polar axis from th0 → th1.

    - The arc follows a constant radius r_arc.
    - A small arrow head is drawn at the end, aligned with the tangent.
    - Optionally places a label near the arc midpoint; if not provided, uses +90°/−90° heuristic.
    """

    def _wrap_angle(delta: float) -> float:
        return (delta + np.pi) % (2 * np.pi) - np.pi

    # Validate inputs
    if not (
        isinstance(th0, (int, float))
        and isinstance(th1, (int, float))
        and isinstance(r_arc, (int, float))
    ):
        return
    if not (np.isfinite(th0) and np.isfinite(th1) and np.isfinite(r_arc)):
        return

    # Determine shortest angular difference
    d = _wrap_angle(float(th1) - float(th0))
    if d == 0:
        return

    # Sample the arc
    npts = max(12, int(40 * abs(d) / np.pi))
    thetas = np.linspace(float(th0), float(th0) + d, npts)
    r_arc = float(max(r_arc, 1e-12))  # guard for log scale
    rs = np.full_like(thetas, r_arc)

    # Draw arc body
    ax.plot(
        thetas,
        rs,
        color=color,
        lw=3.0,
        solid_capstyle="round",
        zorder=9,
        alpha=alpha,
    )

    # Arrow head near the end
    head_dtheta = np.sign(d) * min(abs(d) * 0.25, np.deg2rad(12))
    th_pre = float(th1) - head_dtheta
    ax.annotate(
        "",
        xy=(float(th1), r_arc),
        xytext=(th_pre, r_arc),
        arrowprops=dict(arrowstyle="-|>", lw=3.0, color=color, alpha=alpha),
        zorder=10,
    )

    # Label at arc midpoint
    th_mid = float(th0) + d / 2.0
    r_lbl = r_arc * 1.08
    if label_text is None:
        label_text = "+90°" if abs(d - (np.pi / 2)) < abs(d + (np.pi / 2)) else "−90°"
    ax.text(
        th_mid,
        r_lbl,
        label_text,
        color=color,
        fontsize=10,
        fontweight="bold",
        ha="center",
        va="center",
        alpha=alpha,
    )


def plot_fsofsca_ac_results_concentric_half_rings(fsofsca_results, output_directory):
    """
    Creates a single figure with two subplots (both polar half-rings):

      1) Left Subplot: FsOFSCA results for F(n) in concentric half-rings
      2) Right Subplot: FsOFSCA results for H (Hurst exponent) in concentric half-rings

    For each key in 'fsofsca_results', we generate one figure. In each subplot:
      - The inner ring corresponds to the Proprioception data.
      - The outer ring corresponds to the Vestibular data, offset radially outward.
      - We plot radial lines for θ_min and θ_max, determined by argmin / argmax of H.
      - We place small text labels near those radial lines, using 'auto_offset_angle'
        to shift them so they don't overlap.

    Args:
        fsofsca_results (dict):
            A dictionary where each key (e.g. 'some_label') maps to a tuple containing
            the relevant arrays for FsOFSCA. Typically:
               (
                   n_proprioception, F_proprioception,
                   f_min_proprioception, f_max_proprioception,
                   H_proprioception, H_intercept_proprioception,
                   n_vestibular, F_vestibular,
                   f_min_vestibular, f_max_vestibular,
                   H_vestibular, H_intercept_vestibular,
                   d_theta
               )
            We expect:
               - F_proprioception, F_vestibular to be lists-of-arrays for the
                 fluctuation function.
               - H_proprioception, H_vestibular to be arrays (or lists) of H values
                 with length = number_of_angles.
               - d_theta is the angular increment in [0..π].

        output_directory (str):
            Path to the folder where figures are saved.
    """

    # Helper function to find min and max angles from an array of values.
    def get_theta_min_max(angles, values):
        if len(values) == 0:
            return 0.0, 0.0
        idx_min = np.argmin(values)
        idx_max = np.argmax(values)
        return angles[idx_min], angles[idx_max]

    for key, result in fsofsca_results.items():
        (
            corrected_window_sizes,  # list of arrays (one per angle)
            F_list,  # list of fluctuation function arrays (one per angle)
            f_min,
            f_max,
            crossover_estimates,  # list of estimated crossover scales (one per angle)
            d_theta,
        ) = result

        n_angles_total = len(crossover_estimates)
        angles = np.array([i * d_theta for i in range(n_angles_total)])

        # We assume that the window sizes (radii) are the same for all angles.
        # (If not, one might average or interpolate them to a common grid.)
        if len(corrected_window_sizes) == 0:
            continue
        common_r = np.array(corrected_window_sizes[0], dtype=float)
        contour_levels = len(common_r)

        # Build 2D grids for the F(n) contour plot.
        # Stack each fluctuation function F(n) (assumed to be same length) column-wise.
        z_matrix_F = np.vstack(F_list).T  # shape: (#window sizes, #angles)

        # Identify ring geometry for plotting.
        max_r = np.max(common_r)
        min_r = np.min(common_r)
        gap = 0.25 * max_r
        # For this single-domain version, we plot only one ring.

        # Determine angles for min and max crossover scales.
        theta_min, theta_max = get_theta_min_max(angles, np.array(crossover_estimates))

        # Create the figure with 2 subplots side by side.
        fig = plt.figure(figsize=(12, 6))
        fig.suptitle(
            f"FS-OFSCA_AC Results: {key}", fontsize=16, fontweight="bold", y=0.95
        )

        # LEFT SUBPLOT: Fluctuation Function F(n)
        ax_left = _polar_subplot(fig, 1, 2, 1)
        ax_left.set_thetalim(0.0, np.pi)
        ax_left.set_rscale("log")
        ax_left.set_title("Fluctuation Function F(n)", fontsize=14, y=0.85)

        # Create a polar meshgrid for contour plotting.
        theta_grid, r_grid = np.meshgrid(angles, common_r)
        cf = ax_left.contourf(
            theta_grid,
            r_grid,
            z_matrix_F,
            levels=contour_levels,
            cmap="viridis",
            alpha=0.9,
        )

        # Highlight the angles corresponding to min and max crossover scales.
        ax_left.plot(
            [theta_min, theta_min],
            [min_r, max_r],
            color="lime",
            linestyle="-",
            linewidth=3,
            alpha=0.8,
        )
        ax_left.plot(
            [theta_max, theta_max],
            [min_r, max_r],
            color="deeppink",
            linestyle="-",
            linewidth=3,
            alpha=0.8,
        )
        # Draw curved shift arcs (+90° offsets) and corresponding component cursors
        theta_comp_min = (theta_min + np.pi / 2.0) % np.pi
        theta_comp_max = (theta_max + np.pi / 2.0) % np.pi
        r_arc_left = float(np.median(common_r))
        try:
            _curved_shift(
                ax_left,
                theta_min,
                theta_comp_min,
                r_arc_left + r_arc_left / 4.0,
                "lime",
                alpha=0.6,
            )
            _curved_shift(
                ax_left,
                theta_max,
                theta_comp_max,
                r_arc_left - r_arc_left / 4.0,
                "deeppink",
                alpha=0.6,
            )
        except Exception:
            pass
        _draw_polar_cursor(
            ax_left,
            theta_comp_max,
            float(min_r),
            float(max_r),
            "deeppink",
            r"θ_2",
            0.5,
            3.0,
        )
        _draw_polar_cursor(
            ax_left,
            theta_comp_min,
            float(min_r),
            float(max_r),
            "lime",
            r"θ_1",
            0.5,
            3.0,
        )
        cb_left = fig.colorbar(cf, ax=ax_left, orientation="horizontal", pad=0.1)
        cb_left.set_label("F(n) Value")
        ax_left.grid(False)

        # RIGHT SUBPLOT: Estimated Crossover Scale vs. Angle
        ax_right = _polar_subplot(fig, 1, 2, 2)
        ax_right.set_thetalim(0.0, np.pi)
        ax_right.set_rscale("log")
        ax_right.set_title("Estimated Crossover Scale", fontsize=14, y=0.85)

        # Plot the crossover scale as a function of angle.
        ax_right.plot(
            angles, crossover_estimates, "o-", color="tab:blue", label="Crossover scale"
        )

        # Mark the min and max crossover points.
        ax_right.plot(
            [theta_min, theta_min],
            [min(crossover_estimates), max(crossover_estimates)],
            color="lime",
            linestyle="--",
            linewidth=3,
            alpha=0.8,
        )
        ax_right.plot(
            [theta_max, theta_max],
            [min(crossover_estimates), max(crossover_estimates)],
            color="deeppink",
            linestyle="--",
            linewidth=3,
            alpha=0.8,
        )

        # Annotate the min and max angles.
        ax_right.text(
            theta_min,
            np.mean(crossover_estimates),
            r"$\theta_{\min}$",
            ha="center",
            va="center",
            fontweight="bold",
        )
        ax_right.text(
            theta_max,
            np.mean(crossover_estimates),
            r"$\theta_{\max}$",
            ha="center",
            va="center",
            fontweight="bold",
        )

        # Curved shift arcs and cursors for the crossover polar as well
        rmin_right = (
            float(np.nanmin(crossover_estimates)) if len(crossover_estimates) else 1.0
        )
        rmax_right = (
            float(np.nanmax(crossover_estimates)) if len(crossover_estimates) else 1.0
        )
        r_arc_right = (
            float(np.nanmedian(crossover_estimates))
            if len(crossover_estimates)
            else 1.0
        )
        try:
            _curved_shift(
                ax_right,
                theta_min,
                theta_comp_min,
                max(r_arc_right, 1e-12) * 1.05,
                "lime",
                alpha=0.6,
            )
            _curved_shift(
                ax_right,
                theta_max,
                theta_comp_max,
                max(r_arc_right, 1e-12) * 0.95,
                "deeppink",
                alpha=0.6,
            )
        except Exception:
            pass
        _draw_polar_cursor(
            ax_right,
            theta_comp_max,
            rmin_right,
            rmax_right,
            "deeppink",
            r"θ_2",
            0.5,
            3.0,
        )
        _draw_polar_cursor(
            ax_right,
            theta_comp_min,
            rmin_right,
            rmax_right,
            "lime",
            r"θ_1",
            0.5,
            3.0,
        )

        ax_right.legend(loc="upper right")
        ax_right.grid(False)
        cb_right = fig.colorbar(cf, ax=ax_right, orientation="horizontal", pad=0.1)
        cb_right.set_label("F(n) Value (for reference)")

        fig.tight_layout()
        # Save the figure using your existing utility function.
        save_plot(fig, output_directory, f"{key}_AC_F_and_X", "pdf")
        print(
            f"Plot saved for {key}: FS-OFSCA_AC results with automatic crossover detection."
        )


def plot_fsofsca_results_concentric_half_rings(
    fsofsca_results,
    output_directory,
    logBase: float = np.e,
):
    """
    Creates a single figure with four subplots arranged in a 2x2 grid:

      TOP ROW:
        1) Left Subplot: FsOFSCA results for F(n) (Proprioception and Vestibular)
        2) Right Subplot: FsOFSCA results for H (Proprioception and Vestibular)

      BOTTOM ROW (Global Data):
        3) Left Subplot: Global fluctuation function F_global with corresponding θ_min/θ_max
        4) Right Subplot: Global Hurst coefficient H_global with corresponding θ_min/θ_max

    Args:
        fsofsca_results (dict):
            A dictionary where each key maps to a data payload generated by
            ``_frequency_specific_ofsca``. Each payload is expected to be a
            dictionary with keys such as ``angles_rad``, ``delta_theta``, and the
            band-specific entries ``global``, ``proprioception``, and
            ``vestibular``. Each band entry should contain ``window_sizes``,
            ``fluctuations``, ``hurst``, ``hurst_intercept``, and optional
            metadata like ``frequency_range_hz``. Older tuple-based payloads are
            still supported for backward compatibility.
        output_directory (str):
            Path to the folder where figures are saved.
    """

    def _coerce_freq_range(freq: Any) -> tuple[float, float]:
        if freq is None:
            return (float("nan"), float("nan"))
        try:
            low, high = freq
        except (TypeError, ValueError):  # Not iterable / wrong arity
            return (float("nan"), float("nan"))
        try:
            return (float(low), float(high))
        except (TypeError, ValueError):
            return (float("nan"), float("nan"))

    def _ensure_array_list(seq: Any) -> list[np.ndarray]:
        if seq is None:
            return []
        arrays: list[np.ndarray] = []
        for item in seq:
            arrays.append(np.asarray(item, dtype=float).ravel())
        return arrays

    def _align_band(
        hurst: np.ndarray,
        intercept: np.ndarray,
        window_sizes: list[np.ndarray],
        fluctuations: list[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
        lengths = [len(window_sizes), len(fluctuations), hurst.size]
        if intercept.size:
            lengths.append(intercept.size)
        valid_len = min(lengths) if lengths and min(lengths) > 0 else 0
        if valid_len == 0:
            return (
                np.asarray([], dtype=float),
                np.asarray([], dtype=float),
                [],
                [],
            )

        hurst = hurst[:valid_len]
        if intercept.size == 0:
            intercept = np.full(valid_len, np.nan, dtype=float)
        elif intercept.size < valid_len:
            intercept = np.pad(
                intercept[:valid_len],
                (0, valid_len - intercept.size),
                mode="constant",
                constant_values=np.nan,
            )
        else:
            intercept = intercept[:valid_len]

        window_sizes = window_sizes[:valid_len]
        fluctuations = fluctuations[:valid_len]
        return hurst, intercept, window_sizes, fluctuations

    for key, payload in fsofsca_results.items():
        angles_full = np.asarray([], dtype=float)
        d_theta = float("nan")

        if isinstance(payload, dict):
            angles_full = np.asarray(
                payload.get("angles_rad", []), dtype=float
            ).flatten()
            d_theta = float(payload.get("delta_theta", np.nan))

            # Optional principal orientations (90° offsets) provided by analysis
            _principal = payload.get("principal") or {}
            comp_prop = _principal.get("proprioception") or {}
            comp_vest = _principal.get("vestibular") or {}
            comp_global = _principal.get("global") or {}

            global_band = payload.get("global") or {}
            proprio_band = payload.get("proprioception") or {}
            vestib_band = payload.get("vestibular") or {}

            n_global = _ensure_array_list(global_band.get("window_sizes"))
            F_global = _ensure_array_list(global_band.get("fluctuations"))
            H_global = np.asarray(global_band.get("hurst", []), dtype=float).flatten()
            H_intercept_global = np.asarray(
                global_band.get("hurst_intercept", []), dtype=float
            ).flatten()

            n_proprioception = _ensure_array_list(proprio_band.get("window_sizes"))
            F_proprioception = _ensure_array_list(proprio_band.get("fluctuations"))
            H_proprioception = np.asarray(
                proprio_band.get("hurst", []), dtype=float
            ).flatten()
            H_intercept_proprioception = np.asarray(
                proprio_band.get("hurst_intercept", []), dtype=float
            ).flatten()
            freq_prop = _coerce_freq_range(proprio_band.get("frequency_range_hz"))

            n_vestibular = _ensure_array_list(vestib_band.get("window_sizes"))
            F_vestibular = _ensure_array_list(vestib_band.get("fluctuations"))
            H_vestibular = np.asarray(
                vestib_band.get("hurst", []), dtype=float
            ).flatten()
            H_intercept_vestibular = np.asarray(
                vestib_band.get("hurst_intercept", []), dtype=float
            ).flatten()
            freq_vest = _coerce_freq_range(vestib_band.get("frequency_range_hz"))

            f_min_proprioception, f_max_proprioception = freq_prop
            f_min_vestibular, f_max_vestibular = freq_vest
        else:
            # Legacy tuple payloads: no principal information
            comp_prop = {}
            comp_vest = {}
            comp_global = {}
            try:
                (
                    n_global,
                    F_global,
                    H_global,
                    H_intercept_global,
                    n_proprioception,
                    F_proprioception,
                    f_min_proprioception,
                    f_max_proprioception,
                    H_proprioception,
                    H_intercept_proprioception,
                    n_vestibular,
                    F_vestibular,
                    f_min_vestibular,
                    f_max_vestibular,
                    H_vestibular,
                    H_intercept_vestibular,
                    d_theta,
                ) = payload
            except ValueError:
                logging.error(
                    "FS-OFSCA entry '%s' has unexpected format; skipping.", key
                )
                continue

            n_global = _ensure_array_list(n_global)
            F_global = _ensure_array_list(F_global)
            H_global = np.asarray(H_global, dtype=float).flatten()
            H_intercept_global = np.asarray(H_intercept_global, dtype=float).flatten()

            n_proprioception = _ensure_array_list(n_proprioception)
            F_proprioception = _ensure_array_list(F_proprioception)
            H_proprioception = np.asarray(H_proprioception, dtype=float).flatten()
            H_intercept_proprioception = np.asarray(
                H_intercept_proprioception, dtype=float
            ).flatten()

            n_vestibular = _ensure_array_list(n_vestibular)
            F_vestibular = _ensure_array_list(F_vestibular)
            H_vestibular = np.asarray(H_vestibular, dtype=float).flatten()
            H_intercept_vestibular = np.asarray(
                H_intercept_vestibular, dtype=float
            ).flatten()

            f_min_proprioception = float(f_min_proprioception)
            f_max_proprioception = float(f_max_proprioception)
            f_min_vestibular = float(f_min_vestibular)
            f_max_vestibular = float(f_max_vestibular)

        (
            H_proprioception,
            H_intercept_proprioception,
            n_proprioception,
            F_proprioception,
        ) = _align_band(
            H_proprioception,
            H_intercept_proprioception,
            n_proprioception,
            F_proprioception,
        )
        H_vestibular, H_intercept_vestibular, n_vestibular, F_vestibular = _align_band(
            H_vestibular,
            H_intercept_vestibular,
            n_vestibular,
            F_vestibular,
        )
        H_global, H_intercept_global, n_global, F_global = _align_band(
            H_global,
            H_intercept_global,
            n_global,
            F_global,
        )

        if H_proprioception.size == 0 or not n_proprioception or not F_proprioception:
            logging.warning(
                "FS-OFSCA entry '%s' missing proprioception data; skipping.", key
            )
            continue
        if H_vestibular.size == 0 or not n_vestibular or not F_vestibular:
            logging.warning(
                "FS-OFSCA entry '%s' missing vestibular data; skipping.", key
            )
            continue
        if H_global.size == 0 or not n_global or not F_global:
            logging.warning("FS-OFSCA entry '%s' missing global data; skipping.", key)
            continue

        max_band_len = max(H_global.size, H_proprioception.size, H_vestibular.size)
        if angles_full.size == 0:
            if np.isfinite(d_theta):
                angles_full = np.array(
                    [i * d_theta for i in range(max_band_len)], dtype=float
                )
            else:
                angles_full = np.arange(max_band_len, dtype=float)

        def _angles_for_length(length: int) -> np.ndarray:
            if length == 0:
                return np.asarray([], dtype=float)
            if angles_full.size >= length:
                return angles_full[:length]
            if np.isfinite(d_theta):
                return np.array([i * d_theta for i in range(length)], dtype=float)
            return np.linspace(0.0, float(length - 1), num=length)

        angles_prop = _angles_for_length(H_proprioception.size)
        angles_vest = _angles_for_length(H_vestibular.size)
        angles_global = _angles_for_length(H_global.size)

        n_angles_prop = len(angles_prop)
        n_angles_vest = len(angles_vest)
        contour_levels = max(n_angles_prop, 1)

        if n_angles_prop == 0 or n_angles_vest == 0:
            logging.warning(
                "FS-OFSCA entry '%s' has zero-length angle arrays; skipping.", key
            )
            continue

        idx_min_prop = int(np.argmin(H_proprioception))
        idx_max_prop = int(np.argmax(H_proprioception))
        idx_min_vest = int(np.argmin(H_vestibular))
        idx_max_vest = int(np.argmax(H_vestibular))
        theta_min_prop, theta_max_prop = (
            angles_prop[idx_min_prop],
            angles_prop[idx_max_prop],
        )
        theta_min_vest, theta_max_vest = (
            angles_vest[idx_min_vest],
            angles_vest[idx_max_vest],
        )

        # Window sizes and polar grids for F data (assumes F_proprioception and F_vestibular are lists of arrays)
        window_sizes_prop = np.asarray(n_proprioception[0], dtype=float)
        window_sizes_vest = np.asarray(n_vestibular[0], dtype=float)
        if window_sizes_prop.size == 0 or window_sizes_vest.size == 0:
            logging.warning(
                "FS-OFSCA entry '%s' has empty window size arrays; skipping.", key
            )
            continue

        theta_grid_prop_F, r_grid_prop_F = np.meshgrid(angles_prop, window_sizes_prop)
        theta_grid_vest_F, r_grid_vest_F = np.meshgrid(angles_vest, window_sizes_vest)
        # 2D grids for H: repeat the 1D H values along the radial direction
        z_matrix_prop_H = np.repeat(
            H_proprioception[np.newaxis, :], len(window_sizes_prop), axis=0
        )
        z_matrix_vest_H = np.repeat(
            H_vestibular[np.newaxis, :], len(window_sizes_vest), axis=0
        )
        # 2D F data matrices from lists-of-arrays
        try:
            z_matrix_prop_F = (
                np.vstack(F_proprioception).T if F_proprioception else None
            )
        except ValueError as exc:
            logging.warning(
                "FS-OFSCA entry '%s' has inconsistent proprioception fluctuation lengths: %s",
                key,
                exc,
            )
            z_matrix_prop_F = None
        try:
            z_matrix_vest_F = np.vstack(F_vestibular).T if F_vestibular else None
        except ValueError as exc:
            logging.warning(
                "FS-OFSCA entry '%s' has inconsistent vestibular fluctuation lengths: %s",
                key,
                exc,
            )
            z_matrix_vest_F = None

        # Ring geometry (for offsetting vestibular ring)
        max_r_prop = np.max(r_grid_prop_F)
        min_r_prop = np.min(r_grid_prop_F)
        gap = 0.25 * max_r_prop
        vest_offset = max_r_prop + gap
        r_grid_vest_F_offset = r_grid_vest_F + vest_offset
        max_r_vest = np.max(r_grid_vest_F)
        max_r_vest_offset = vest_offset + max_r_vest

        # -------------------------------
        # Prepare Global Data (Row 2)
        # -------------------------------
        H_global = np.array(H_global, dtype=float).flatten()
        n_angles_global = len(H_global)
        angles_global = np.array([i * d_theta for i in range(n_angles_global)])
        idx_min_global = np.argmin(H_global)
        idx_max_global = np.argmax(H_global)
        theta_min_global, theta_max_global = (
            angles_global[idx_min_global],
            angles_global[idx_max_global],
        )
        window_sizes_global = np.asarray(n_global[0], dtype=float)
        if window_sizes_global.size == 0:
            logging.warning(
                "FS-OFSCA entry '%s' has empty global window sizes; skipping.", key
            )
            continue
        theta_grid_global_F, r_grid_global_F = np.meshgrid(
            angles_global, window_sizes_global
        )
        try:
            z_matrix_global_F = np.vstack(F_global).T if F_global else None
        except ValueError as exc:
            logging.warning(
                "FS-OFSCA entry '%s' has inconsistent global fluctuation lengths: %s",
                key,
                exc,
            )
            z_matrix_global_F = None
        z_matrix_global_H = np.repeat(
            H_global[np.newaxis, :], len(window_sizes_global), axis=0
        )
        r_min_global, r_max_global = np.min(r_grid_global_F), np.max(r_grid_global_F)

        # -------------------------------
        # Create Figure with 6 Subplots (3 rows x 2 columns)
        # -------------------------------
        fig = plt.figure(figsize=(16, 20), dpi=100)  # A4 size
        outer_grid = gridspec.GridSpec(
            nrows=2, ncols=1, height_ratios=[2, 1], hspace=0.05
        )
        gs = gridspec.GridSpec(
            nrows=3, ncols=2, height_ratios=[0.9, 0.9, 1.0], hspace=0.05, wspace=0.2
        )
        gs_polar = gridspec.GridSpecFromSubplotSpec(
            nrows=2, ncols=2, subplot_spec=outer_grid[0], hspace=-0.075, wspace=0.2
        )
        gs_linear = gridspec.GridSpecFromSubplotSpec(
            nrows=1, ncols=2, subplot_spec=outer_grid[1], wspace=0.2
        )

        fig.suptitle(f"FS-OFSCA Results: {key}", fontsize=16, fontweight="bold", y=0.98)

        # Row 1: Polar plots for Proprioception & Vestibular
        # (1,1) F(n) polar plot
        ax1 = _polar_subplot(fig, gs_polar[0, 0])
        ax1.set_thetalim(0.0, np.pi)
        ax1.set_rscale("log")
        ax1.set_title("F(n): Proprioception & Vestibular", fontsize=14, y=0.85)
        if z_matrix_prop_F is not None:
            ctf_prop = ax1.contourf(
                theta_grid_prop_F,
                r_grid_prop_F,
                z_matrix_prop_F,
                levels=contour_levels,
                cmap="Blues",
                alpha=0.9,
            )
        else:
            ctf_prop = None
        if z_matrix_vest_F is not None:
            ctf_vest = ax1.contourf(
                theta_grid_vest_F,
                r_grid_vest_F_offset,
                z_matrix_vest_F,
                levels=contour_levels,
                cmap="Oranges",
                alpha=0.9,
            )
        else:
            ctf_vest = None
        
        _draw_polar_cursor(
            ax1,
            theta_min_prop,
            min_r_prop,
            np.max(r_grid_prop_F),
            "lime",
            None,
            0.5,
            3.0,
        )
        _draw_polar_cursor(
            ax1,
            theta_max_prop,
            min_r_prop,
            np.max(r_grid_prop_F),
            "deeppink",
            None,
            0.5,
            3.0,
        )
        _draw_polar_cursor(
            ax1,
            theta_min_vest,
            vest_offset,
            max_r_vest_offset,
            "lime",
            None,
            0.5,
            3.0,
        )
        _draw_polar_cursor(
            ax1,
            theta_max_vest,
            vest_offset,
            max_r_vest_offset,
            "deeppink",
            None,
            0.5,
            3.0,
        )
        # Text labels (using auto_offset_angle assumed to be defined)
        offset_min_prop = auto_offset_angle(theta_min_prop)
        offset_max_prop = auto_offset_angle(theta_max_prop)
        offset_min_vest = auto_offset_angle(theta_min_vest)
        offset_max_vest = auto_offset_angle(theta_max_vest)
        r_label_prop = 1.2 * np.max(r_grid_prop_F)
        ax1.text(
            theta_min_prop + offset_min_prop,
            r_label_prop,
            r"$\theta_{\min}^{\mathrm{prop}}$",
            ha="center",
            va="center",
        )
        ax1.text(
            theta_max_prop + offset_max_prop,
            r_label_prop,
            r"$\theta_{\max}^{\mathrm{prop}}$",
            ha="center",
            va="center",
        )
        r_label_vest = np.max(r_grid_vest_F)
        ax1.text(
            theta_min_vest + 0.5 * offset_min_vest,
            r_label_vest,
            r"$\theta_{\min}^{\mathrm{vest}}$",
            ha="center",
            va="center",
        )
        ax1.text(
            theta_max_vest + 0.5 * offset_max_vest,
            r_label_vest,
            r"$\theta_{\max}^{\mathrm{vest}}$",
            ha="center",
            va="center",
        )
        if ctf_prop is not None:
            cb1 = fig.colorbar(
                ctf_prop, ax=ax1, extend="max", shrink=0.9, pad=0.025, location="bottom"
            )
            cb1.set_label("F(n) Proprioception")
        if ctf_vest is not None:
            cb2 = fig.colorbar(
                ctf_vest, ax=ax1, extend="max", shrink=0.9, pad=-0.2, location="bottom"
            )
            cb2.set_label("F(n) Vestibular")
        ax1.grid(False)

        # Curved arrows on polar to depict the ±90° shift between θ̂ and θ_component
        # Read component angles (may be None on legacy payloads)
        theta_comp_prop_max = (
            comp_prop.get("theta_component_max")
            if isinstance(comp_prop, dict)
            else None
        )
        theta_comp_prop_min = (
            comp_prop.get("theta_component_min")
            if isinstance(comp_prop, dict)
            else None
        )
        theta_comp_vest_max = (
            comp_vest.get("theta_component_max")
            if isinstance(comp_vest, dict)
            else None
        )
        theta_comp_vest_min = (
            comp_vest.get("theta_component_min")
            if isinstance(comp_vest, dict)
            else None
        )

        # Use module-level _curved_shift for arc arrows

        # Proprioception curved arrows
        r_arc_prop = float(np.median(window_sizes_prop))
        if isinstance(theta_comp_prop_min, (int, float)) and np.isfinite(
            theta_comp_prop_min
        ):
            _curved_shift(
                ax1,
                theta_min_prop,
                theta_comp_prop_min,
                r_arc_prop + r_arc_prop / 4,
                "lime",
            )  # red +90
        if isinstance(theta_comp_prop_max, (int, float)) and np.isfinite(
            theta_comp_prop_max
        ):
            _curved_shift(
                ax1,
                theta_max_prop,
                theta_comp_prop_max,
                r_arc_prop - r_arc_prop / 4,
                "deeppink",
            )  # green -90

        # Vestibular curved arrows (use offset radius band center)
        r_arc_vest = float(np.median(window_sizes_vest))
        if isinstance(theta_comp_vest_min, (int, float)) and np.isfinite(
            theta_comp_vest_min
        ):
            _curved_shift(
                ax1,
                theta_min_vest,
                theta_comp_vest_min,
                float(vest_offset + r_arc_vest + r_arc_vest / 4),
                "lime",
            )
        if isinstance(theta_comp_vest_max, (int, float)) and np.isfinite(
            theta_comp_vest_max
        ):
            _curved_shift(
                ax1,
                theta_max_vest,
                theta_comp_vest_max,
                float(vest_offset + r_arc_vest - r_arc_vest / 4),
                "deeppink",
            )

        _draw_polar_cursor(
            ax1,
            theta_comp_prop_max,
            min_r_prop,
            np.max(r_grid_prop_F),
            "deeppink",
            r"θ_2(prop)",
            0.75,
            5.0,
        )
        _draw_polar_cursor(
            ax1,
            theta_comp_prop_min,
            min_r_prop,
            np.max(r_grid_prop_F),
            "lime",
            r"θ_1(prop)",
            0.75,
            5.0,
        )
        _draw_polar_cursor(
            ax1,
            theta_comp_vest_max,
            vest_offset,
            max_r_vest_offset,
            "deeppink",
            r"θ_2(vest)",
            0.75,
            5.0,
        )
        _draw_polar_cursor(
            ax1,
            theta_comp_vest_min,
            vest_offset,
            max_r_vest_offset,
            "lime",
            r"θ_1(vest)",
            0.75,
            5.0,
        )

        # (1,2) H polar plot for Proprioception & Vestibular
        ax2 = _polar_subplot(fig, gs_polar[0, 1])
        ax2.set_thetalim(0.0, np.pi)
        ax2.set_rscale("log")
        ax2.set_title("H: Proprioception & Vestibular", fontsize=14, y=0.85)
        ctf_prop_H = ax2.contourf(
            theta_grid_prop_F,
            r_grid_prop_F,
            z_matrix_prop_H,
            levels=contour_levels,
            cmap="Blues",
            alpha=0.9,
        )
        ctf_vest_H = ax2.contourf(
            theta_grid_vest_F,
            r_grid_vest_F_offset,
            z_matrix_vest_H,
            levels=contour_levels,
            cmap="Oranges",
            alpha=0.9,
        )
     
        _draw_polar_cursor(
            ax2,
            theta_min_prop,
            min_r_prop,
            np.max(r_grid_prop_F),
            "lime",
            None,
            0.5,
            3.0,
        )
        _draw_polar_cursor(
            ax2,
            theta_max_prop,
            min_r_prop,
            np.max(r_grid_prop_F),
            "deeppink",
            None,
            0.5,
            3.0,
        )
        _draw_polar_cursor(
            ax2,
            theta_min_vest,
            vest_offset,
            max_r_vest_offset,
            "lime",
            None,
            0.5,
            3.0,
        )
        _draw_polar_cursor(
            ax2,
            theta_max_vest,
            vest_offset,
            max_r_vest_offset,
            "deeppink",
            None,
            0.5,
            3.0,
        )
        ax2.text(
            theta_min_prop + offset_min_prop,
            1.2 * np.max(r_grid_prop_F),
            r"$\theta_{\min}^{\mathrm{prop}}$",
            ha="center",
            va="center",
            fontweight="bold",
        )
        ax2.text(
            theta_max_prop + offset_max_prop,
            1.2 * np.max(r_grid_prop_F),
            r"$\theta_{\max}^{\mathrm{prop}}$",
            ha="center",
            va="center",
            fontweight="bold",
        )
        ax2.text(
            theta_min_vest + 0.5 * offset_min_vest,
            np.max(r_grid_vest_F),
            r"$\theta_{\min}^{\mathrm{vest}}$",
            ha="center",
            va="center",
        )
        ax2.text(
            theta_max_vest + 0.5 * offset_max_vest,
            np.max(r_grid_vest_F),
            r"$\theta_{\max}^{\mathrm{vest}}$",
            ha="center",
            va="center",
        )
        cb3 = fig.colorbar(
            ctf_prop_H, ax=ax2, extend="max", shrink=0.9, pad=0.025, location="bottom"
        )
        cb3.set_label("H Proprioception")
        cb4 = fig.colorbar(
            ctf_vest_H, ax=ax2, extend="max", shrink=0.9, pad=-0.2, location="bottom"
        )
        cb4.set_label("H Vestibular")
        ax2.grid(False)

        # Add curved shift arcs and component cursors on H polar as well
        try:
            r_arc_prop_h = float(np.median(window_sizes_prop))
            r_arc_vest_h = float(np.median(window_sizes_vest))
            if isinstance(theta_comp_prop_min, (int, float)) and np.isfinite(
                theta_comp_prop_min
            ):
                _curved_shift(
                    ax2,
                    theta_min_prop,
                    theta_comp_prop_min,
                    r_arc_prop_h + r_arc_prop_h / 4.0,
                    "lime",
                )
            if isinstance(theta_comp_prop_max, (int, float)) and np.isfinite(
                theta_comp_prop_max
            ):
                _curved_shift(
                    ax2,
                    theta_max_prop,
                    theta_comp_prop_max,
                    r_arc_prop_h - r_arc_prop_h / 4.0,
                    "deeppink",
                )
            if isinstance(theta_comp_vest_min, (int, float)) and np.isfinite(
                theta_comp_vest_min
            ):
                _curved_shift(
                    ax2,
                    theta_min_vest,
                    theta_comp_vest_min,
                    float(vest_offset + r_arc_vest_h + r_arc_vest_h / 4.0),
                    "lime",
                )
            if isinstance(theta_comp_vest_max, (int, float)) and np.isfinite(
                theta_comp_vest_max
            ):
                _curved_shift(
                    ax2,
                    theta_max_vest,
                    theta_comp_vest_max,
                    float(vest_offset + r_arc_vest_h - r_arc_vest_h / 4.0),
                    "deeppink",
                )
        except Exception:
            pass
        _draw_polar_cursor(
            ax2,
            theta_comp_prop_max,
            min_r_prop,
            np.max(r_grid_prop_F),
            "deeppink",
            r"θ_2(prop)",
            0.75,
            5.0,
        )
        _draw_polar_cursor(
            ax2,
            theta_comp_prop_min,
            min_r_prop,
            np.max(r_grid_prop_F),
            "lime",
            r"θ_1(prop)",
            0.75,
            5.0,
        )
        _draw_polar_cursor(
            ax2,
            theta_comp_vest_max,
            vest_offset,
            max_r_vest_offset,
            "deeppink",
            r"θ_2(vest)",
            0.75,
            5.0,
        )
        _draw_polar_cursor(
            ax2,
            theta_comp_vest_min,
            vest_offset,
            max_r_vest_offset,
            "lime",
            r"θ_1(vest)",
            0.75,
            5.0,
        )

        # Row 2: Polar plots for Global Data
        # (2,1) Global F(n) polar plot
        ax3 = _polar_subplot(fig, gs_polar[1, 0])
        ax3.set_thetalim(0.0, np.pi)
        ax3.set_rscale("log")
        ax3.set_title("Global F(n)", fontsize=14, y=0.85)
        if z_matrix_global_F is not None:
            ctf_global_F = ax3.contourf(
                theta_grid_global_F,
                r_grid_global_F,
                z_matrix_global_F,
                levels=contour_levels,
                cmap="Greens",
                alpha=0.9,
            )
        else:
            ctf_global_F = None

        _draw_polar_cursor(
            ax3,
            theta_min_global,
            r_min_global,
            np.max(r_grid_global_F),
            "lime",
            None,
            0.5,
            3.0,
        )
        _draw_polar_cursor(
            ax3,
            theta_max_global,
            r_min_global,
            np.max(r_grid_global_F),
            "deeppink",
            None,
            0.5,
            3.0,
        )
        offset_min_global = auto_offset_angle(theta_min_global)
        offset_max_global = auto_offset_angle(theta_max_global)
        r_label_global = 1.2 * r_max_global
        ax3.text(
            theta_min_global + offset_min_global,
            r_label_global,
            r"$\theta_{\min}^{\mathrm{global}}$",
            ha="center",
            va="center",
        )
        ax3.text(
            theta_max_global + offset_max_global,
            r_label_global,
            r"$\theta_{\max}^{\mathrm{global}}$",
            ha="center",
            va="center",
        )
        if ctf_global_F is not None:
            cb5 = fig.colorbar(
                ctf_global_F,
                ax=ax3,
                extend="max",
                shrink=0.9,
                pad=-0.1,
                location="bottom",
            )
            cb5.set_label("F(n) Global")
        ax3.grid(False)

        # Add curved shift arcs and component cursors on Global F(n) polar
        try:
            theta_comp_global_max = (
                comp_global.get("theta_component_max")
                if isinstance(comp_global, dict)
                else None
            )
            theta_comp_global_min = (
                comp_global.get("theta_component_min")
                if isinstance(comp_global, dict)
                else None
            )
            if not isinstance(theta_comp_global_max, (int, float)) or not np.isfinite(
                theta_comp_global_max
            ):
                theta_comp_global_max = (theta_min_global + np.pi / 2.0) % np.pi
            if not isinstance(theta_comp_global_min, (int, float)) or not np.isfinite(
                theta_comp_global_min
            ):
                theta_comp_global_min = (theta_max_global + np.pi / 2.0) % np.pi
            r_arc_global = float(np.median(window_sizes_global))
            _curved_shift(
                ax3,
                theta_min_global,
                theta_comp_global_min,
                r_arc_global + r_arc_global / 4.0,
                "lime",
            )
            _curved_shift(
                ax3,
                theta_max_global,
                theta_comp_global_max,
                r_arc_global - r_arc_global / 4.0,
                "deeppink",
            )
        except Exception:
            pass
        _draw_polar_cursor(
            ax3,
            theta_comp_global_max,
            r_min_global,
            np.max(r_grid_global_F),
            "deeppink",
            r"θ_2(global)",
            0.75,
            5.0,
        )
        _draw_polar_cursor(
            ax3,
            theta_comp_global_min,
            r_min_global,
            np.max(r_grid_global_F),
            "lime",
            r"θ_1(global)",
            0.75,
            5.0,
        )

        # (2,2) Global H polar plot
        ax4 = _polar_subplot(fig, gs_polar[1, 1])
        ax4.set_thetalim(0.0, np.pi)
        ax4.set_rscale("log")
        ax4.set_title("Global H", fontsize=14, y=0.85)
        ctf_global_H = ax4.contourf(
            theta_grid_global_F,
            r_grid_global_F,
            z_matrix_global_H,
            levels=contour_levels,
            cmap="Greens",
            alpha=0.9,
        )
        _draw_polar_cursor(
            ax4,
            theta_min_global,
            r_min_global,
            np.max(r_grid_global_F),
            "lime",
            None,
            0.5,
            3.0,
        )
        _draw_polar_cursor(
            ax4,
            theta_max_global,
            r_min_global,
            np.max(r_grid_global_F),
            "deeppink",
            None,
            0.5,
            3.0,
        )
        ax4.text(
            theta_min_global + offset_min_global,
            r_label_global,
            r"$\theta_{\min}^{\mathrm{global}}$",
            ha="center",
            va="center",
            fontweight="bold",
        )
        ax4.text(
            theta_max_global + offset_max_global,
            r_label_global,
            r"$\theta_{\max}^{\mathrm{global}}$",
            ha="center",
            va="center",
            fontweight="bold",
        )
        cb6 = fig.colorbar(
            ctf_global_H, ax=ax4, extend="max", shrink=0.9, pad=-0.1, location="bottom"
        )
        cb6.set_label("H Global")
        ax4.grid(False)

        # Add curved shift arcs and component cursors on Global H polar
        try:
            # reuse theta_comp_global_* computed above
            r_arc_global_h = float(np.median(window_sizes_global))
            _curved_shift(
                ax4,
                theta_min_global,
                theta_comp_global_min,
                r_arc_global_h + r_arc_global_h / 4.0,
                "lime",
            )
            _curved_shift(
                ax4,
                theta_max_global,
                theta_comp_global_max,
                r_arc_global_h - r_arc_global_h / 4.0,
                "deeppink",
            )
        except Exception:
            pass
        _draw_polar_cursor(
            ax4,
            theta_comp_global_max,
            r_min_global,
            np.max(r_grid_global_F),
            "deeppink",
            r"θ_2(global)",
            0.75,
            5.0,
        )
        _draw_polar_cursor(
            ax4,
            theta_comp_global_min,
            r_min_global,
            np.max(r_grid_global_F),
            "lime",
            r"θ_1(global)",
            0.75,
            5.0,
        )

        # Row 3: Extracted line plots (non-polar)
        # (3,1) F(n) vs Window Size for θₘᵢₙ and θₘₐₓ
        ax5 = fig.add_subplot(gs_linear[0, 0])
        proprioception_color_min = "#1f77b4"  # Pastel blue
        vestibular_color_min = "#ff7f0e"  # Pastel orange
        global_color_min = "#2ca02c"  # Pastel green
        proprioception_color_max = "#16537e"  # Pastel blue
        vestibular_color_max = "#b3590a"  # Pastel orange
        global_color_max = "#1f701f"  # Pastel green
        marker_min = _marker_style("+")  # for extreme corresponding to theta_min
        marker_max = _marker_style("x")  # for extreme corresponding to theta_max

        # --- For Proprioception ---
        # Extract the curves from the 2D F data matrices
        if z_matrix_prop_F is not None:
            F_prop_min = z_matrix_prop_F[:, idx_min_prop]
            F_prop_max = z_matrix_prop_F[:, idx_max_prop]

            # Scatter plots (markers not connected)
            ax5.scatter(
                window_sizes_prop,
                F_prop_min,
                s=20,
                marker=marker_min,
                color=proprioception_color_min,
                alpha=0.5,
                label=f"Prop min ({f_min_proprioception}-{f_max_proprioception}Hz)",
            )
            ax5.scatter(
                window_sizes_prop,
                F_prop_max,
                s=20,
                marker=marker_max,
                color=proprioception_color_max,
                alpha=0.5,
                label=f"Prop max ({f_min_proprioception}-{f_max_proprioception}Hz)",
            )

            # Compute fitted lines using the fitted H values at the extreme indices
            H_fit_prop_min = H_proprioception[idx_min_prop]
            H_fit_prop_max = H_proprioception[idx_max_prop]
            n_fit_prop = np.linspace(
                np.min(window_sizes_prop), np.max(window_sizes_prop), 100
            )
            F_fit_prop_min = n_fit_prop ** (H_fit_prop_min) * (
                logBase ** H_intercept_proprioception[idx_min_prop]
            )
            F_fit_prop_max = n_fit_prop ** (H_fit_prop_max) * (
                logBase ** H_intercept_proprioception[idx_max_prop]
            )

            ax5.plot(
                n_fit_prop,
                F_fit_prop_min,
                "-",
                color=proprioception_color_min,
                alpha=0.5,
                linewidth=2,
                label=f"Fit Prop min: H={H_fit_prop_min:.2f}",
            )
            ax5.plot(
                n_fit_prop,
                F_fit_prop_max,
                "-",
                color=proprioception_color_max,
                alpha=0.5,
                linewidth=2,
                label=f"Fit Prop max: H={H_fit_prop_max:.2f}",
            )

        # --- For Vestibular ---
        if z_matrix_vest_F is not None:
            F_vest_min = z_matrix_vest_F[:, idx_min_vest]
            F_vest_max = z_matrix_vest_F[:, idx_max_vest]
            ax5.scatter(
                window_sizes_vest,
                F_vest_min,
                s=20,
                marker=marker_min,
                color=vestibular_color_min,
                alpha=0.5,
                label=f"Vest min ({f_min_vestibular}-{f_max_vestibular}Hz)",
            )
            ax5.scatter(
                window_sizes_vest,
                F_vest_max,
                s=20,
                marker=marker_max,
                color=vestibular_color_max,
                alpha=0.5,
                label=f"Vest max ({f_min_vestibular}-{f_max_vestibular}Hz)",
            )
            H_fit_vest_min = H_vestibular[idx_min_vest]
            H_fit_vest_max = H_vestibular[idx_max_vest]
            n_fit_vest = np.linspace(
                np.min(window_sizes_vest), np.max(window_sizes_vest), 100
            )
            F_fit_vest_min = n_fit_vest ** (H_fit_vest_min) * (
                logBase ** H_intercept_vestibular[idx_min_vest]
            )
            F_fit_vest_max = n_fit_vest ** (H_fit_vest_max) * (
                logBase ** H_intercept_vestibular[idx_max_vest]
            )
            ax5.plot(
                n_fit_vest,
                F_fit_vest_min,
                "-",
                color=vestibular_color_min,
                alpha=0.5,
                linewidth=2,
                label=f"Fit Vest min: H={H_fit_vest_min:.2f}",
            )
            ax5.plot(
                n_fit_vest,
                F_fit_vest_max,
                "-",
                color=vestibular_color_max,
                alpha=0.5,
                linewidth=2,
                label=f"Fit Vest max: H={H_fit_vest_max:.2f}",
            )

        # --- For Global ---
        if z_matrix_global_F is not None:
            H_fit_global_min = H_global[idx_min_global]
            H_fit_global_max = H_global[idx_max_global]
            n_fit_global = np.linspace(
                np.min(window_sizes_global), np.max(window_sizes_global), 100
            )
            F_fit_global_min = n_fit_global ** (H_fit_global_min) * (
                logBase ** H_intercept_global[idx_min_global]
            )
            F_fit_global_max = n_fit_global ** (H_fit_global_max) * (
                logBase ** H_intercept_global[idx_max_global]
            )
            ax5.plot(
                n_fit_global,
                F_fit_global_min,
                "-",
                color=global_color_min,
                alpha=0.5,
                linewidth=2,
                label=f"Fit Global min: H={H_fit_global_min:.2f}",
            )
            ax5.plot(
                n_fit_global,
                F_fit_global_max,
                "-",
                color=global_color_max,
                alpha=0.5,
                linewidth=2,
                label=f"Fit Global max: H={H_fit_global_max:.2f}",
            )
        ax5.set_xlabel("Window Size")
        ax5.set_ylabel("F(n)")
        ax5.set_title("F(n) vs Window Size at Extreme θ")
        ax5.set_xscale("log")
        ax5.set_yscale("log")
        ax5.legend()
        ax5.grid(True, which="both", ls="-")

        # (3,2) H vs θ evolution for each dataset
        # Convert theta arrays from radians to degrees
        angles_prop_deg = np.degrees(angles_prop)
        angles_vest_deg = np.degrees(angles_vest)
        angles_global_deg = np.degrees(angles_global)

        # (3,2) H vs θ evolution for each dataset using degrees on the x-axis
        ax6 = fig.add_subplot(gs_linear[0, 1])
        ax6.plot(angles_prop_deg, H_proprioception, marker=".", label="Prop")
        ax6.plot(angles_vest_deg, H_vestibular, marker=".", label="Vest")
        ax6.plot(angles_global_deg, H_global, marker=".", label="Global")

        # Highlight min and max points with larger diamond markers
        ax6.scatter(
            angles_prop_deg[idx_min_prop],
            H_proprioception[idx_min_prop],
            s=100,
            marker=_marker_style("o"),
            color=proprioception_color_min,
            label="Prop min",
        )
        ax6.scatter(
            angles_prop_deg[idx_max_prop],
            H_proprioception[idx_max_prop],
            s=100,
            marker=_marker_style("o"),
            color=proprioception_color_max,
            label="Prop max",
        )
        ax6.axhline(
            H_proprioception[idx_min_prop],
            linestyle=":",
            linewidth=1,
            alpha=0.5,
        )
        ax6.axhline(
            H_proprioception[idx_max_prop],
            linestyle=":",
            linewidth=1,
            alpha=0.5,
        )
        ax6.axvline(
            angles_prop_deg[idx_min_prop],
            linestyle=":",
            linewidth=1,
            alpha=0.5,
        )
        ax6.axvline(
            angles_prop_deg[idx_max_prop],
            linestyle=":",
            linewidth=1,
            alpha=0.5,
        )

        ax6.scatter(
            angles_vest_deg[idx_min_vest],
            H_vestibular[idx_min_vest],
            s=100,
            marker=_marker_style("o"),
            color=vestibular_color_min,
            label="Vest min",
        )
        ax6.scatter(
            angles_vest_deg[idx_max_vest],
            H_vestibular[idx_max_vest],
            s=100,
            marker=_marker_style("o"),
            color=vestibular_color_max,
            label="Vest max",
        )
        ax6.axhline(
            H_vestibular[idx_min_vest],
            linestyle=":",
            linewidth=1,
            alpha=0.5,
        )
        ax6.axhline(
            H_vestibular[idx_max_vest],
            linestyle=":",
            linewidth=1,
            alpha=0.5,
        )
        ax6.axvline(
            angles_vest_deg[idx_min_vest],
            linestyle=":",
            linewidth=1,
            alpha=0.5,
        )
        ax6.axvline(
            angles_vest_deg[idx_max_vest],
            linestyle=":",
            linewidth=1,
            alpha=0.5,
        )

        ax6.scatter(
            angles_global_deg[idx_min_global],
            H_global[idx_min_global],
            s=100,
            marker=_marker_style("o"),
            color=global_color_min,
            label="Global min",
        )
        ax6.scatter(
            angles_global_deg[idx_max_global],
            H_global[idx_max_global],
            s=100,
            marker=_marker_style("o"),
            color=global_color_max,
            label="Global max",
        )
        ax6.axhline(
            H_global[idx_min_global],
            linestyle=":",
            linewidth=1,
            alpha=0.5,
        )
        ax6.axhline(
            H_global[idx_max_global],
            linestyle=":",
            linewidth=1,
            alpha=0.5,
        )
        ax6.axvline(
            angles_global_deg[idx_min_global],
            linestyle=":",
            linewidth=1,
            alpha=0.5,
        )
        ax6.axvline(
            angles_global_deg[idx_max_global],
            linestyle=":",
            linewidth=1,
            alpha=0.5,
        )

        # component vertical markers are now drawn by _draw_offset (short stubs)
        ax6.set_xlabel("θ (degrees)")
        ax6.set_ylabel("H")
        ax6.set_title("Evolution of H vs θ")
        ax6.legend()
        ax6.grid(True)

        # ---- Visual offset annotations (±π/2) for principal orientations ----
        def _wrap_pi(x: float) -> float:
            # Wrap to [-pi, pi)
            return (x + np.pi) % (2 * np.pi) - np.pi

        def _deg(rad: float) -> float:
            return float(np.degrees(rad))

        def _draw_offset(
            ax,
            theta_hat: float,
            theta_comp: float,
            y_level: float,
            color: str,
            lw: float = 1.8,
            style: tuple | str = (0, (4, 3)),
            legend_label: str | None = None,
        ):
            if not (np.isfinite(theta_hat) and np.isfinite(theta_comp)):
                return
            d = _wrap_pi(theta_comp - theta_hat)
            # choose label sign closest to ±pi/2
            label = r"+90°" if abs(d - (np.pi / 2)) < abs(d + (np.pi / 2)) else r"-90°"
            x0 = _deg(theta_hat)
            x1 = _deg(theta_comp)
            # vertical stub (short) at the H value for visibility
            ax.annotate(
                "",
                xy=(x0, y_level),
                xytext=(x0, y_level + 0.015),
                arrowprops=dict(arrowstyle="-", linestyle=style, color=color, lw=lw),
            )
            # horizontal arrow from hat to component
            ax.annotate(
                "",
                xy=(x1, y_level),
                xytext=(x0, y_level),
                arrowprops=dict(arrowstyle="->", linestyle=style, color=color, lw=lw),
            )
            # draw vertical arrow at the component orientation from 0 up to the horizontal segment level
            # (clipped by axes if 0 is outside current view)
            ax.annotate(
                "",
                xy=(x1, 0.0),
                xytext=(x1, y_level),
                arrowprops=dict(arrowstyle="->", linestyle=style, color=color, lw=lw),
            )
            # add a single legend entry (invisible line handle) if requested
            if legend_label:
                ax.plot(
                    [x1, x1],
                    [0.0, y_level],
                    color=color,
                    linestyle=style,
                    linewidth=lw,
                    alpha=0.0,
                    label=legend_label,
                )
            xm = (x0 + x1) / 2.0
            ax.text(xm, y_level - 0.018, label, color=color, ha="center", va="top")

        # Y-levels equal to the H value at the corresponding θ̂
        y_level_prop_min = (
            float(H_proprioception[idx_min_prop]) if H_proprioception.size else np.nan
        )
        y_level_prop_max = (
            float(H_proprioception[idx_max_prop]) if H_proprioception.size else np.nan
        )
        y_level_vest_min = (
            float(H_vestibular[idx_min_vest]) if H_vestibular.size else np.nan
        )
        y_level_vest_max = (
            float(H_vestibular[idx_max_vest]) if H_vestibular.size else np.nan
        )
        y_level_glob_min = float(H_global[idx_min_global]) if H_global.size else np.nan
        y_level_glob_max = float(H_global[idx_max_global]) if H_global.size else np.nan

        # Draw offsets using principal angles if available
        if comp_prop:
            _draw_offset(
                ax6,
                comp_prop.get("theta_hat_min", np.nan),
                comp_prop.get("theta_component_min", np.nan),
                y_level_prop_min,
                proprioception_color_min,
                legend_label="Prop θ_comp",
            )
            _draw_offset(
                ax6,
                comp_prop.get("theta_hat_max", np.nan),
                comp_prop.get("theta_component_max", np.nan),
                y_level_prop_max,
                proprioception_color_max,
                legend_label=None,
            )
        if comp_vest:
            _draw_offset(
                ax6,
                comp_vest.get("theta_hat_min", np.nan),
                comp_vest.get("theta_component_min", np.nan),
                y_level_vest_min,
                vestibular_color_min,
                legend_label="Vest θ_comp",
            )
            _draw_offset(
                ax6,
                comp_vest.get("theta_hat_max", np.nan),
                comp_vest.get("theta_component_max", np.nan),
                y_level_vest_max,
                vestibular_color_max,
                legend_label=None,
            )
        if comp_global:
            _draw_offset(
                ax6,
                comp_global.get("theta_hat_min", np.nan),
                comp_global.get("theta_component_min", np.nan),
                y_level_glob_min,
                global_color_min,
                legend_label="Global θ_comp",
            )
            _draw_offset(
                ax6,
                comp_global.get("theta_hat_max", np.nan),
                comp_global.get("theta_component_max", np.nan),
                y_level_glob_max,
                global_color_max,
                legend_label=None,
            )

        fig.subplots_adjust(top=0.95, bottom=0.05, left=0.05, right=0.95)
        save_plot(fig, output_directory, f"{key}_extended", "pdf")
        print(f"Extended plot saved for {key}.")

def plot_mfdfa_results(
    mfdfa_results: Dict[str, Dict[str, Any]],
    output_directory: str,
    logBase: float = np.e,
):
    """
    Plots the results of the MFDFA analysis.

    Args:
        mfdfa_results (dict): Dictionary containing the MFDFA results.
        output_directory (str): Output directory to save the plots.
    """
    for key, result in mfdfa_results.items():
        # Support both dict-based and legacy tuple-based payloads
        if isinstance(result, dict):
            n = np.asarray(result.get("window_sizes", []), dtype=float)
            F = np.asarray(result.get("fluctuations", []), dtype=float)
            list_H = np.asarray(result.get("hurst", []), dtype=float)
            list_H_intercept = np.asarray(
                result.get("hurst_intercept", []), dtype=float
            )
            tau = np.asarray(result.get("tau", []), dtype=float)
            alpha = np.asarray(result.get("alpha", []), dtype=float)
            mfSpect = np.asarray(result.get("spectrum", []), dtype=float)
            q_orders = result.get("q_orders")
            if q_orders is None:
                qs = np.arange(-3, 4, 0.1)
            else:
                qs = np.asarray(q_orders, dtype=float)
        else:
            # Legacy tuple ordering
            n = np.asarray(result[0], dtype=float)
            F = np.asarray(result[1], dtype=float)
            list_H = np.asarray(result[2], dtype=float)
            list_H_intercept = np.asarray(result[3], dtype=float)
            tau = np.asarray(result[4], dtype=float)
            alpha = np.asarray(result[5], dtype=float)
            mfSpect = np.asarray(result[6], dtype=float)
            qs = np.arange(-3, 4, 0.1)

        # Basic validation
        if n.size == 0 or F.size == 0:
            logging.warning("MFDFA entry '%s' is empty; skipping.", key)
            continue

        # Create a single figure with multiple subplots
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f"MFDFA Results for {key}", fontsize=16)

        # Flatten axes for easy indexing
        axes = axes.flatten()

        # 1. Plot fluctuation functions F(s,q) vs s for different q
        # Select a subset of q values for plotting to avoid clutter
        selected_q_indices = [i for i in range(len(qs)) if abs(qs[i] % 1) < 1e-6]
        selected_q_values = qs[selected_q_indices]

        ax1 = axes[0]
        for idx in selected_q_indices:
            if idx < F.shape[0]:
                ax1.plot(
                    log_base(n, base=logBase),
                    log_base(F[idx], base=logBase),
                    label=f"q={qs[idx]:.1f}",
                )

        ax1.set_title("Fluctuation Functions")
        ax1.set_xlabel(f"log_{logBase:g}(s)")
        ax1.set_ylabel(f"log_{logBase:g}(F(s,q))")
        ax1.legend(fontsize="small")
        ax1.grid(True)

        # 2. Plot generalized Hurst exponent H(q) vs q
        ax2 = axes[1]
        ax2.plot(qs, list_H, "o-")
        ax2.set_title("Generalized Hurst Exponent H(q)")
        ax2.set_xlabel("q")
        ax2.set_ylabel("H(q)")
        ax2.grid(True)

        # 3. Plot mass exponent τ(q) vs q
        ax3 = axes[2]
        ax3.plot(qs, tau, "o-")
        ax3.set_title("Mass Exponent τ(q)")
        ax3.set_xlabel("q")
        ax3.set_ylabel("τ(q)")
        ax3.grid(True)

        # 4. Plot multifractal spectrum f(α) vs α
        ax4 = axes[3]
        ax4.plot(alpha, mfSpect, "o-")
        ax4.set_title("Multifractal Spectrum f(α)")
        ax4.set_xlabel("α")
        ax4.set_ylabel("f(α)")
        ax4.grid(True)

        # Adjust layout
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])

        # Save the combined figure
        file_name = f"{key}_mfdfa_results"
        save_plot(fig, output_directory, file_name, "pdf")


def plot_wtmm_results(
    time,
    signals,
    wtmm_results,
    output_directory,
):
    """
    Plots the results of the WTMM analysis.

    Args:
        time (np.ndarray): Time array.
        ...
    """
    for key, result in wtmm_results.items():
        file_name = key
        signal = signals[key.replace("wtmm_", "")]
        # Support dict-based and legacy tuple format
        if isinstance(result, dict):
            scales = np.asarray(result.get("scales", []))
            modulus = np.asarray(result.get("modulus", []))
            modulus_maxima_positions = result.get("maxima_positions", [])
            maxima_lines = result.get("maxima_lines", [])
            alpha = np.asarray(result.get("alpha", []))
            f_alpha = np.asarray(result.get("f_alpha", []))
        else:
            scales = result[0]
            modulus = result[1]
            modulus_maxima_positions = result[2]
            maxima_lines = result[3]
            alpha = result[4]
            f_alpha = result[5]

        # Create figure with subplots
        fig, axs = plt.subplots(4, 1, figsize=(12, 16))

        # Plot the original signal
        axs[0].plot(time, signal)
        axs[0].set_xlim(time.min(), time.max())
        axs[0].set_title("Original Signal")
        axs[0].set_xlabel("Time")
        axs[0].set_ylabel("Amplitude")

        # Plot the wavelet transform modulus
        im1 = axs[1].imshow(
            modulus,
            extent=[time.min(), time.max(), scales.max(), scales.min()],
            # cmap='jet',
            aspect="auto",
            interpolation="nearest",
        )
        axs[1].set_title("Wavelet Transform Modulus")
        axs[1].set_ylabel("Scale")
        axs[1].set_xlabel("Time")
        axs[1].invert_yaxis()
        fig.colorbar(im1, ax=axs[1], orientation="horizontal", label="|W(s, t)|")

        # Plot the modulus maxima with maxima lines
        axs[2].imshow(
            modulus,
            extent=[time.min(), time.max(), scales.max(), scales.min()],
            # cmap='jet',
            aspect="auto",
            interpolation="nearest",
        )
        axs[2].set_title("Wavelet Transform Modulus with Maxima Lines")
        axs[2].set_ylabel("Scale")
        axs[2].set_xlabel("Time")
        axs[2].invert_yaxis()

        # Overlay modulus maxima
        for i, positions in enumerate(modulus_maxima_positions):
            scale = scales[i]
            times = time[positions]
            axs[2].scatter(times, np.full_like(times, scale), color="r", s=2)

        # Overlay maxima lines
        for line in maxima_lines:
            scale_indices, positions = zip(*line)
            scales_line = scales[np.array(scale_indices)]
            times_line = time[np.array(positions)]
            axs[2].plot(times_line, scales_line, color="r", linewidth=0.5)

        # Plot the singularity spectrum
        axs[3].plot(alpha, f_alpha, "-o")
        axs[3].set_title("Singularity Spectrum")
        axs[3].set_xlabel("Singularity Strength α")
        axs[3].set_ylabel("f(α)")
        axs[3].grid(True)

        plt.tight_layout()
        save_plot(fig, output_directory, file_name, "pdf")


def plot_sway_histogram(t, Theta_AP, Theta_ML, file_name, dataset_output_directory):
    """
    Plots the sway histogram consisting of sway angles over time.

    Args:
        data (dict): Dictionary containing data arrays.
        file_name (str): Name of the file to save the plot.
        dataset_output_directory (str): Directory where the plot will be saved.
    """
    fig = plt.figure(figsize=(11, 11))
    gs = gridspec.GridSpec(2, 1)
    dt = t[1] - t[0]
    Theta_AP_vel = np.gradient(Theta_AP, dt)
    Theta_ML_vel = np.gradient(Theta_ML, dt)

    # Plot AP Sway angle Time Series
    ax0 = fig.add_subplot(gs[0, 0])
    scatter_plot(
        ax=ax0,
        x=t,
        y=Theta_AP,
        c=np.abs(Theta_AP_vel),
        title="Sway Angle AP",
        xlabel="Time (s)",
        ylabel="Sway Angle (degrees)",
        cmap="viridis",
        cbar_label="Rate of Change (degrees/s)",
    )

    # Plot ML Sway angle Time Series
    ax1 = fig.add_subplot(gs[1, 0])
    scatter_plot(
        ax=ax1,
        x=t,
        y=Theta_ML,
        c=np.abs(Theta_ML_vel),
        title="Sway Angle ML",
        xlabel="Time (s)",
        ylabel="Sway Angle (degrees)",
        cmap="viridis",
        cbar_label="Rate of Change (degrees/s)",
    )

    plt.tight_layout(pad=3.0)
    save_plot(fig, dataset_output_directory, file_name, "pdf")


def plot_raw_data(data, file_name, dataset_output_directory):
    """
    Plots the raw data.

    Args:
        data (dict): Dictionary containing data arrays.
        file_name (str): Name of the file to save the plot.
        dataset_output_directory (str): Directory where the plot will be saved.
    """
    fig = plt.figure(figsize=(11, 11))
    gs = gridspec.GridSpec(3, 1)

    # Plot Force
    ax0 = fig.add_subplot(gs[0, 0])
    line_plot(
        ax=ax0,
        x=data["t"],
        y=data["F_left"],
        title="Force left over Time",
        xlabel="Time (s)",
        ylabel="F (kN)",
    )
    ax1 = fig.add_subplot(gs[1, 0])
    line_plot(
        ax=ax1,
        x=data["t"],
        y=data["F_right"],
        title="Force right over Time",
        xlabel="Time (s)",
        ylabel="F (kN)",
    )
    ax2 = fig.add_subplot(gs[2, 0])
    line_plot(
        ax=ax2,
        x=data["t"],
        y=data["F_tot"],
        title="Total force over Time",
        xlabel="Time (s)",
        ylabel="F (kN)",
    )

    plt.tight_layout(pad=3.0)
    save_plot(fig, dataset_output_directory, file_name, "pdf")


def plot_force_histogram(data, file_name, dataset_output_directory):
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
    save_plot(fig, dataset_output_directory, file_name, "pdf")


def plot_velocity_histogram(data, file_name, dataset_output_directory):
    """
    Plots the velocity histogram showing CoP positions, histogram of velocities, and velocity over time.

    Args:
        data (dict): Dictionary containing data arrays.
        file_name (str): Name of the file to save the plot.
        dataset_output_directory (str): Directory where the plot will be saved.
    """
    fig = plt.figure(figsize=(11, 11))
    gs = gridspec.GridSpec(3, 1)

    # Plot CoP Position colored by Velocity
    ax0 = fig.add_subplot(gs[0, 0])
    scatter_plot(
        ax=ax0,
        x=data["CoP_X"],
        y=data["CoP_Y"],
        c=np.abs(data["CoP_vel"]),
        title="CoP (X-Y) Velocity Distribution",
        xlabel="CoP X (m)",
        ylabel="CoP Y (m)",
        cmap="viridis",
        cbar_label="Velocity (m/s)",
        equal_axis=True,
    )

    # Plot Histogram of CoP Velocities
    ax1 = fig.add_subplot(gs[1, 0])
    histogram_plot(
        ax=ax1,
        data_array=data["CoP_vel"],
        title="CoP Velocity Histogram",
        xlabel="CoP Velocity (m/s)",
        bins=500,
        range=(0, 4 * np.max(data["CoP_vel"])),
    )

    # Plot CoP Velocity over Time
    ax2 = fig.add_subplot(gs[2, 0])
    line_plot(
        ax=ax2,
        x=data["t"],
        y=data["CoP_vel"],
        title="CoP Velocity over Time",
        xlabel="Time (s)",
        ylabel="CoP Velocity (m/s)",
    )

    plt.tight_layout(pad=3.0)
    save_plot(fig, dataset_output_directory, file_name, "pdf")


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
    scatter = ax.scatter(x, y, c=c, marker=".", cmap=cmap)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if equal_axis:
        ax.axis("equal")
    ax.grid(True)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label(cbar_label)


def histogram_plot(ax, data_array, title, xlabel, bins=100, range=None):
    """
    Helper function to create a histogram plot.

    Args:
        ax (matplotlib.axes.Axes): Axes object to plot on.
        data_array (array-like): Data to create histogram.
        title (str): Title of the plot.
        xlabel (str): Label for x-axis.
        bins (int): Number of histogram bins.
        range (tuple): The lower and upper range of the bins.
    """
    ax.hist(data_array, bins=bins, range=range, density=True, color="blue", alpha=0.7)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(True)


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


def save_plot(fig, output_directory, file_name, format):
    """
    Helper function to save the plot to a file.

    Args:
        fig (matplotlib.figure.Figure): Figure object to save.
        output_directory (str): Directory where the plot will be saved.
        file_name (str): Base name of the file.
        suffix (str): Suffix to add to the file name.
    """
    output_path = os.path.join(output_directory, f"{file_name}.{format}")
    fig.savefig(output_path, dpi="figure", format=format)
    plt.close(fig)


def plot_mechanograph_output(
    force_plate_data, geom_results, freq_results, file_name, output_directory
):
    # Create figure and grid layout
    fig = plt.figure(figsize=(11, 11))

    # Create a grid layout for the figure
    gs = gridspec.GridSpec(3, 2, height_ratios=[1, 1, 2])

    # Top-left plot - 2D Balance Plot
    ax0 = fig.add_subplot(gs[0:2, 0])
    ax0.plot(force_plate_data["CoP_X"], force_plate_data["CoP_Y"], "r-")
    # ax0.plot(geom_results["CoM_X"], geom_results["CoM_Y"], "b-")

    # Create an ellipse (the fucked up value of the confidence_level parameter is here to match the force plate output - although it does not match the 90% of the documentation)
    mean = geom_results["CE_mean"]
    width = geom_results["CE_width"]
    height = geom_results["CE_height"]
    angle = geom_results["CE_angle"]
    surface = geom_results["CE_surface"]
    eccentricity = geom_results["CE_eccentricity"]
    eigenvectors = geom_results["CE_eig_vecs"]
    eigenvalues = geom_results["CE_eig_vals"]
    std_n = geom_results["CE_n_std"]

    ellipse = Ellipse(
        xy=mean,
        width=width,
        height=height,
        angle=angle + 90,
        edgecolor="black",
        fc="None",
        lw=2,
        label="Ellipse",
    )
    for i in range(2):
        vector = eigenvectors[i] * std_n * np.sqrt(eigenvalues[i])
        ax0.plot(
            [mean[0], mean[0] + vector[0]],
            [mean[1], mean[1] + vector[1]],
            "k-",
            label=f"PCA{i+1}",
        )

    # Add the ellipse to the plot
    ax0.add_patch(ellipse)
    ax0.set_title("CoP (X-Y)")
    ax0.set_xlabel("CoP X (m)")
    ax0.set_ylabel("CoP Y (m)")
    ax0.axis("equal")
    ax0.grid()

    ax1 = fig.add_subplot(gs[0, 1])
    freqs = np.array([], dtype=float)
    psd_vals = np.array([], dtype=float)

    if isinstance(freq_results, dict):
        psd_entry = freq_results.get("PSD_CoP_vel") or freq_results.get("psd_CoP_vel")
        if isinstance(psd_entry, dict):
            freqs = np.asarray(psd_entry.get("F(Hz)", []), dtype=float).ravel()
            psd_vals = np.asarray(
                psd_entry.get("SPTRL_DST(U^2/Hz)", []), dtype=float
            ).ravel()
        elif isinstance(psd_entry, (list, tuple)) and len(psd_entry) >= 6:
            freqs = np.asarray(psd_entry[4], dtype=float).ravel()
            psd_vals = np.asarray(psd_entry[5], dtype=float).ravel()

    if freqs.size and psd_vals.size:
        freq_min = 0.0
        freq_max = 10.0
        mask = (freqs >= freq_min) & (freqs <= freq_max)
        freqs = freqs[mask]
        psd_vals = psd_vals[mask]
        if freqs.size and psd_vals.size:
            ax1.bar(freqs, psd_vals, color="orange")
        else:
            ax1.text(
                0.5,
                0.5,
                "PSD data outside 0-10 Hz window",
                ha="center",
                va="center",
                transform=ax1.transAxes,
            )
    else:
        logging.warning(
            "Mechanograph PSD panel missing 'PSD_CoP_vel' data; rendering placeholder."
        )
        ax1.text(
            0.5,
            0.5,
            "PSD data unavailable",
            ha="center",
            va="center",
            transform=ax1.transAxes,
        )

    ax1.set_title("CoP Velocity Power Spectral Density (PSD) analysis")
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("PSD")
    ax1.grid()

    # Top-right lower plot - CoP Velocity
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.hist(
        force_plate_data["CoP_vel"],
        density=True,
        range=(0, 4 * force_plate_data["CoP_vel"].max()),
        bins=500,
        label="Data",
    )
    ax2.set_title("CoP Velocity histogram")
    ax2.set_xlabel("CoP Velocity (m/s)")
    ax2.grid()

    # Bottom plot - CoP Velocity Time Series
    ax3 = fig.add_subplot(gs[2, :])
    ax3.plot(force_plate_data["t"], force_plate_data["CoP_vel"], "g-")
    ax3.set_title("CoP Velocity")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("CoP Velocity (m/s)")
    ax3.grid()

    # Adjust layout
    fig.tight_layout(pad=3.0)

    # Save the plot
    save_plot(fig, output_directory, file_name, "pdf")


def plot_3D_CoP(CoP_X, CoP_Y, CoM_X, CoM_Y, CoM_Z, file_name, output_directory):
    off = 0
    x_min = min(CoP_X) - off
    x_max = max(CoP_X) + off
    y_min = min(CoP_Y) - off
    y_max = max(CoP_Y) + off
    z_min = 0.0
    z_max = 1.0

    # Create a 3D plot
    plane1_points = np.column_stack((CoP_X, CoP_Y, np.full(CoP_X.shape, 0.0)))
    plane2_points = np.column_stack((CoM_X, CoM_Y, CoM_Z))

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    # Plot points on the first plane
    ax.scatter(
        plane1_points[:, 0],
        plane1_points[:, 1],
        plane1_points[:, 2],
        c="r",
        marker="o",
        alpha=0.05,
        s=2,
    )

    # Plot points on the second plane
    ax.scatter(
        plane2_points[:, 0],
        plane2_points[:, 1],
        plane2_points[:, 2],
        c="b",
        marker="+",
        alpha=0.05,
        s=2,
    )

    # Draw segments between corresponding points
    for i in range(len(plane1_points)):
        if i % 500 == 0:
            p1 = plane1_points[i]
            p2 = plane2_points[i]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], "k", linewidth=1)
            ax.plot(
                [p1[0], p1[0]], [p1[1], p1[1]], [p1[2], p2[2]], "k--", linewidth=0.5
            )
            # Plot points on the first plane
            ax.scatter(p1[0], p1[1], p1[2], c="r", marker="o", s=10)
            # Plot points on the second plane
            ax.scatter(p2[0], p2[1], p2[2], c="b", marker="o", s=10)

    # Set labels
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    # Set fixed axes limits
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_zlim(z_min, z_max)

    save_plot(fig, output_directory, file_name, "pdf")


def plot_fsofsca_ac_domains(
    fsofsca_ac_results: dict,
    output_directory: str,
    logBase: float = np.e,
):
    """
    Global-only, domain-aware polar visualization for FS-OFSCA-AC.

    For each entry (pair) in `fsofsca_ac_results`:
    - Build the GLOBAL polar plots only:
        Left:  F(n) with domain belts (distinct colormap per domain)
        Right: H (domain-local slopes) with domain belts
    - Domain boundaries are the per-angle crossover curves r_c^{(j)}(θ) drawn as dotted
        black/white lines.
    - For each domain j, compute θ_min^{(j)} and θ_max^{(j)} from the domain-local H(θ),
        and draw radial cursors at those angles spanning that domain’s radial bounds.
    - One horizontal colorbar per domain is placed below each polar subplot.

    Expects `_frequency_specific_ofsca_ac` payloads with:
    payload["global"] = {
        "window_sizes": list[np.ndarray] (per angle),
        "fluctuations": list[np.ndarray]  (per angle),
        "crossovers":  list[np.ndarray]   (per angle, length = n_domains-1 or fewer),
        "segments_per_angle": list[list[dict]] (optional; per-angle segments with 'slope', 'intercept', 'start_index','end_index'),
        "hurst": np.ndarray (per angle)  [not used for domain H if segments present],
        "hurst_intercept": np.ndarray,
        ...
    }
    """

    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    from matplotlib.colors import Normalize
    import logging

    # ---------------- small utilities ----------------
    def _ensure_array_list(seq):
        if seq is None:
            return []
        return [np.asarray(x, float).ravel() for x in seq]

    def _align_global(ws, fl, cross, segs, H, Hint):
        lengths = [len(ws), len(fl)]
        if cross is not None:
            lengths.append(len(cross))
        if segs is not None:
            lengths.append(len(segs))
        if H is not None:
            lengths.append(H.size)
        if Hint is not None:
            lengths.append(Hint.size)
        L = min(lengths) if lengths and min(lengths) > 0 else 0
        if L == 0:
            return [], [], [], [], np.asarray([], float), np.asarray([], float)
        ws = ws[:L]
        fl = fl[:L]
        cross = (cross or [])[:L]
        segs = (segs or [])[:L]
        H = np.asarray(H, float).ravel()[:L] if H is not None else np.asarray([], float)
        Hint = (
            np.asarray(Hint, float).ravel()[:L]
            if Hint is not None
            else np.asarray([], float)
        )
        return ws, fl, cross, segs, H, Hint

    def _angles_from(
        angles_full: np.ndarray, d_theta: float, length: int
    ) -> np.ndarray:
        if length == 0:
            return np.asarray([], float)
        if angles_full.size >= length:
            return angles_full[:length]
        if np.isfinite(d_theta):
            return np.array([i * d_theta for i in range(length)], float)
        return np.linspace(0.0, float(length - 1), num=length)

    def _build_Z(n_list, F_list):
        if not n_list or not F_list:
            return None, None, None
        r = np.asarray(n_list[0], float)
        try:
            Z = np.vstack(F_list).T  # (radial x angles)
        except ValueError:
            return None, None, None
        return Z, r, len(F_list)

    def _domain_count(cross_list):
        kmax = max((len(c) for c in cross_list if c is not None), default=0)
        return max(1, kmax + 1), kmax

    def _make_belt_masks(r_grid, cross_list, domain_count):
        """
        Return list[mask_j] for j in [0..domain_count-1], each (n_r, n_theta).
        For angle a, boundaries = [r_min(a), crossovers..., r_max(a)].
        """
        n_r, n_theta = r_grid.shape
        r_min_col = np.nanmin(r_grid, axis=0)
        r_max_col = np.nanmax(r_grid, axis=0)

        lows = [np.full(n_theta, np.nan) for _ in range(domain_count)]
        highs = [np.full(n_theta, np.nan) for _ in range(domain_count)]
        for a in range(n_theta):
            c = (
                np.sort(np.asarray(cross_list[a], float))
                if a < len(cross_list)
                else np.asarray([], float)
            )
            c = c[np.isfinite(c)]
            m = c.size
            for j in range(domain_count):
                if j == 0:
                    lows[j][a] = r_min_col[a]
                    highs[j][a] = c[0] if m >= 1 else r_max_col[a]
                elif j < m:
                    lows[j][a] = c[j - 1]
                    highs[j][a] = c[j]
                elif j == m:
                    lows[j][a] = c[m - 1] if m >= 1 else np.nan
                    highs[j][a] = r_max_col[a]
                # else: remains NaN (no such domain in this angle)
        masks = []
        for j in range(domain_count):
            Mj = np.zeros((n_r, n_theta), dtype=bool)
            lo, hi = lows[j], highs[j]
            for a in range(n_theta):
                if np.isfinite(lo[a]) and np.isfinite(hi[a]) and hi[a] > lo[a]:
                    col = r_grid[:, a]
                    Mj[:, a] = (col >= lo[a]) & (col < hi[a])
            masks.append(Mj)
        return masks, lows, highs  # lows/highs hold per-angle radial bounds per domain

    def _plot_boundaries(
        ax, angles, cross_list, color_cycle=("k", "k"), ls="-", lw=3, alpha=0.75
    ):
        kmax = max((len(c) for c in cross_list if c is not None), default=0)
        for j in range(kmax):
            thetas, radii = [], []
            for a, c in enumerate(cross_list):
                if c is None or len(c) <= j:
                    thetas.append(np.nan)
                    radii.append(np.nan)
                else:
                    thetas.append(angles[a])
                    radii.append(float(c[j]))
            thetas = np.asarray(thetas, float)
            radii = np.asarray(radii, float)
            valid = np.isfinite(thetas) & np.isfinite(radii)
            if not np.any(valid):
                continue
            # draw contiguous segments
            breaks = np.where(~valid)[0]
            start = 0
            for stop in list(breaks) + [len(thetas)]:
                seg = slice(start, stop)
                if stop - start >= 2:
                    ax.plot(
                        thetas[seg],
                        radii[seg],
                        linestyle=ls,
                        color=color_cycle[j % len(color_cycle)],
                        lw=lw,
                        alpha=alpha,
                        zorder=6,
                    )
                start = stop + 1

    def _compute_domain_H_per_angle(
        angles, n_vec, F_list, lows, highs, segments_per_angle, logBase
    ):
        """
        Build list H_dom[j] (length n_theta) for each domain j.
        If segments_per_angle present, extract slope order by order.
        Else, fit slope over samples whose n in [lo, hi) for that domain at each angle.
        """
        n_theta = len(F_list)
        if not n_theta:
            return []
        # deduce domain_count from lows/highs lists
        domain_count = len(lows)
        H_dom = [np.full(n_theta, np.nan) for _ in range(domain_count)]

        use_segments = bool(segments_per_angle and any(segments_per_angle))
        if use_segments:
            # assume segment order corresponds to domains 0..J
            for a in range(n_theta):
                segs = segments_per_angle[a] if a < len(segments_per_angle) else []
                for j, s in enumerate(segs):
                    m = float(s.get("slope", np.nan))
                    if np.isfinite(m):
                        H_dom[j][a] = m
        else:
            # estimate from samples within per-angle [low, high)
            x_full = np.log(n_vec) / np.log(logBase)
            for a in range(n_theta):
                F = np.asarray(F_list[a], float)
                if not np.isfinite(lows[0][a]):  # guard
                    continue
                for j in range(domain_count):
                    lo = lows[j][a]
                    hi = highs[j][a]
                    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
                        continue
                    mask = (n_vec >= lo) & (n_vec < hi) & np.isfinite(F) & (F > 0)
                    if np.count_nonzero(mask) >= 3:
                        y = np.log(F[mask]) / np.log(logBase)
                        x = x_full[mask]
                        try:
                            coef = np.polyfit(x, y, 1)
                            H_dom[j][a] = float(coef[0])
                        except Exception:
                            pass
        return H_dom

    def _stacked_cbars_vertical(
        ax,
        vmins, vmaxs, cmaps,
        label_prefix: str,
        *,
        sep=0.015,    # <-- distance from the polar axes to the TOP bar (axes coords; smaller = closer)
        bar_h=0.06,   # height of each bar, as fraction of axes height
        gap=0.30,    # vertical gap between bars, as fraction of axes height
        width=0.80,   # width of each bar, as fraction of axes width
        fontsize=8,
    ):
        """
        Stack one horizontal colorbar per domain beneath `ax`, centered and snug to the plot.
        `sep` is the empty space between the axes and the TOP bar (in axes coords).
        """
        used = 0
        for j in range(len(vmins)):
            vmin, vmax = vmins[j], vmaxs[j]
            if not (np.isfinite(vmin) and np.isfinite(vmax) and vmin < vmax):
                continue

            # Lower edge (baseline) of the j-th bar measured from the axes' bottom edge (0),
            # but we place the stack just *below* the axes by using negative y with a small separation `sep`.
            # Top bar baseline is at y = -sep. Next bars step down by (bar_h + gap).
            y = -float(sep) - used * (bar_h + gap)

            cb_ax = inset_axes(
                ax,
                width=f"{width * 100:.0f}%",     # % of axes width
                height=f"{bar_h * 100:.0f}%",   # % of axes height
                loc="lower center",
                bbox_to_anchor=(0.0, y, 1.0, 1.0),  # full-axes bbox; anchor at its lower-center = (0.5, y)
                bbox_transform=ax.transAxes,
                borderpad=0.0,
            )

            sm = plt.cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmaps[j])
            cbar = plt.colorbar(sm, cax=cb_ax, orientation="horizontal")
            cbar.set_label(f"{label_prefix} — Domain {j+1}", fontsize=fontsize)
            cbar.ax.tick_params(labelsize=fontsize, pad=1)
            ax.grid(False)
            used += 1

        return used

    # local fallback if _draw_polar_cursor is not present
    def _draw_polar_cursor_local(ax, theta, r0, r1, color, label=None, lw=2.5):
        if not (
            isinstance(theta, (int, float))
            and np.isfinite(theta)
            and isinstance(r0, (int, float))
            and np.isfinite(r0)
            and isinstance(r1, (int, float))
            and np.isfinite(r1)
            and r1 > r0
        ):
            return
        ax.plot([theta, theta], [r0, r1], color=color, lw=lw, zorder=7)
        if label:
            ax.text(
                theta,
                (r0 * r1) ** 0.5,
                label,
                color=color,
                ha="center",
                va="center",
                zorder=8,
            )

    def _draw_cursor(ax, theta, r0, r1, color, label=None, lw=3.0, alpha=0.75):
        """
        Calls your existing `_draw_polar_cursor(ax, theta, r0, r1, color, label, alpha, linewidth)`.
        Falls back to a simple radial line if that helper isn't available.
        """
        try:
            # Use the project helper (expected signature: ..., label, alpha, linewidth)
            _draw_polar_cursor(
                ax,
                float(theta),
                float(r0),
                float(r1),
                color,
                label,
                float(alpha),
                float(lw),
            )
        except NameError:
            # Helper not imported/defined -> draw a simple radial cursor
            ax.plot([theta, theta], [r0, r1], color=color, lw=lw, zorder=7)
        except TypeError:
            # Signature mismatch -> also draw a simple radial cursor
            ax.plot([theta, theta], [r0, r1], color=color, lw=lw, zorder=7)

    # try:
    #     _draw_cursor = _draw_polar_cursor  # type: ignore
    # except Exception:
    #     _draw_cursor = _draw_polar_cursor_local

    DOMAIN_CMAPS = [
        "Blues",
        "Greens",
        "Oranges",
        "Purples",
        "Reds",
        "BuPu",
        "YlGn",
        "PuRd",
        "YlOrBr",
    ]

    # ---------------- main loop over entries ----------------
    for key, payload in fsofsca_ac_results.items():
        if not isinstance(payload, dict):
            logging.error("Entry '%s' must be dict; skipping.", key)
            continue

        angles_full = np.asarray(payload.get("angles_rad", []), float).ravel()
        d_theta = float(payload.get("delta_theta", np.nan))
        band = payload.get("global") or {}

        ws = _ensure_array_list(band.get("window_sizes"))
        fl = _ensure_array_list(band.get("fluctuations"))
        cross = band.get("crossovers") or []
        cross = [
            np.asarray(c, float) if c is not None else np.asarray([], float)
            for c in cross
        ]
        segs = band.get("segments_per_angle") or []
        H = band.get("hurst")
        Hint = band.get("hurst_intercept")

        ws, fl, cross, segs, H, Hint = _align_global(ws, fl, cross, segs, H, Hint)
        if not ws or not fl:
            logging.warning("Entry '%s' missing global data; skipping.", key)
            continue

        Z, r_vec, n_angles = _build_Z(ws, fl)
        if Z is None:
            logging.warning(
                "Entry '%s' has inconsistent global F lengths; skipping.", key
            )
            continue

        # angles
        if angles_full.size == 0:
            angles_full = _angles_from(angles_full, d_theta, n_angles)
        else:
            angles_full = _angles_from(angles_full, d_theta, n_angles)
        angles = angles_full

        # grids
        Theta, R = np.meshgrid(angles, r_vec)

        # domains
        n_domains, _ = _domain_count(cross)
        masks, lows, highs = _make_belt_masks(R, cross, n_domains)

        # Domain-local H(θ)
        H_dom = _compute_domain_H_per_angle(
            angles, r_vec, fl, lows, highs, segs, logBase
        )

        # Per-domain value ranges for color scaling
        cmaps = [
            plt.get_cmap(DOMAIN_CMAPS[j % len(DOMAIN_CMAPS)]) for j in range(n_domains)
        ]
        vmin_F, vmax_F = [], []
        for j in range(n_domains):
            if masks[j].any():
                vals = Z[masks[j]]
                vals = vals[np.isfinite(vals)]
                vmin_F.append(float(np.nanmin(vals)) if vals.size else np.nan)
                vmax_F.append(float(np.nanmax(vals)) if vals.size else np.nan)
            else:
                vmin_F.append(np.nan)
                vmax_F.append(np.nan)

        vmin_H, vmax_H = [], []
        H2D = []
        for j in range(n_domains):
            Hj = (
                np.asarray(H_dom[j], float)
                if j < len(H_dom)
                else np.full(len(angles), np.nan)
            )
            H2D.append(np.repeat(Hj[np.newaxis, :], r_vec.size, axis=0))
            finite = Hj[np.isfinite(Hj)]
            vmin_H.append(float(np.nanmin(finite)) if finite.size else np.nan)
            vmax_H.append(float(np.nanmax(finite)) if finite.size else np.nan)

        # ---------- figure (two global polars) ----------
        fig = plt.figure(figsize=(16, 10), dpi=120)
        gs = gridspec.GridSpec(
            nrows=1, ncols=2, height_ratios=[2], hspace=0.05
        )

        # robust polar creation
        try:
            axF = _polar_subplot(fig, gs[0, 0])  # type: ignore
        except Exception:
            axF = fig.add_subplot(gs[0, 0], projection="polar")
        try:
            axH = _polar_subplot(fig, gs[0, 1])  # type: ignore
        except Exception:
            axH = fig.add_subplot(gs[0, 1], projection="polar")

        for ax in (axF, axH):
            ax.set_thetalim(0.0, np.pi)
            ax.set_rscale("log")
            ax.grid(False)
            # ax.minorticks_off()

        fig.suptitle(
            f"FS-OFSCA Automatic Crossover Domains: {key}", fontsize=16, fontweight="bold", y=0.98
        )
        axF.set_title("F(n) — domain belts", fontsize=14, y=0.85)
        axH.set_title("Hurst — domain belts", fontsize=14, y=0.85)

        # ---------- draw belts: F(n) ----------
        for j in range(n_domains):
            if not masks[j].any():
                continue
            Zj = np.where(masks[j], Z, np.nan)
            axF.pcolormesh(
                Theta,
                R,
                Zj,
                shading="auto",
                cmap=cmaps[j],
                norm=Normalize(vmin=vmin_F[j], vmax=vmax_F[j]),
                zorder=2,
            )

        # boundaries
        _plot_boundaries(
            axF, angles, cross, color_cycle=("k", "k"), ls="-", lw=3, alpha=0.75
        )

        # ---------- draw belts: H (domain-local) ----------
        for j in range(n_domains):
            if not masks[j].any():
                continue
            ZjH = np.where(masks[j], H2D[j], np.nan)
            axH.pcolormesh(
                Theta,
                R,
                ZjH,
                shading="auto",
                cmap=cmaps[j],
                norm=Normalize(vmin=vmin_H[j], vmax=vmax_H[j]),
                zorder=2,
            )
        _plot_boundaries(
            axH, angles, cross, color_cycle=("k", "k"), ls="-", lw=3, alpha=0.75
        )

        # ---------- θ_min / θ_max per domain (on BOTH polars) ----------
        # determine angles and draw radial cursors spanning that domain at those angles
        colors_for_cursors = ["#111111", "#333333", "#555555", "#777777", "#999999"]
        for j in range(n_domains):
            Hj = (
                np.asarray(H_dom[j], float)
                if j < len(H_dom)
                else np.full(len(angles), np.nan)
            )
            if not np.any(np.isfinite(Hj)):
                continue
            # indices
            i_min = int(np.nanargmin(Hj))
            i_max = int(np.nanargmax(Hj))
            theta_min_j = float(angles[i_min])
            theta_max_j = float(angles[i_max])
            # radial bounds at those angles
            lo_min = lows[j][i_min]
            hi_min = highs[j][i_min]
            lo_max = lows[j][i_max]
            hi_max = highs[j][i_max]
            col = colors_for_cursors[j % len(colors_for_cursors)]
            # draw on F
            _draw_cursor(axF, theta_min_j, lo_min, hi_min, col, label=None, lw=3.0)
            _draw_cursor(axF, theta_max_j, lo_max, hi_max, col, label=None, lw=3.0)
            # draw on H
            _draw_cursor(axH, theta_min_j, lo_min, hi_min, col, label=None, lw=3.0)
            _draw_cursor(axH, theta_max_j, lo_max, hi_max, col, label=None, lw=3.0)
            # text labels slightly outside the belt median
            try:
                r_label_min = (
                    np.sqrt(lo_min * hi_min) if (lo_min > 0 and hi_min > 0) else np.nan
                )
                r_label_max = (
                    np.sqrt(lo_max * hi_max) if (lo_max > 0 and hi_max > 0) else np.nan
                )
                if np.isfinite(r_label_min):
                    axH.text(
                        theta_min_j,
                        r_label_min,
                        rf"$\theta_{{\min}}^{{(d{j+1})}}$",
                        color=col,
                        ha="center",
                        va="center",
                        zorder=8,
                    )
                if np.isfinite(r_label_max):
                    axH.text(
                        theta_max_j,
                        r_label_max,
                        rf"$\theta_{{\max}}^{{(d{j+1})}}$",
                        color=col,
                        ha="center",
                        va="center",
                        zorder=8,
                    )
            except Exception:
                pass

        usedF = _stacked_cbars_vertical(axF, vmin_F, vmax_F, cmaps, "F(n)", sep=-0.1, bar_h=0.055, gap=0.1, width=1.0)
        usedH = _stacked_cbars_vertical(axH, vmin_H, vmax_H, cmaps, "H",   sep=-0.1, bar_h=0.055, gap=0.1, width=1.0)

        max_used = max(usedF, usedH)
        # total stack height under one polar (as fraction of axes height)
        stack_height = 0.012 + max_used*0.055 + max(0, max_used-1)*0.026
        # leave a little extra space for labels/ticks
        fig.subplots_adjust(top=0.92, bottom=0.12 + stack_height, left=0.06, right=0.98)
        save_plot(fig, output_directory, f"{key}_global_domains", "pdf")
        print(f"Global domain plot saved for {key}.")


class LocalSlopes:
    @staticmethod
    def rolling_slope(x: np.ndarray, y: np.ndarray, window: int) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
            raise ValueError("x and y must be same-length 1D arrays.")
        if window <= 1:
            raise ValueError("window must be greater than 1")
        win = int(math.floor(window / 2) * 2 + 1)
        if win > x.size:
            win = x.size if x.size % 2 == 1 else max(x.size - 1, 1)
        win = max(win, 3 if x.size >= 3 else x.size)
        half = win // 2
        slopes = np.empty_like(x, dtype=np.float64)
        for idx in range(x.size):
            lo = max(0, idx - half)
            hi = min(x.size, idx + half + 1)
            xs = x[lo:hi]
            ys = y[lo:hi]
            m = xs.size
            sx = xs.sum()
            sy = ys.sum()
            sxx = float(np.dot(xs, xs))
            sxy = float(np.dot(xs, ys))
            denom = m * sxx - sx * sx
            slopes[idx] = (m * sxy - sx * sy) / denom if denom != 0.0 else np.nan
        return slopes
