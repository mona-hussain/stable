<p align="center">
  <img alt="STABLE Pipeline" width="100%" src="media/banner.jpg" />
</p>

<div align="center">

# STABLE

### Sway Toolkit for Analysis of Balance Laboratory Experiments

[![Python 3.12.9](https://img.shields.io/badge/Python-3.12.9-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Code Style: Black](https://img.shields.io/badge/Code%20Style-Black-000000.svg)](https://black.readthedocs.io/en/stable/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## Overview

**STABLE** — **S**way **T**oolkit for **A**nalysis of **B**alance **L**aboratory **E**xperiments — is an open-source Python pipeline for quantitative posturography in neuroscience research. It provides a unified framework integrating linear, spectral, nonlinear, and anisotropic analysis methods for Center of Pressure (CoP) trajectories recorded from force plates.

STABLE introduces **Frequency-Specific Oriented Fractal Scaling Component Analysis (FS-OFSCA)**, a novel method that partitions CoP fluctuations into physiologically motivated frequency bands and estimates directional fractal scaling exponents within each band—enabling inference about sensory-specific contributions to postural control.

### 🎯 Target Equipment

**This pipeline is specifically designed for Leonardo Mechanography force plates** (Novotec Medical GmbH), which produce:
- `.mdb` database files (typically `NovStratDB100.mdb`)
- `.mld` raw measurement files
- Leonardo-specific sensor calibration metadata

> **Using a different force plate system?** See the [Adapting to Other Force Plates](#adapting-to-other-force-plates) section for guidance on modifying STABLE for your equipment.

---

## Technical Overview

<details>
  <summary> Details (Click to expand) </summary>

### Geometric Analysis Pipeline

Extracts spatial characteristics from force plate signals to quantify postural sway.

<p align="center">
  <img alt="Geometric Analysis" width="49%" src="media/geom.png" />
  <img alt="Visualization" width="36.75%" src="media/viz.png" />
</p>

**Computed Parameters:**

| Parameter | Description |
|-----------|-------------|
| TOTEX (AP/ML) | Total excursions — distance covered by CoP from origin |
| MDIST (AP/ML) | Mean distance from CoP to origin |
| MVELO (AP/ML) | Mean velocity (TOTEX / total time) |
| RMS Distance | Root mean square distance in AP/ML directions |
| 95% CC Area | Confidence circle containing 95% of CoP data points |
| Path Length | Total trajectory length connecting CoP samples |
| Confidence Ellipsoid | Statistical boundary of CoP distribution |
| Sway Angle | Angle between CoP-CoG segment and vertical axis |
| Equilibrium Score | Postural stability metric derived from sway angle |

<details>
<summary><strong>Center of Gravity Estimation</strong></summary>

<p align="center">
  <img alt="Center of Gravity" width="30%" src="media/cog.png"/>
  <img alt="Sway Angle" width="27%" src="media/es.png" />
  <img alt="3D Representation" width="32%" src="media/3d.png" />
</p>

The Center of Gravity (CoG) is estimated by constraining motion to a horizontal plane at approximately half the patient's height. To avoid phase lag from traditional low-pass filtering, STABLE employs **forward-backward filtering** (zero-phase filtering).

<p align="center">
  <img alt="Zero-lag Filtering" width="70%" src="media/fblpf.png"/>
</p>

</details>

---

### Spectral Analysis Pipeline

Analyzes frequency-domain properties to distinguish between movement types (tremors vs. deliberate movements).

<p align="center">
  <img alt="Power Spectral Density" width="50%" src="media/psd.png" />
</p>

**Key Metrics:**

- **Power Spectral Density (PSD)** — Energy distribution across frequencies
- **Mean Power Frequency (MPF)** — Average frequency weighted by power
- **Frequency Band Analysis** — Decomposition into physiologically relevant bands:
  - Visual-vestibular band: 0.1–1 Hz (slow, long-loop feedback)
  - Proprioceptive band: 2–20 Hz (fast, spinal reflex-mediated adjustments)

---

### Nonlinear/Multiscale Analysis Pipeline

Investigates fractal properties and temporal correlations across multiple time scales.

#### Entropy Measures

- **Sample Entropy (SAE)** — Irregularity of the time series
- **Permutation Entropy (PE)** — Complexity based on ordinal patterns
- **Spectral Entropy (SPE)** — Flatness of the power spectrum

#### Detrended Fluctuation Analysis (DFA) and Detrended Moving Average (DMA)

DFA estimates monofractal temporal correlations via the Hurst exponent (H). DMA provides a complementary detrending scheme used in directional analyses (OFSCA/FS-OFSCA).

<p align="center">
  <img alt="DFA" width="70%" src="media/dfa.png" />
</p>

<details>
<summary><strong>Wavelet Analysis (WTMM)</strong></summary>

Time-frequency decomposition for localized spectral analysis.

<p align="center">
  <img alt="Wavelet" width="70%" src="media/wavelet.png" />
</p>

</details>

<details>
<summary><strong>Multifractal DFA (MFDFA)</strong></summary>

Extends DFA/DMA to capture multifractal temporal correlations with varying scaling exponents.

<p align="center">
  <img alt="MFDFA" width="70%" src="media/mfdfa.png" />
</p>

</details>

<details>
<summary><strong>Oriented Fractal Scaling Component Analysis (OFSCA)</strong></summary>

Global (non-frequency-specific) directional fractal analysis.

> Adapted from: Seleznov, I., Popov, A., Kikuchi, K. et al. *Detection of oriented fractal scaling components in anisotropic two-dimensional trajectories.* Sci Rep 10, 21892 (2020). [DOI](https://doi.org/10.1038/s41598-020-78807-z) | [Repository](https://gitlab.com/IvanSeleznov/ofsca.git)

</details>

#### Frequency-Specific Oriented Fractal Scaling Component Analysis (FS-OFSCA)

FS-OFSCA is the principal methodological contribution of STABLE. It extends classical OFSCA by integrating scale-domain partitioning of detrending windows, enabling directional fractal analysis within physiologically interpretable frequency ranges.

<p align="center">
  <img alt="FS-OFSCA" width="100%" src="media/fsofsca.png" />
</p>

**How it works:**

1. Project 2D CoP trajectory onto a continuum of orientations θ ∈ [0, π[
2. For each orientation, compute the fluctuation function F(s, θ) using Detrending Moving Average (DMA)
3. Partition window sizes into frequency bands (proprioceptive: 2–20 Hz, visual-vestibular: 0.1–1 Hz)
4. Estimate Hurst exponents H(θ) separately within each band
5. Extract principal orientations (θ₁, θ₂), scaling exponents (H₁, H₂), angular separation (Δθ), and heterogeneity (SD_H)

**Output descriptors per frequency band:**

| Descriptor | Interpretation |
|------------|----------------|
| H₁ | Maximal directional Hurst exponent (strongest temporal correlation) |
| H₂ | Minimal directional Hurst exponent (weakest temporal correlation) |
| Δθ | Angular separation between principal directions (directional anisotropy) |
| SD_H | Standard deviation of H(θ) across orientations (fractal heterogeneity) |
</details>

---

## Installation

<details>
  <summary><strong>Step-by-Step Installation Guide</strong> (Click to expand)</summary>

### Linux & macOS

**Option 1: Automated Setup (Recommended for Beginners)**

This single script handles everything automatically.

1. **Open your terminal application:**
   - **macOS**: Press `Cmd + Space`, type "Terminal", press Enter
   - **Linux**: Press `Ctrl + Alt + T` or search for "Terminal" in your applications

2. **Copy and paste these commands one at a time:**

   ```bash
   # Download STABLE from GitHub
   git clone https://github.com/mona-hussain/stable.git

   # Navigate into the STABLE folder
   cd stable

   # Make the setup script executable
   chmod +x setup_stable.sh

   # Run the automated setup (this may take 5-15 minutes)
   ./setup_stable.sh
   ```

3. **What the script does:**
   - Creates an isolated Python environment called "stable"
   - Installs all required software libraries
   - Configures STABLE for immediate use
   - You'll see progress messages — wait until it says "Installation complete"

**Option 2: Manual Setup (For Experienced Users)**

If you prefer more control or the automated script fails:

```bash
# Download STABLE from GitHub
git clone https://github.com/mona-hussain/stable.git
cd stable

# Create a new Python environment with Python 3.12.9
conda create -n stable python=3.12.9

# Activate the environment (you'll need to do this every time you use STABLE)
conda activate stable

# Install Python package manager and dependencies
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### Windows (WSL)

STABLE requires Windows Subsystem for Linux (WSL) on Windows systems. WSL creates a Linux environment within Windows, allowing you to run Linux software.

<details>
<summary><strong>WSL Installation Steps</strong></summary>

**Step 1: Enable WSL**

1. **Open PowerShell as Administrator:**
   - Press `Windows Key + X`
   - Select "Windows PowerShell (Admin)" or "Terminal (Admin)"
   - Click "Yes" when asked for permission

2. **Install WSL:**
   ```powershell
   wsl --install
   ```
   This command installs WSL and Ubuntu Linux automatically.

3. **Restart your computer** (required for changes to take effect)

**Step 2: Set Up Ubuntu**

4. **Launch Ubuntu:**
   - Press `Windows Key`, type "Ubuntu", press Enter
   - First launch takes a few minutes to set up

5. **Create your Linux user account:**
   - Enter a username (all lowercase, no spaces)
   - Enter a password (you won't see characters as you type — this is normal)
   - Remember these credentials!

**Step 3: Install STABLE**

6. Now follow the [Linux & macOS installation steps](#linux--macos) above in your Ubuntu terminal

**Working with Windows Files in WSL:**

Your Windows drives are accessible from Ubuntu:
- `C:\` drive → `/mnt/c/`
- `D:\` drive → `/mnt/d/`

Example: If your data is at `C:\Users\John\Documents\ForceData\`, use this path in STABLE:
```yaml
input_directory: "/mnt/c/Users/John/Documents/ForceData"
```

**Tip**: Navigate to your Windows user folder quickly:
```bash
cd /mnt/c/Users/YourWindowsUsername
```

</details>

### Verify Installation

After installation completes, verify STABLE is working:

```bash
# Activate the environment
conda activate stable

# Check STABLE is importable
python -c "import core; print('STABLE successfully installed!')"
```

If you see "STABLE successfully installed!", you're ready to proceed!

</details>

---

## Usage

<details>
  <summary><strong>Complete Usage Guide</strong> (Click to expand)</summary>

### Step 1: Prepare Your Data

Before running STABLE, organize your Leonardo Mechanography force plate data:

**Required files:**
- `NovStratDB100.mdb` — Leonardo database file containing patient and test metadata
- `RawData/` folder — Contains individual measurement files (`.mld` format)
- `patient_data.csv` — Patient demographics (created automatically if missing)

**Recommended data structure:**
```
YourStudyName/
├── NovStratDB100.mdb
├── patient_data.csv (optional - will be generated)
└── RawData/
    ├── patient001_trial1.mld
    ├── patient001_trial2.mld
    ├── patient002_trial1.mld
    └── ...
```

Place this folder anywhere on your computer (e.g., `Documents/MyBalanceStudy/`). You'll reference this location in the configuration file.

### Step 2: Configure Your Experiment

Experiments are controlled by simple text files called **configuration files** (YAML format). These files tell STABLE:
- Where to find your data
- Which patients/trials to analyze
- Which analysis methods to run
- Where to save results

**Creating a configuration file:**

1. Navigate to the `config/` folder inside your STABLE installation
2. Copy an existing config file (e.g., `Healthy.yaml`) or create a new one
3. Open it with any text editor (Notepad, TextEdit, nano, VS Code, etc.)

**Basic configuration template:**

```yaml
# config/MyStudy.yaml

# === DATA LOCATIONS ===
# Where your raw Leonardo force plate files are located
input_directory: "data/raw/MyStudy"

# Where STABLE will save analysis results (Excel, plots, etc.)
output_directory: "output/MyStudy"

# Where STABLE caches processed data (speeds up repeated analyses)
preprocessed_directory: "data/preprocessed/MyStudy"

# === PROCESSING OPTIONS ===
# Set to True if you've added/changed raw data since last run
rebuild_database: False

# Set to True to generate visualizations (slower but helpful)
generate_plots: True

# Leonardo force plates typically use 500 Hz (samples per second)
sample_rate: 500

# === WHICH DATA TO ANALYZE ===
# Specify patient IDs, or use ["all"] to process everyone
patients: ["BT009", "BT010"]

# Specify experiment/trial names, or use ["all"]
experiments: ["all"]

# === ANALYSIS METHODS ===
# Choose which types of analyses to perform

geometric_analysis:
  activated: True  # Basic sway measurements (path length, area, etc.)
  activated_pipelines: ["geom", "ell", "es"]

spectral_analysis:
  activated: True  # Frequency-domain analysis
  activated_pipelines: ["psd", "fourier"]

nonlinear_analysis:
  activated: True  # Advanced fractal and entropy methods
  activated_pipelines: ["dfa", "mfdfa", "ofsca", "fsofsca"]
```

**Understanding configuration options:**

**Pipeline toggles (activated_pipelines):**

Geometric (`geometric_analysis.activated_pipelines`)
- `geom`: General CoP geometry (path length, TOTEX, MDIST, RMS, CC area)
- `ell`: Confidence ellipse parameters
- `es`: Equilibrium score + sway angles

Spectral (`spectral_analysis.activated_pipelines`)
- `psd`: Welch PSD + MPF + frequency percentiles
- `fourier`: FFT + STFT + coherence

Nonlinear (`nonlinear_analysis.activated_pipelines`)
- `ent`: Entropy suite (sample, permutation, spectral, SVD, approximate)
- `mse`: Multiscale entropy
- `dfa`: DFA with frequency-specific windows
- `dfa_ac`: DFA with automatic crossover detection (experimental)
- `mfdfa`: Multifractal DFA
- `wtmm`: Wavelet transform modulus maxima
- `ofsca`: Oriented fractal scaling component analysis
- `fsofsca`: Frequency-specific OFSCA
- `fsofsca_ac`: FS-OFSCA with automatic crossovers (experimental)
- `higuchi`: Higuchi fractal dimension

Use `all` in any pipeline list to run every available analysis in that pipeline.

### Step 3: Run the Analysis

Once your data is organized and configuration file is ready, you're ready to run STABLE!

**Open your terminal and execute these commands:**

```bash
# Navigate to the STABLE folder
cd path/to/stable

# Activate the STABLE environment (required every time you use STABLE)
conda activate stable

# Run the analysis with your configuration file
python stable.py config/YourConfigFile.yaml
```

**Example:**
```bash
cd ~/stable
conda activate stable
python stable.py config/MyBalanceStudy.yaml
```

**What happens during the run:**

1. **First run (preprocessing):**
   - STABLE reads your raw force plate files
   - Applies calibration (if needed)
   - Calculates CoP trajectories
   - Creates a cached database file (`.h5` format) for faster future runs
   - This may take 5-30 minutes depending on data size

2. **Analysis:**
   - Runs all activated analysis pipelines (geometric, spectral, nonlinear)
   - Generates plots (if `generate_plots: True`)
   - Saves results to Excel and JSON files

3. **Completion:**
   - You'll see: "Analysis complete! Results saved to: output/YourDataset/"

**Subsequent runs:**
- Much faster (uses cached data)
- Only re-run preprocessing if you change raw data (set `rebuild_database: True`)

**Important Notes:**

- **First run**: Set `rebuild_database: True` in your config file
- **After adding new data**: Set `rebuild_database: True` again
- **Normal runs**: Keep `rebuild_database: False` (much faster)
- **Faster iterations**: Set `generate_plots: False` to skip visualization
- **Progress monitoring**: Watch the terminal — STABLE prints status updates

**Troubleshooting:**

| Error | Solution |
|-------|----------|
| `conda: command not found` | Conda not installed — see [Prerequisites](#prerequisites) |
| `No module named 'core'` | Run `pip install -e .` in the stable directory |
| `FileNotFoundError: config/...` | Check config file path is correct |
| `KeyError: 'NovStratDB100.mdb'` | Verify your data directory contains required files |

### Step 3.5: Exporting Raw Force Measurements to Excel

STABLE can export raw force measurements from all channels directly to Excel files, making it easy to:
- Inspect raw sensor data
- Perform custom analyses
- Import data into other software
- Share raw measurements with collaborators

**Two ways to export:**

**Option 1: Export alongside main analysis**

Add this line to your configuration file:

```yaml
# In your config file (e.g., config/MyStudy.yaml)
export_raw_force_to_excel: True
```

Then run STABLE normally:
```bash
python stable.py config/MyStudy.yaml
```

**Option 2: Export only (standalone script)**

If you only want to export raw data without running the full analysis pipeline:

```bash
python export_raw_force_to_excel.py config/MyStudy.yaml
```

**Output files:**

Excel files will be saved in `output_directory/raw_force_excel/` with the naming convention:

```
BT00XX_XXX_VY_Z.xlsx
```

Where:
- `BT00XX` = Patient reference (e.g., BT009)
- `XXX` = Experiment type (e.g., 1L_EO, Rom_EC, Cog_EO)
- `VY` = Visit number (V0, V3, etc.)
- `Z` = Measurement ID/repetition (0, 1, 2, etc.)

**Example output files:**
```
BT009_1L_EO_V0_0.xlsx       # Patient BT009, One-Leg Eyes-Open, Visit 0, First measurement
BT009_1L_EO_V0_1.xlsx       # Patient BT009, One-Leg Eyes-Open, Visit 0, Second measurement
BT009_Rom_EC_V3_0.xlsx      # Patient BT009, Romberg Eyes-Closed, Visit 3, First measurement
BT010_Cog_EO_V0_0.xlsx      # Patient BT010, Cognitive Eyes-Open, Visit 0, First measurement
```

**Excel file contents:**

Each Excel file contains the following columns:

| Column | Description | Units |
|--------|-------------|-------|
| `Time_s` | Time stamps | seconds |
| `Channel_0_Force_kN` | Force sensor 0 (rear-left) | kilonewtons |
| `Channel_1_Force_kN` | Force sensor 1 (rear-right) | kilonewtons |
| `Channel_2_Force_kN` | Force sensor 2 (front-right) | kilonewtons |
| `Channel_3_Force_kN` | Force sensor 3 (front-left) | kilonewtons |
| `Channel_4_Unknown` | Channel 4 (purpose varies) | varies |
| `Total_Force_kN` | Sum of all 4 force sensors | kilonewtons |
| `Left_Force_kN` | Left side force (Ch0 + Ch3) | kilonewtons |
| `Right_Force_kN` | Right side force (Ch1 + Ch2) | kilonewtons |

**Filtering which measurements to export:**

To export only specific patients or experiments, modify your config file:

```yaml
# Export only specific patients
patients: ["BT009", "BT010"]

# Export only specific experiment types
experiments: ["1L_EO", "1L_EC", "Rom_EO"]

# Or export everything
patients: ["all"]
experiments: ["all"]
```

**Notes:**
- The export uses the raw, calibrated force measurements before any preprocessing
- Sample rate is 500 Hz (adjustable in config if your device uses a different rate)
- Files can be quite large for long measurements (typical: 1-5 MB per file)
- The standalone script is faster if you only need raw data exports

### Step 4: Understanding Your Results

After STABLE completes, you'll find several output files in your `output_directory`:

**Primary results file:**
- **`results.xlsx`** — Main results spreadsheet with one row per trial
  - Open with Excel, LibreOffice, or Google Sheets
  - Contains all computed metrics (geometric, spectral, nonlinear)
  - Ready for statistical analysis or graphing

**Additional outputs:**
- **`results.json.gz`** — Complete results in structured format (for programming)
- **`patient_morpho_data.csv`** — Patient demographics summary
- **`geometric_analysis/`** — Plots and detailed geometric metrics
- **`spectral_analysis/`** — Frequency domain plots and power spectra
- **`nonlinear_analysis/`** — Fractal analysis plots and entropy measures

**Understanding key metrics in `results.xlsx`:**

| Metric Category | Key Columns | Clinical Interpretation |
|-----------------|-------------|------------------------|
| **Basic Sway** | `path_length`, `TOTEX_AP`, `TOTEX_ML` | Larger values = more sway = poorer balance |
| **Sway Area** | `95_CC_Area`, `ellipse_area` | Larger area = more instability |
| **Sway Speed** | `MVELO_AP`, `MVELO_ML` | Higher velocity = more corrections needed |
| **Frequency** | `MPF`, `visual_vestibular_power` | Which sensory systems are active |
| **Fractal Scaling** | `H1_proprioceptive`, `H1_visual_vestibular` | Temporal correlations in postural control |
| **Complexity** | `sample_entropy`, `permutation_entropy` | Regularity vs. randomness of sway |

**Next steps for analysis:**
1. **Compare groups**: Import `results.xlsx` into your statistics software (SPSS, R, Python)
2. **Visualize trends**: Create plots comparing patients, conditions, or time points
3. **Statistical testing**: Run t-tests, ANOVA, or regression models on key metrics
4. **Review plots**: Check `output/*/plots/` folders for visual quality control

### Common Workflows

<details>
  <summary><strong>Example Analysis Scenarios</strong> (Click to expand)</summary>

**Scenario 1: Comparing Healthy Controls vs. Patients**

```yaml
# config/HealthyControls.yaml
input_directory: "data/raw/HealthyControls"
output_directory: "output/HealthyControls"
patients: ["all"]
# ... rest of config

# config/PatientGroup.yaml
input_directory: "data/raw/PatientGroup"
output_directory: "output/PatientGroup"
patients: ["all"]
# ... same analysis settings
```

Run both:
```bash
python stable.py config/HealthyControls.yaml
python stable.py config/PatientGroup.yaml
```

Then compare the two `results.xlsx` files in your statistical software.

**Scenario 2: Eyes Open vs. Eyes Closed within Same Patients**

Use the `experiments` field to filter:
```yaml
patients: ["all"]
experiments: ["EyesOpen", "EyesClosed"]  # Match your trial names
```

The results file will have separate rows for each condition — use the `experiment` column to group them.

**Scenario 3: Longitudinal Study (Pre vs. Post Treatment)**

Organize data by time point:
```
data/raw/Baseline/
data/raw/Week4/
data/raw/Week8/
```

Run separate analyses:
```bash
python stable.py config/Baseline.yaml
python stable.py config/Week4.yaml
python stable.py config/Week8.yaml
```

Merge the results files using patient IDs.

**Scenario 4: Quick Exploratory Analysis**

First, run with minimal analyses to get quick results:
```yaml
generate_plots: False  # Skip plotting for speed
geometric_analysis:
  activated: True
  activated_pipelines: ["geom"]  # Just basic metrics
spectral_analysis:
  activated: False
nonlinear_analysis:
  activated: False
```

Once you see interesting patterns, re-run with full analyses:
```yaml
generate_plots: True
geometric_analysis:
  activated_pipelines: ["all"]
spectral_analysis:
  activated: True
nonlinear_analysis:
  activated: True
```

</details>

### Data Layout

<details>
  <summary> Details (Click to expand) </summary>

STABLE expects dataset folders that match your `input_directory` and `preprocessed_directory` paths:

```
data/raw/<Dataset>/
├── NovStratDB100.mdb        # Force plate database
├── patient_data.csv         # Generated if missing
└── RawData/                 # Raw trials (.mld) + optional .png exports

data/preprocessed/<Dataset>/force_plate_data.h5  # Cached preprocessing output

data/calibration_data/
├── mes/                     # Calibration measurements (.mld)
└── ref/                     # Reference CoP trajectories (.csv)
```

</details>

### Data Preprocessing Pipeline

<details>
  <summary> Details (Click to expand) </summary>

STABLE builds a cached HDF5 database in `data/preprocessed/<Dataset>/force_plate_data.h5`. The high-level flow is:

1. Sensor calibration (once per run)
   - Load calibration trials from `data/calibration_data/mes/*.mld` and reference CoP from `data/calibration_data/ref/*.csv`.
   - Parse Leonardo headers (`CalibCh`) and apply per-channel calibration: `value2 * (raw - value1) / 1000`.
   - Compute preliminary CoP using forward-backward Butterworth low-pass filtering (10 Hz) on the force channels.
   - Fit the 4 sensor positions with bounded least squares (`scipy.optimize.least_squares`) against reference CoP.
2. Per-trial preprocessing
   - Read each `.mld` file, apply calibration, trim `signal_offset` samples, and compute time/force/CoP features.
   - Derive `F_left`, `F_right`, `CoP_X/Y`, velocities, heading, and energy/power traces.
   - Discard outliers (`|CoP_vel| < 50` and length > 4000 samples) and store cleaned signals in HDF5.

Implementation references: `core/utils/mechanographe_utils.py` (calibration + CoP) and `stable.py` (`_preprocess_*`).

</details>

### Project Layout

<details>
  <summary> Details (Click to expand) </summary>

The repository is organized by purpose to keep code, configuration, data, and outputs clearly separated.

**Top-level**

| Path | Purpose |
|------|---------|
| `stable.py` | CLI entry point and pipeline runner |
| `core/` | Analysis library (pipelines, utilities, statistics) |
| `config/` | Experiment configuration files (YAML) |
| `data/` | Datasets + calibration assets (see Data Layout) |
| `output/` | Generated results per dataset |
| `media/` | Documentation figures |
| `scripts/` | Helper scripts and utilities |
| `requirements.txt`, `pyproject.toml`, `setup.py`, `setup.cfg`, `MANIFEST.in`, `setup_stable.sh` | Packaging + environment setup |
| `README.md`, `LICENSE` | Project documentation |

**Core library**

- `core/analysis_pipelines/`: geometric, spectral, and nonlinear pipelines
- `core/utils/`: I/O, plotting, preprocessing, and helpers
- `core/statistics/`: downstream statistical analysis scripts

**Generated artifacts**

- `stable.egg-info/`, `__pycache__/`: build/import artifacts created by installs and execution

</details>

### Output

<details>
  <summary> Details (Click to expand) </summary>

STABLE writes per-dataset artifacts into `output/<Dataset>`:

- `results.xlsx`: Flattened metrics table (one row per test)
- `results.json.gz`: Nested results archive (compressed JSON)
- `patient_morpho_data.csv`: Patient metadata summary
- Pipeline JSON + plots under `geometric_analysis/`, `spectral_analysis/`, and `nonlinear_analysis/`

</details>
</details>

---

## Frequently Asked Questions

<details>
  <summary><strong>Common Questions and Troubleshooting</strong> (Click to expand)</summary>

### Data and File Format Questions

**Q: My force plate isn't Leonardo — can I still use STABLE?**
A: Yes, but you'll need to adapt the data loading code. See [Adapting to Other Force Plates](#adapting-to-other-force-plates) for a complete guide.

**Q: What if I only have CSV files of CoP data?**
A: You can adapt STABLE to read CSV files. The key is ensuring your CSV contains:
- Time column
- CoP X and Y coordinates
- Patient identifiers
See the "Using Raw CSV/TXT Data" section under [Adapting to Other Force Plates](#adapting-to-other-force-plates).

### Technical Issues

**Q: I get "ModuleNotFoundError" when running STABLE**
A:
1. Ensure you activated the environment: `conda activate stable`
2. Reinstall dependencies: `pip install -r requirements.txt`
3. Install STABLE package: `pip install -e .`

**Q: The analysis crashes with a memory error**
A: For very large datasets:
1. Process patients in batches using the `patients` field
2. Disable plot generation: `generate_plots: False`
3. Close other applications to free RAM
4. Consider running on a machine with more memory

**Q: Plots aren't being generated**
A: Check:
1. `generate_plots: True` in your config file
2. Output directory is writable
3. Matplotlib backend issues (try running: `export MPLBACKEND=Agg` before running STABLE on servers)

**Q: Results look unexpected or wrong**
A: Troubleshooting steps:
1. Verify raw data is correct (inspect a few `.mld` files with Leonardo software)
2. Check `sample_rate` matches your force plate
3. Look at generated plots for quality control
4. Verify calibration was applied correctly (Leonardo systems)
5. Compare one trial against manufacturer's software results

### Getting More Help

**Q: I have a question not answered here**
A:
1. Check the detailed documentation sections above
2. Search [GitHub Issues](https://github.com/mona-hussain/stable/issues) — your question may already be answered
3. Open a new issue with:
   - Your STABLE version (`git log -1 --oneline`)
   - Operating system
   - Configuration file (anonymized)
   - Error messages or unexpected output
   - What you've already tried

**Q: I found a bug or want to suggest a feature**
A: Please [open a GitHub Issue](https://github.com/mona-hussain/stable/issues/new) with details!

**Q: Can I contribute to STABLE?**
A: Absolutely! Contributions are welcome:
- Bug fixes
- New analysis methods
- Force plate adapters for other manufacturers
- Documentation improvements
- See the repository for contribution guidelines

</details>

---

## Adapting to Other Force Plates

<details>
  <summary><strong>Guide for Using Non-Leonardo Force Plate Systems</strong> (Click to expand)</summary>

### Overview

STABLE is **specifically optimized for Leonardo Mechanography force plates**, but the core analysis algorithms (geometric, spectral, fractal) are universal and can work with **any force plate system**. However, you'll need to adapt the data preprocessing pipeline to read your specific file formats.

### What Needs to Change

The following components are Leonardo-specific and require modification:

| Component | Leonardo-Specific Element | What You Need to Change |
|-----------|---------------------------|-------------------------|
| **File Format Reading** | `.mld` binary files + `.mdb` database | Write a parser for your force plate's output format |
| **Calibration System** | Leonardo sensor calibration headers | Implement your system's calibration approach |
| **CoP Calculation** | Leonardo 4-sensor geometry | Adapt to your force plate's sensor configuration |
| **Metadata Extraction** | Leonardo database queries | Extract patient/trial info from your data source |

### Step-by-Step Adaptation Guide

#### 1. Understand Your Force Plate Output

**Before coding, document:**

- **File format**: What format does your force plate export? (CSV, TXT, binary, proprietary?)
- **Data structure**: What signals are recorded? (Force X/Y/Z, CoP X/Y, moments, pressure distribution?)
- **Sampling rate**: How many samples per second?
- **Calibration**: Does your system require calibration? How is it stored?
- **Metadata**: How are patient IDs, trial names, and demographics stored?

**Common force plate systems:**
- **AMTI**: Typically exports `.txt` or `.csv` files with force/moment channels
- **Kistler**: Binary `.c3d` files or ASCII exports
- **Bertec**: `.txt`, `.csv`, or `.c3d` formats
- **Wii Balance Board**: Custom software outputs, often CSV
- **Other clinical systems**: Proprietary formats — check manufacturer documentation

#### 2. Create a Custom Data Loader

You'll need to write Python code to replace the Leonardo-specific data loading functions.

**Files to modify:**

- [core/utils/mechanographe_utils.py](core/utils/mechanographe_utils.py) — Leonardo-specific I/O and calibration
- [stable.py](stable.py) — Main preprocessing functions (`_preprocess_*`)

**Key functions to replace:**

```python
# In core/utils/mechanographe_utils.py

def load_mld_file(filepath):
    """
    CURRENT: Reads Leonardo .mld binary files

    YOUR TASK: Replace with a function that reads YOUR force plate format

    MUST RETURN: Dictionary with standardized structure:
    {
        'time': np.array,      # Time vector (seconds)
        'force_x': np.array,   # Mediolateral force (N)
        'force_y': np.array,   # Anteroposterior force (N)
        'force_z': np.array,   # Vertical force (N)
        'cop_x': np.array,     # CoP X-coordinate (mm or m)
        'cop_y': np.array,     # CoP Y-coordinate (mm or m)
        'sample_rate': float,  # Sampling frequency (Hz)
        'trial_name': str,     # Unique trial identifier
        'patient_id': str,     # Patient identifier
    }
    """
    # Replace Leonardo-specific code here
    pass

def calibrate_force_plate(calibration_files):
    """
    CURRENT: Leonardo sensor calibration using .mld headers

    YOUR TASK: Implement calibration for your system
    (Skip if your force plate provides pre-calibrated data)
    """
    pass

def calculate_cop(force_data, sensor_geometry):
    """
    CURRENT: CoP calculation for Leonardo 4-sensor configuration

    YOUR TASK: Adapt if your sensor geometry differs
    (Skip if your force plate outputs CoP directly)

    Standard CoP calculation:
    CoP_x = -Moment_y / Force_z
    CoP_y = Moment_x / Force_z
    """
    pass
```

**Example: Reading CSV files from a generic force plate**

```python
import pandas as pd
import numpy as np

def load_custom_force_plate_csv(filepath):
    """
    Example: Load CSV with columns: Time, Fx, Fy, Fz, CoP_X, CoP_Y
    """
    df = pd.read_csv(filepath)

    # Extract patient/trial info from filename
    # e.g., "Patient_001_Trial_EO.csv"
    filename = os.path.basename(filepath)
    patient_id = filename.split('_')[1]
    trial_name = filename.split('_')[-1].replace('.csv', '')

    # Convert to STABLE's expected format
    return {
        'time': df['Time'].values,
        'force_x': df['Fx'].values,
        'force_y': df['Fy'].values,
        'force_z': df['Fz'].values,
        'cop_x': df['CoP_X'].values,
        'cop_y': df['CoP_Y'].values,
        'sample_rate': 1.0 / np.mean(np.diff(df['Time'].values)),
        'trial_name': trial_name,
        'patient_id': patient_id,
    }
```

#### 3. Modify the Preprocessing Pipeline

In [stable.py](stable.py), locate the `_preprocess_database()` function (around line 200-400). This function:
1. Reads Leonardo database metadata
2. Loads `.mld` files
3. Applies calibration
4. Computes CoP trajectories
5. Stores data in HDF5 format

**Replace Leonardo-specific calls with your custom loader:**

```python
# BEFORE (Leonardo-specific):
from core.utils.mechanographe_utils import load_mld_file

for trial_file in trial_files:
    trial_data = load_mld_file(trial_file)
    # ... processing ...

# AFTER (your custom format):
from your_module import load_custom_force_plate_csv  # Your function

for trial_file in trial_files:
    trial_data = load_custom_force_plate_csv(trial_file)
    # ... processing remains the same ...
```

#### 4. Handle Patient Metadata

Leonardo systems store patient demographics in `NovStratDB100.mdb`. For other systems:

**Option A: Create a `patient_data.csv` file manually**

```csv
patient_id,height_cm,weight_kg,age,sex,diagnosis
P001,170,70,35,M,Healthy
P002,165,60,28,F,Healthy
```

Place this in your `input_directory`. STABLE will automatically load it.

**Option B: Modify metadata extraction**

Edit the `_load_patient_metadata()` function in [stable.py](stable.py) to read from your source (database, Excel, JSON, etc.).

#### 5. Test and Validate

After making changes:

1. **Test with one trial first:**
   ```yaml
   patients: ["TestPatient001"]
   experiments: ["FirstTrial"]
   rebuild_database: True
   ```

2. **Verify the HDF5 cache:**
   ```python
   import h5py
   h5_file = h5py.File('data/preprocessed/MyData/force_plate_data.h5', 'r')
   print(h5_file.keys())  # Should show your trials
   ```

3. **Check output:**
   - Does `results.xlsx` contain expected metrics?
   - Do plots look reasonable?

4. **Compare with known values:**
   - If possible, validate against manufacturer's software or published norms

### Using Raw CSV/TXT Data (No Database)

If you have simple CSV/TXT files without a database:

1. **Organize files by patient:**
   ```
   data/raw/MyStudy/
   ├── Patient001/
   │   ├── trial_EO.csv
   │   └── trial_EC.csv
   ├── Patient002/
   │   ├── trial_EO.csv
   │   └── trial_EC.csv
   └── patient_data.csv
   ```

2. **Create `patient_data.csv`:**
   ```csv
   patient_id,height_cm,weight_kg,age,sex
   Patient001,175,75,30,M
   Patient002,162,58,25,F
   ```

3. **Simplify preprocessing:**
   - Remove database reading code
   - Iterate through patient folders directly
   - Load trials from each folder

### Summary Checklist

- [ ] Document your force plate's output format (file types, data structure)
- [ ] Write a custom loader function that returns standardized data dictionary
- [ ] Replace Leonardo-specific imports in `stable.py`
- [ ] Create or adapt patient metadata source (`patient_data.csv`)
- [ ] Remove calibration code if not needed for your system
- [ ] Test with a single trial first
- [ ] Validate output against known values
- [ ] Consider contributing your adapter back to the community

</details>

---

## Citation

If you use STABLE in your research, please cite:

```bibtex
@article{hussain2026postural,
  author    = {Hussain, Mona and Leboutet, Quentin and Mangalam, Madhur and
               Bonfert, Michaela V. and Roell, Lukas and Yilmaz, Deniz and
               Deller, Lena and Spaeth, Johanna and Theis, Nina and
               Sagstetter, Linda and Jannan, Jasmin and Roeh, Astrid and
               Schmitt, Andrea and Falkai, Peter and Maurus, Isabel},
  title     = {Postural Control in Schizophrenia Spectrum Disorders:
               Frequency-Specific Fractal Signatures Reveal Geometric
               Reorganization of Balance},
  note      = {Submitted for publication},
  year      = {2026}
}
```

**Note**: This work is currently under review. Citation information will be updated upon acceptance.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Contact

For questions, bug reports, or feature requests:

- **Mona Hussain** — [Mona.Hussain@med.uni-muenchen.de](mailto:Mona.Hussain@med.uni-muenchen.de)

