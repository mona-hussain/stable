#
# Copyright(c) 2026 Mona Y. Hussain. Licensed under the MIT License <http://opensource.org/licenses/MIT>.
#

#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

# Check if the current shell is bash
if [ -z "$BASH_VERSION" ]; then
    echo "Error: This script must be run in bash." >&2
    exit 1
fi

# Determine conda distribution path
COMMON_CONDA_PATHS=("$HOME/anaconda3" "$HOME/miniforge3" "$HOME/mambaforge3" "$HOME/condaforge3")
for path in "${COMMON_CONDA_PATHS[@]}"; do
    if [ -d "$path" ]; then
        CONDA_PATH="$path"
        break
    fi
done

# If no valid conda path is found, prompt the user
if [ -z "$CONDA_PATH" ]; then
    echo "Error: No conda distribution found in common locations. Please set the CONDA_PATH variable manually." >&2
    exit 1
fi

# Global variables
PYTHON_VERSION="3.12.9"
ENV_NAME="stable"

log() {
    local type=$1
    local message=$2
    local len=${#message}
    local border=$(printf '%*s' "$((len + 4))" | tr ' ' '#')

    # Colors
    local NC="\033[0m" # No Color
    local GREEN="\033[0;32m"
    local YELLOW="\033[0;33m"
    local RED="\033[0;31m"

    # Choosing color based on message type
    local COLOR="$NC"
    case "$type" in
        DEBUG) COLOR="$NC" ;;
        INFO) COLOR="$GREEN" ;;
        WARNING) COLOR="$YELLOW" ;;
        ERROR) COLOR="$RED" ;;
    esac

    # Printing the message
    echo -e "${COLOR}${border}${NC}"
    echo -e "${COLOR}# $message #${NC}"
    echo -e "${COLOR}${border}${NC}"
}

# Setup conda environment
setup_conda_environment() {
    log "INFO" "Setting up Python virtual environment named $ENV_NAME with conda"
    echo "Checking conda installation."
    if ! command -v conda &> /dev/null; then
        log "ERROR" "conda could not be found, please install it first."
        exit 1
    fi

    # Check if the $ENV_NAME environment exists
    if (conda env list | grep -q "$ENV_NAME"); then
        echo "$ENV_NAME environment already exists."
        local regenerate=${1:-false}
        if [ "$regenerate" = true ]; then
            echo "Regenerating $ENV_NAME environment."
            conda remove -n $ENV_NAME --all -y
            conda create -n $ENV_NAME python=$PYTHON_VERSION -y
        fi
    else
        echo "$ENV_NAME environment doesn't exist."
        echo "Creating the $ENV_NAME environment."
        conda create -n $ENV_NAME python=$PYTHON_VERSION -y
    fi
    echo "Activating $ENV_NAME environment."
    source $CONDA_PATH/bin/activate $ENV_NAME
}

# Install the required python packages
install_required_packages() {
    ### UPGRADE PIP ###
    log "INFO" "Upgrading pip"
    pip install --upgrade pip || { log "ERROR" "Failed to upgrade pip"; exit 1; }

    ### GENERAL PACKAGES ###
    log "INFO" "Installing Python packages from requirements.txt"
    if [ -f requirements.txt ]; then
        pip install -r requirements.txt || { log "ERROR" "Failed to install packages from requirements.txt"; exit 1; }
    else
        log "ERROR" "requirements.txt not found."
        exit 1
    fi
}

# Function to check the OS and install mdbtools
install_mdbtools() {
    if [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        if ! command -v brew &> /dev/null; then
            echo "Homebrew is not installed. Installing Homebrew first..."
            /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
        fi
        echo "Installing mdbtools via Homebrew on macOS..."
        brew install mdbtools
        brew install gsl
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Linux
        if command -v apt-get &> /dev/null; then
            echo "Installing mdbtools via apt-get on Linux..."
            sudo apt-get update -y
            sudo apt-get install -y mdbtools
        else
            echo "Unsupported package manager. Please install mdbtools manually."
            exit 1
        fi
    else
        echo "Unsupported OS. Please install mdbtools manually."
        exit 1
    fi
}

# Function to install the toolchain that will be used to compile the C/C++ code part of the project
setup_toolchain() {
    if [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        if ! command -v brew &> /dev/null; then
            echo "Homebrew is not installed. Installing Homebrew first..."
            /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
        fi
        echo "Installing toolchain via Homebrew on macOS..."
        brew install llvm
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Linux
        if command -v apt-get &> /dev/null; then
            echo "Installing toolchain via apt-get on Linux..."
            sudo apt-get update -y
            sudo apt-get install -y build-essential clang
        else
            echo "Unsupported package manager. Please install toolchain manually."
            exit 1
        fi
    else
        echo "Unsupported OS. Please install toolchain manually."
        exit 1
    fi
}

# Main execution
setup_conda_environment "$1"
setup_toolchain
install_required_packages
install_mdbtools
log "INFO" "Installing..."
pip install -e .
log "INFO" "Done!"
