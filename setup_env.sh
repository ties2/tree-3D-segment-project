#!/bin/bash
# =============================================================================
# Peren 2.0 — Environment Setup
# =============================================================================
# Usage: source setup_env.sh
#
# Sets $PEREN_ROOT and all derived paths. All scripts use these env vars
# instead of hardcoded absolute paths. Run this BEFORE any pipeline command.
# =============================================================================

# Get the absolute path of the script location
export PEREN_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

# Automatically activate virtual environment if it exists
if [ -d "$PEREN_ROOT/.venv/bin" ]; then
    export PATH="$PEREN_ROOT/.venv/bin:$PATH"
fi

# Core directories
export PEREN_WORKING_DIR="$PEREN_ROOT"
export PEREN_DATASET_DIR="$PEREN_ROOT/data"
export PEREN_MODELS_DIR="$PEREN_ROOT/models"
export PEREN_CONFIG_DIR="$PEREN_ROOT/config"
export PEREN_LOG_DIR="$PEREN_ROOT/logs"
export PEREN_REPORTS_DIR="$PEREN_ROOT/reports"
export PEREN_OUTPUT_DIR="$PEREN_ROOT/output"

# MLflow — store runs locally under project root
export MLFLOW_TRACKING_URI="file://$PEREN_ROOT/mlruns"

# Add root to PYTHONPATH so all imports work from anywhere
export PYTHONPATH="$PEREN_ROOT:$PEREN_ROOT/:$PYTHONPATH"

# Create directories if they don't exist
mkdir -p "$PEREN_DATASET_DIR"
mkdir -p "$PEREN_MODELS_DIR"
mkdir -p "$PEREN_CONFIG_DIR"
mkdir -p "$PEREN_LOG_DIR"
mkdir -p "$PEREN_REPORTS_DIR"
mkdir -p "$PEREN_OUTPUT_DIR"

echo "------------------------------------------------"
echo "  Peren 2.0 Environment Activated"
echo "  Root:    $PEREN_ROOT"
echo "  Data:    $PEREN_DATASET_DIR"
echo "  Models:  $PEREN_MODELS_DIR"
echo "  Logs:    $PEREN_LOG_DIR"
echo "  MLflow:  $MLFLOW_TRACKING_URI"
echo "  Python:  $(which python)"
echo "------------------------------------------------"