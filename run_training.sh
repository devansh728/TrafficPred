#!/bin/bash

# Urban Traffic Prediction System - Complete Training Pipeline
# This script runs the full machine learning pipeline from data ingestion to evaluation

set -e  # Exit on any error

echo "🚦 Urban Traffic Prediction System - Training Pipeline"
echo "======================================================"

# Configuration
CONFIG_FILE="config.yaml"
LOG_FILE="logs/pipeline.log"

# Create necessary directories
echo "📁 Setting up directory structure..."
mkdir -p data/raw data/processed models reports logs notebooks

# Start timing
START_TIME=$(date +%s)

# Function to log with timestamp
log_message() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_FILE"
}

# Function to check Python module availability
check_requirements() {
    log_message "🔍 Checking Python requirements..."
    
    # Check if virtual environment is activated
    if [[ "$VIRTUAL_ENV" != "" ]]; then
        log_message "✅ Virtual environment detected: $VIRTUAL_ENV"
    elif [[ "$CONDA_DEFAULT_ENV" != "" ]]; then
        log_message "✅ Conda environment detected: $CONDA_DEFAULT_ENV"
    else
        log_message "⚠️  No virtual environment detected. Proceeding anyway..."
    fi
    
    # Try to import key packages
    python -c "
import pandas, numpy, sklearn, xgboost, prophet, implicit
print('✅ All required packages available')
" 2>/dev/null || {
        log_message "❌ Missing required packages. Please run: pip install -r requirements.txt"
        exit 1
    }
}

# Function to run a Python script with error handling
run_python_script() {
    local script_name="$1"
    local description="$2"
    
    log_message "🚀 Starting: $description"
    log_message "   Running: python $script_name"
    
    if python "$script_name" 2>&1 | tee -a "$LOG_FILE"; then
        log_message "✅ Completed: $description"
    else
        log_message "❌ Failed: $description"
        log_message "   Check logs for details: $LOG_FILE"
        exit 1
    fi
}

# Main pipeline
main() {
    log_message "🎯 Starting complete training pipeline..."
    
    # Step 0: Check requirements
    check_requirements
    
    # Step 1: Data Ingestion
    log_message ""
    log_message "=== STEP 1: DATA INGESTION ==="
    run_python_script "src/data_ingest.py" "Data ingestion from APIs"
    log_message "📊 Data files created in data/raw/"
    
    # Step 2: Data Preprocessing
    log_message ""
    log_message "=== STEP 2: DATA PREPROCESSING ==="
    run_python_script "src/preprocess.py" "Feature engineering and data preprocessing"
    log_message "🔧 Processed features saved to data/processed/"
    
    # Step 3: ALS Training
    log_message ""
    log_message "=== STEP 3: ALS MATRIX FACTORIZATION ==="
    run_python_script "src/train/train_als.py" "ALS latent factor modeling"
    log_message "🧮 ALS factors saved to models/"
    
    # Step 4: Prophet Training
    log_message ""
    log_message "=== STEP 4: PROPHET TIME SERIES ==="
    run_python_script "src/train/train_prophet.py" "Prophet time series forecasting"
    log_message "📈 Prophet models saved to models/"
    
    # Step 5: XGBoost Training
    log_message ""
    log_message "=== STEP 5: XGBOOST REGRESSION ==="
    run_python_script "src/train/train_xgb.py" "XGBoost gradient boosting"
    log_message "🌲 XGBoost model saved to models/"
    
    # Step 6: Ensemble Training
    log_message ""
    log_message "=== STEP 6: ENSEMBLE COMBINATION ==="
    run_python_script "src/train/train_ensemble.py" "Ensemble model stacking"
    log_message "🎭 Ensemble weights saved to models/"
    
    # Step 7: Model Evaluation
    log_message ""
    log_message "=== STEP 7: MODEL EVALUATION ==="
    run_python_script "src/evaluate.py" "Comprehensive model evaluation"
    log_message "📋 Evaluation reports saved to reports/"
    
    # Calculate total time
    END_TIME=$(date +%s)
    DURATION=$((END_TIME - START_TIME))
    HOURS=$((DURATION / 3600))
    MINUTES=$(((DURATION % 3600) / 60))
    SECONDS=$((DURATION % 60))
    
    log_message ""
    log_message "🎉 PIPELINE COMPLETED SUCCESSFULLY!"
    log_message "⏱️  Total time: ${HOURS}h ${MINUTES}m ${SECONDS}s"
    log_message ""
    
    # Display results summary
    display_results_summary
}

# Function to display results summary
display_results_summary() {
    echo "📊 TRAINING RESULTS SUMMARY"
    echo "=========================="
    
    # Check if evaluation results exist
    if [[ -f "reports/evaluation_results.json" ]]; then
        echo "📈 Model Performance:"
        python -c "
import json
with open('reports/evaluation_results.json', 'r') as f:
    results = json.load(f)
    metrics = results.get('overall_metrics', {})
    print(f'   MAE:  {metrics.get(\"mae\", \"N/A\"):.4f}')
    print(f'   RMSE: {metrics.get(\"rmse\", \"N/A\"):.4f}')
    print(f'   R²:   {metrics.get(\"r2\", \"N/A\"):.4f}')
    print(f'   MAPE: {metrics.get(\"mape\", \"N/A\"):.2f}%')
" 2>/dev/null || echo "   Results parsing failed"
    else
        echo "   Evaluation results not found"
    fi
    
    echo ""
    echo "📁 Generated Files:"
    echo "   📊 Data: $(find data -name "*.parquet" | wc -l) parquet files"
    echo "   🤖 Models: $(find models -name "*.pkl" -o -name "*.json" | wc -l) model files"
    echo "   📋 Reports: $(find reports -name "*" -type f | wc -l) report files"
    
    echo ""
    echo "🔍 Next Steps:"
    echo "   1. Review reports/evaluation_report.md for detailed analysis"
    echo "   2. Open reports/interactive_dashboard.html in your browser"
    echo "   3. Check notebooks/example_inference.ipynb for usage examples"
    echo "   4. Use the trained models for predictions with src/predict.py"
    
    echo ""
    echo "📚 Key Files:"
    echo "   • Training log: $LOG_FILE"
    echo "   • Configuration: $CONFIG_FILE"
    echo "   • Feature list: data/processed/feature_columns.txt"
    echo "   • Model metadata: models/*_metadata.json"
}

# Handle interruption gracefully
cleanup() {
    log_message "⚠️  Pipeline interrupted by user"
    exit 130
}

# Trap Ctrl+C
trap cleanup SIGINT

# Check if config file exists
if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "❌ Configuration file not found: $CONFIG_FILE"
    echo "   Please ensure config.yaml exists in the current directory"
    exit 1
fi

# Check if we're in the right directory
if [[ ! -d "src" ]]; then
    echo "❌ Source directory not found. Please run this script from the project root."
    exit 1
fi

# Run main pipeline
main

echo ""
echo "🚦 Traffic prediction system ready for use!"
echo "   For help: python src/predict.py --help"
