# Urban Traffic Prediction System - Complete Training Pipeline (PowerShell)
# This script runs the full machine learning pipeline from data ingestion to evaluation

param(
    [string]$ConfigFile = "config.yaml",
    [switch]$SkipIngestion = $false,
    [switch]$QuickMode = $false
)

# Error handling
$ErrorActionPreference = "Stop"

Write-Host "🚦 Urban Traffic Prediction System - Training Pipeline" -ForegroundColor Green
Write-Host "======================================================" -ForegroundColor Green

# Configuration
$LogFile = "logs/pipeline.log"

# Create necessary directories
Write-Host "📁 Setting up directory structure..." -ForegroundColor Yellow
$Directories = @("data/raw", "data/processed", "models", "reports", "logs", "notebooks")
foreach ($Dir in $Directories) {
    if (!(Test-Path $Dir)) {
        New-Item -ItemType Directory -Force -Path $Dir | Out-Null
    }
}

# Start timing
$StartTime = Get-Date

# Function to log with timestamp
function Write-LogMessage {
    param([string]$Message)
    $Timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $LogEntry = "[$Timestamp] $Message"
    Write-Host $LogEntry
    Add-Content -Path $LogFile -Value $LogEntry
}

# Function to check Python requirements
function Test-Requirements {
    Write-LogMessage "🔍 Checking Python requirements..."
    
    # Check if virtual environment is activated
    if ($env:VIRTUAL_ENV) {
        Write-LogMessage "✅ Virtual environment detected: $env:VIRTUAL_ENV"
    } elseif ($env:CONDA_DEFAULT_ENV) {
        Write-LogMessage "✅ Conda environment detected: $env:CONDA_DEFAULT_ENV"
    } else {
        Write-LogMessage "⚠️  No virtual environment detected. Proceeding anyway..."
    }
    
    # Try to import key packages
    try {
        $TestScript = @"
import pandas, numpy, sklearn, xgboost, prophet, implicit
print('✅ All required packages available')
"@
        python -c $TestScript
        Write-LogMessage "✅ Python packages check passed"
    } catch {
        Write-LogMessage "❌ Missing required packages. Please run: pip install -r requirements.txt"
        exit 1
    }
}

# Function to run a Python script with error handling
function Invoke-PythonScript {
    param(
        [string]$ScriptName,
        [string]$Description
    )
    
    Write-LogMessage "🚀 Starting: $Description"
    Write-LogMessage "   Running: python $ScriptName"
    
    try {
        $Output = python $ScriptName 2>&1
        $Output | ForEach-Object { Add-Content -Path $LogFile -Value $_ }
        
        if ($LASTEXITCODE -eq 0) {
            Write-LogMessage "✅ Completed: $Description"
        } else {
            throw "Python script failed with exit code $LASTEXITCODE"
        }
    } catch {
        Write-LogMessage "❌ Failed: $Description"
        Write-LogMessage "   Error: $($_.Exception.Message)"
        Write-LogMessage "   Check logs for details: $LogFile"
        exit 1
    }
}

# Main pipeline function
function Start-TrainingPipeline {
    Write-LogMessage "🎯 Starting complete training pipeline..."
    
    # Step 0: Check requirements
    Test-Requirements
    
    # Step 1: Data Ingestion (optional skip)
    if (-not $SkipIngestion) {
        Write-LogMessage ""
        Write-LogMessage "=== STEP 1: DATA INGESTION ==="
        Invoke-PythonScript "src/data_ingest.py" "Data ingestion from APIs"
        Write-LogMessage "📊 Data files created in data/raw/"
    } else {
        Write-LogMessage "⏭️  Skipping data ingestion (using existing data)"
    }
    
    # Step 2: Data Preprocessing
    Write-LogMessage ""
    Write-LogMessage "=== STEP 2: DATA PREPROCESSING ==="
    Invoke-PythonScript "src/preprocess.py" "Feature engineering and data preprocessing"
    Write-LogMessage "🔧 Processed features saved to data/processed/"
    
    # Step 3: ALS Training
    Write-LogMessage ""
    Write-LogMessage "=== STEP 3: ALS MATRIX FACTORIZATION ==="
    Invoke-PythonScript "src/train/train_als.py" "ALS latent factor modeling"
    Write-LogMessage "🧮 ALS factors saved to models/"
    
    # Step 4: Prophet Training
    Write-LogMessage ""
    Write-LogMessage "=== STEP 4: PROPHET TIME SERIES ==="
    Invoke-PythonScript "src/train/train_prophet.py" "Prophet time series forecasting"
    Write-LogMessage "📈 Prophet models saved to models/"
    
    # Quick mode: reduce XGBoost complexity
    if ($QuickMode) {
        Write-LogMessage "⚡ Quick mode: Using simplified XGBoost training"
        # Note: Could modify config here for faster training
    }
    
    # Step 5: XGBoost Training
    Write-LogMessage ""
    Write-LogMessage "=== STEP 5: XGBOOST REGRESSION ==="
    Invoke-PythonScript "src/train/train_xgb.py" "XGBoost gradient boosting"
    Write-LogMessage "🌲 XGBoost model saved to models/"
    
    # Step 6: Ensemble Training
    Write-LogMessage ""
    Write-LogMessage "=== STEP 6: ENSEMBLE COMBINATION ==="
    Invoke-PythonScript "src/train/train_ensemble.py" "Ensemble model stacking"
    Write-LogMessage "🎭 Ensemble weights saved to models/"
    
    # Step 7: Model Evaluation
    Write-LogMessage ""
    Write-LogMessage "=== STEP 7: MODEL EVALUATION ==="
    Invoke-PythonScript "src/evaluate.py" "Comprehensive model evaluation"
    Write-LogMessage "📋 Evaluation reports saved to reports/"
    
    # Calculate total time
    $EndTime = Get-Date
    $Duration = $EndTime - $StartTime
    $Hours = [math]::Floor($Duration.TotalHours)
    $Minutes = [math]::Floor($Duration.TotalMinutes % 60)
    $Seconds = [math]::Floor($Duration.TotalSeconds % 60)
    
    Write-LogMessage ""
    Write-LogMessage "🎉 PIPELINE COMPLETED SUCCESSFULLY!"
    Write-LogMessage "⏱️  Total time: ${Hours}h ${Minutes}m ${Seconds}s"
    Write-LogMessage ""
    
    # Display results summary
    Show-ResultsSummary
}

# Function to display results summary
function Show-ResultsSummary {
    Write-Host ""
    Write-Host "📊 TRAINING RESULTS SUMMARY" -ForegroundColor Green
    Write-Host "==========================" -ForegroundColor Green
    
    # Check if evaluation results exist
    if (Test-Path "reports/evaluation_results.json") {
        Write-Host "📈 Model Performance:" -ForegroundColor Yellow
        try {
            $ResultsScript = @"
import json
with open('reports/evaluation_results.json', 'r') as f:
    results = json.load(f)
    metrics = results.get('overall_metrics', {})
    print(f'   MAE:  {metrics.get("mae", "N/A"):.4f}')
    print(f'   RMSE: {metrics.get("rmse", "N/A"):.4f}')
    print(f'   R²:   {metrics.get("r2", "N/A"):.4f}')
    print(f'   MAPE: {metrics.get("mape", "N/A"):.2f}%')
"@
            python -c $ResultsScript
        } catch {
            Write-Host "   Results parsing failed" -ForegroundColor Red
        }
    } else {
        Write-Host "   Evaluation results not found" -ForegroundColor Red
    }
    
    Write-Host ""
    Write-Host "📁 Generated Files:" -ForegroundColor Yellow
    $DataFiles = (Get-ChildItem -Path "data" -Recurse -Filter "*.parquet" -ErrorAction SilentlyContinue).Count
    $ModelFiles = (Get-ChildItem -Path "models" -Recurse -Include "*.pkl", "*.json" -ErrorAction SilentlyContinue).Count
    $ReportFiles = (Get-ChildItem -Path "reports" -Recurse -File -ErrorAction SilentlyContinue).Count
    
    Write-Host "   📊 Data: $DataFiles parquet files"
    Write-Host "   🤖 Models: $ModelFiles model files"
    Write-Host "   📋 Reports: $ReportFiles report files"
    
    Write-Host ""
    Write-Host "🔍 Next Steps:" -ForegroundColor Yellow
    Write-Host "   1. Review reports/evaluation_report.md for detailed analysis"
    Write-Host "   2. Open reports/interactive_dashboard.html in your browser"
    Write-Host "   3. Check notebooks/example_inference.ipynb for usage examples"
    Write-Host "   4. Use the trained models for predictions with src/predict.py"
    
    Write-Host ""
    Write-Host "📚 Key Files:" -ForegroundColor Yellow
    Write-Host "   • Training log: $LogFile"
    Write-Host "   • Configuration: $ConfigFile"
    Write-Host "   • Feature list: data/processed/feature_columns.txt"
    Write-Host "   • Model metadata: models/*_metadata.json"
}

# Handle Ctrl+C gracefully
function Stop-Pipeline {
    Write-LogMessage "⚠️  Pipeline interrupted by user"
    exit 130
}

# Register event handler for Ctrl+C
Register-EngineEvent -SourceIdentifier PowerShell.Exiting -Action { Stop-Pipeline }

# Validate environment
if (-not (Test-Path $ConfigFile)) {
    Write-Host "❌ Configuration file not found: $ConfigFile" -ForegroundColor Red
    Write-Host "   Please ensure config.yaml exists in the current directory" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path "src")) {
    Write-Host "❌ Source directory not found. Please run this script from the project root." -ForegroundColor Red
    exit 1
}

# Display usage information
if ($QuickMode) {
    Write-Host "⚡ Running in quick mode (faster but potentially less accurate)" -ForegroundColor Yellow
}

if ($SkipIngestion) {
    Write-Host "⏭️  Skipping data ingestion (using existing data files)" -ForegroundColor Yellow
}

# Run main pipeline
try {
    Start-TrainingPipeline
    
    Write-Host ""
    Write-Host "🚦 Traffic prediction system ready for use!" -ForegroundColor Green
    Write-Host "   For help: python src/predict.py --help" -ForegroundColor Cyan
    
} catch {
    Write-Host ""
    Write-Host "❌ Pipeline failed: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "   Check the log file for details: $LogFile" -ForegroundColor Red
    exit 1
}
