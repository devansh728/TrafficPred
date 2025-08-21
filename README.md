# Urban Traffic Prediction System

A complete machine learning system for predicting urban traffic congestion using time series forecasting, gradient boosting, and matrix factorization techniques.

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- Conda (recommended) or pip
- API keys for data sources (optional for testing)

### Installation

1. **Clone and setup environment:**
```bash
# Using conda (recommended)
conda env create -f environment.yml
conda activate traffic-ml

# Or using pip
pip install -r requirements.txt
```

2. **Set up API keys (optional for synthetic data):**
```bash
export TOMTOM_API_KEY="your_tomtom_key"
export OPENWEATHER_API_KEY="your_openweather_key"
export EVENTBRITE_API_KEY="your_eventbrite_key"
```

3. **Run the complete pipeline:**
```bash
# On Unix/Linux/Mac
bash run_training.sh

# On Windows
powershell -ExecutionPolicy Bypass -File run_training.ps1
```

## 📋 Project Overview

This system predicts traffic congestion levels (0-1 scale) for road segments using an ensemble of:

- **Prophet**: Time series forecasting for temporal patterns
- **XGBoost**: Gradient boosting for complex feature interactions  
- **ALS Matrix Factorization**: Latent factor modeling for segment-time relationships

### Key Features

- ✅ **Real-time data ingestion** from traffic, weather, events, and transit APIs
- ✅ **Comprehensive feature engineering** with temporal, spatial, and external factors
- ✅ **Advanced ensemble modeling** combining time series and machine learning
- ✅ **Rigorous evaluation** with temporal cross-validation
- ✅ **Production-ready code** with logging, testing, and monitoring
- ✅ **Interactive dashboards** and detailed reporting

## 🏗️ Architecture

```
Data Sources → Preprocessing → Model Training → Ensemble → Evaluation
     ↓              ↓              ↓           ↓         ↓
  Raw APIs     Feature Eng.    ALS/Prophet/  Stacking  Metrics &
  (Traffic,    Time buckets    XGBoost      Calibration Reports
   Weather,    Lag features    Individual    Final      
   Events,     Rolling stats   Models       Predictions
   Transit)    Spatial data                              
```

### Model Architecture Details

1. **ALS (Alternating Least Squares)**: Creates latent factors from segment-time-feature interactions
2. **Prophet**: Captures seasonality, holidays, and trend patterns per road segment
3. **XGBoost**: Learns complex patterns from tabular features + ALS factors
4. **Ensemble**: Weighted combination with isotonic calibration

## 📁 Project Structure

```
traffic-ml/
├── README.md                   # This file
├── requirements.txt           # Python dependencies
├── environment.yml           # Conda environment
├── config.yaml              # Configuration file
├── run_training.sh          # Main training script
├── schema.md               # Data schema documentation
├── architecture.md        # Detailed architecture guide
│
├── data/                  # Data storage
│   ├── raw/              # Raw API data (Parquet)
│   └── processed/        # Processed features (Parquet)
│
├── src/                  # Source code
│   ├── data_ingest.py   # API data collection
│   ├── preprocess.py    # Feature engineering pipeline
│   ├── utils.py         # Utility functions
│   ├── evaluate.py      # Model evaluation
│   ├── predict.py       # Inference pipeline
│   └── train/           # Training modules
│       ├── train_als.py     # ALS matrix factorization
│       ├── train_prophet.py # Prophet time series
│       ├── train_xgb.py     # XGBoost regression
│       └── train_ensemble.py # Ensemble combination
│
├── models/               # Saved model artifacts
├── reports/             # Evaluation reports and plots
├── notebooks/           # Jupyter notebooks for analysis
├── tests/               # Unit tests
└── logs/               # Training and application logs
```

## 🔧 Configuration

Edit `config.yaml` to customize the system:

```yaml
# Data sources
data_sources:
  traffic_api:
    provider: "tomtom"  # tomtom, here, or custom
    api_key: "${TOMTOM_API_KEY}"
  weather_api:
    provider: "openweathermap"
    api_key: "${OPENWEATHER_API_KEY}"

# Model parameters
models:
  als:
    factors: 50
    regularization: 0.01
  prophet:
    seasonality_mode: "multiplicative"
  xgboost:
    n_estimators: 500
    max_depth: 6
  ensemble:
    prophet_weight: 0.3
    xgb_weight: 0.7

# Geographic boundaries (example: NYC)
geography:
  city_bounds:
    north: 40.8176
    south: 40.6892
    east: -73.9442
    west: -74.0431
```

## 🚦 Usage Examples

### 1. Data Ingestion Only
```bash
python src/data_ingest.py
```
Collects data from APIs and saves to `data/raw/`

### 2. Preprocessing Only
```bash
python src/preprocess.py
```
Processes raw data and saves features to `data/processed/`

### 3. Train Individual Models
```bash
# Train ALS matrix factorization
python src/train/train_als.py

# Train Prophet time series models
python src/train/train_prophet.py

# Train XGBoost regressor
python src/train/train_xgb.py

# Train final ensemble
python src/train/train_ensemble.py
```

### 4. Evaluate Models
```bash
python src/evaluate.py
```
Generates comprehensive evaluation reports in `reports/`

### 5. Make Predictions
```python
from src.predict import predict_traffic_congestion

# Predict for specific location and time
prediction = predict_traffic_congestion(
    lat=40.7589, 
    lon=-73.9851, 
    timestamp="2025-08-09T15:30:00Z"
)
print(f"Predicted congestion: {prediction:.3f}")
```

## 📊 Understanding the Output

### Model Performance Metrics

The system reports several key metrics:

- **MAE (Mean Absolute Error)**: Average prediction error (lower is better)
- **RMSE (Root Mean Square Error)**: Penalizes large errors (lower is better)  
- **R² Score**: Proportion of variance explained (higher is better, max 1.0)
- **MAPE (Mean Absolute Percentage Error)**: Percentage error (lower is better)

### Congestion Score Interpretation

- **0.0 - 0.3**: Free flow traffic
- **0.3 - 0.5**: Light congestion
- **0.5 - 0.7**: Moderate congestion  
- **0.7 - 0.9**: Heavy congestion
- **0.9 - 1.0**: Severe congestion/gridlock

### Generated Reports

After training, check `reports/` for:

- `evaluation_report.md`: Comprehensive performance analysis
- `interactive_dashboard.html`: Interactive visualizations
- `prediction_analysis.png`: Prediction vs actual plots
- `temporal_analysis.png`: Performance by time patterns
- `segment_analysis.csv`: Per-segment performance details

## 🧪 Testing

Run the test suite to ensure everything works:

```bash
# Run all tests
pytest tests/

# Run specific test files
pytest tests/test_preprocess.py
pytest tests/test_model_train.py

# Generate test coverage report
pytest --cov=src tests/
```

### Synthetic Data for Testing

The system includes a synthetic data generator for testing without API access:

```python
from tests.synthetic_data import SyntheticTrafficDataGenerator

generator = SyntheticTrafficDataGenerator()
generator.save_synthetic_data(
    output_dir='data/synthetic',
    n_segments=50,
    start_date='2024-01-01',
    end_date='2024-01-08'
)
```

## 🔍 Troubleshooting

### Common Issues

1. **"No API key found" warnings**
   - Set environment variables for API keys, or use synthetic data for testing
   - The system will automatically generate synthetic data if API keys are missing

2. **Memory errors during training**
   - Reduce the number of segments in `config.yaml`
   - Adjust `memory_limit_gb` in configuration
   - Use smaller time windows for initial testing

3. **Prophet training fails**
   - Ensure sufficient data points (>10 per segment)
   - Check for missing timestamps or irregular intervals
   - Reduce `parallel_segments` to 1 for debugging

4. **XGBoost training slow**
   - Enable hyperparameter tuning: set `tuning.enabled: false` for faster training
   - Reduce `n_trials` in tuning configuration
   - Use smaller datasets for initial testing

5. **Evaluation plots not generating**
   - Install matplotlib with: `pip install matplotlib seaborn`
   - Check that `reports/` directory has write permissions

### Debug Mode

Enable verbose logging for debugging:

```yaml
# In config.yaml
logging:
  level: "DEBUG"
  file: "logs/debug.log"
```

## 📈 Performance Optimization

### For Large Datasets

1. **Enable parallel processing:**
```yaml
models:
  prophet:
    parallel_segments: 4  # Use multiple cores
n_jobs: -1  # Use all available cores
```

2. **Optimize data loading:**
```python
# Use parquet partitioning for large datasets
df.to_parquet('data/processed/', partition_cols=['date'], engine='pyarrow')
```

3. **Memory optimization:**
```yaml
preprocessing:
  feature_engineering:
    lag_periods: [1, 2, 3]  # Reduce lag features
    rolling_windows: [4, 8]  # Reduce rolling windows
```

### For Production Deployment

1. **Model serving:**
   - Use the saved model artifacts in `models/`
   - Load models once and cache in memory
   - Implement batch prediction for efficiency

2. **Data pipeline:**
   - Set up scheduled data ingestion
   - Implement incremental model updates
   - Monitor data quality and model drift

3. **Monitoring:**
   - Track prediction accuracy over time
   - Monitor API response times and rates
   - Set up alerts for model performance degradation

## 🤝 Contributing

### Development Setup

1. **Install development dependencies:**
```bash
pip install -r requirements.txt
pip install pytest pytest-cov black flake8
```

2. **Run code formatting:**
```bash
black src/ tests/
flake8 src/ tests/
```

3. **Add new features:**
   - Write tests first (TDD approach)
   - Update documentation
   - Ensure all tests pass

### Adding New Data Sources

1. Create a new ingester class in `src/data_ingest.py`
2. Add configuration in `config.yaml`
3. Update the schema in `schema.md`
4. Add corresponding tests

### Adding New Models

1. Create training module in `src/train/`
2. Follow the existing pattern (train_and_save method)
3. Update ensemble module to include new model
4. Add evaluation metrics

## 📚 Additional Resources

- **Schema Documentation**: See `schema.md` for detailed data formats
- **Architecture Guide**: See `architecture.md` for technical details
- **Example Notebook**: Check `notebooks/example_inference.ipynb`
- **API Documentation**: Generated from docstrings in source code

## 📝 License

This project is provided as an educational example. In production, ensure compliance with API terms of service and local data privacy regulations.

## 🙋‍♂️ Support

For questions or issues:

1. Check the troubleshooting section above
2. Review the generated logs in `logs/`
3. Run tests to identify specific issues
4. Check the evaluation reports for model performance insights

**Expected Performance**: On synthetic data, expect MAE < 0.1 and R² > 0.75. Real-world performance depends on data quality and geographic complexity.
