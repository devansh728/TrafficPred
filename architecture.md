# Architecture Overview

## System Architecture

The Urban Traffic Prediction System combines three complementary machine learning approaches in an ensemble framework to predict traffic congestion levels with high accuracy and robustness.

### Core Philosophy

**Time Series + Tabular Learning + Latent Factors = Superior Predictions**

The system recognizes that traffic prediction requires capturing multiple types of patterns:
- **Temporal patterns**: Rush hours, weekends, seasonal effects (Prophet)
- **Complex feature interactions**: Weather impacts, event effects, road characteristics (XGBoost)  
- **Hidden relationships**: Latent factors between locations, times, and conditions (ALS)

## Model Interaction Flow

```
Raw Data → Feature Engineering → Individual Models → Ensemble → Final Predictions
    ↓             ↓                    ↓              ↓           ↓
Traffic API   Time Buckets         Prophet         Stacking    Calibrated
Weather API   Lag Features         (Baseline)      Ensemble    Predictions  
Events API    Rolling Stats        XGBoost         Weights     (0-1 score)
Transit API   Spatial Features     (Residuals)     Learning    
              ALS Factors          ALS Factors     
```

## Individual Model Roles

### 1. Prophet (Time Series Baseline)

**Purpose**: Captures temporal patterns and provides robust baseline predictions

**Architecture**:
- Separate Prophet model trained per road segment (or cluster)
- Additive/multiplicative seasonality modeling
- Holiday effects and trend detection
- External regressors: weather, events, rush hour indicators

**Why Prophet**:
- Handles missing data and irregular time series gracefully
- Automatic seasonality detection (daily, weekly, yearly)
- Interpretable trend and seasonal components
- Robust to outliers and structural breaks

**Output**: Time series forecasts per segment with uncertainty intervals

### 2. XGBoost (Residual Learner) 

**Purpose**: Captures complex feature interactions that Prophet misses

**Architecture**:
- Gradient boosting regression on tabular features
- Uses Prophet predictions as input features (or trains on residuals)
- Input features: temporal, spatial, weather, events, transit, ALS factors
- Hyperparameter tuning with Optuna

**Why XGBoost**:
- Excellent performance on tabular data
- Handles mixed data types and missing values
- Feature importance and SHAP explainability
- Robust to overfitting with proper regularization

**Training Strategy**:
```python
# Option 1: Direct training
y_target = actual_congestion
X_features = [temporal, spatial, weather, events, transit, als_factors]

# Option 2: Residual training (ensemble approach)  
y_residual = actual_congestion - prophet_prediction
X_features = [temporal, spatial, weather, events, transit, als_factors]
```

**Output**: Non-linear predictions capturing complex patterns

### 3. ALS Matrix Factorization (Latent Factor Model)

**Purpose**: Discovers hidden relationships between segments, times, and external conditions

**Architecture**:
- Matrix: rows = (segment_id, time_bucket), columns = feature vectors
- Features: weather, events, transit, historical patterns
- Factorization: learns K latent factors per segment-time pair
- Uses implicit library for efficient sparse matrix factorization

**Why ALS**:
- Captures collaborative filtering effects (similar segments behave similarly)
- Handles cold start problem for new segments
- Reduces dimensionality while preserving information
- Provides regularized latent representations

**Matrix Construction**:
```python
# Create interaction matrix
interactions[segment_time_i, feature_j] = feature_value
# Apply sigmoid transformation for interaction strength
interaction_strength = 1 / (1 + exp(-feature_value))
# Convert to confidence-weighted sparse matrix
```

**Output**: Latent factor vectors used as features for XGBoost

## Ensemble Strategy

### Stacking Approach

**Level 1 (Base Models)**:
- Prophet: produces time series baseline
- XGBoost: learns from all features including Prophet predictions
- ALS: provides latent factors as XGBoost features

**Level 2 (Meta-learner)**:
- Ridge regression learns optimal weights
- Input: [prophet_pred, xgb_pred, als_influence_score]
- Automatic weight learning from validation data

**Mathematical Formulation**:
```
final_prediction = w1 * prophet_pred + w2 * xgb_pred + bias
                   + als_modulation * (prophet_pred + xgb_pred)

where:
- w1, w2, bias learned by Ridge regression
- als_modulation = f(als_factor_magnitudes)
```

### Alternative Strategies Implemented

1. **Prophet + XGBoost Residuals**:
```python
prophet_baseline = prophet_model.predict(X)
xgb_residual = xgb_model.predict(X)  # trained on (actual - prophet)
final_pred = prophet_baseline + xgb_residual
```

2. **Weighted Average with ALS Modulation**:
```python
base_pred = α * prophet_pred + (1-α) * xgb_pred
als_weight = sigmoid(sum(abs(als_factors)))
final_pred = base_pred * (1 + β * (als_weight - 0.5))
```

## Feature Engineering Pipeline

### Temporal Features
- **Raw**: hour, day_of_week, month, year
- **Cyclical**: sin/cos encoding for periodicity
- **Derived**: is_weekend, is_holiday, is_rush_hour, time_of_day
- **Lag**: traffic_lag_1, traffic_lag_2, traffic_lag_3, etc.
- **Rolling**: speed_rolling_mean_4, congestion_rolling_std_8

### Spatial Features  
- **Geographic**: lat, lon, cluster_id (k-means)
- **Road**: capacity, num_lanes, road_type, length, bearing
- **Neighborhood**: population_density, commercial_density

### External Features
- **Weather**: temperature, precipitation, wind, visibility, condition_codes
- **Events**: count_nearby, popularity_sum, distance_to_nearest, major_event_flag  
- **Transit**: avg_delay, max_delay, stops_nearby, routes_nearby

### ALS Factor Features
- **Latent**: als_factor_0, als_factor_1, ..., als_factor_49
- **Derived**: als_influence_score = sum(abs(all_factors))

## Cross-Validation Strategy

### Temporal Cross-Validation

**Problem**: Standard k-fold CV violates temporal ordering and creates data leakage

**Solution**: Time series specific validation
```python
# Expanding window approach
for i in range(n_splits):
    train_end = start_date + i * step_size
    test_start = train_end
    test_end = test_start + forecast_horizon
    
    train_data = data[start_date:train_end]
    test_data = data[test_start:test_end]
```

**Configuration**:
- Initial training window: 30 days
- Forecast horizon: 7 days  
- Step size: 1 day (rolling validation)
- Ensures no future information leakage

### Spatial Cross-Validation (Optional)

**Purpose**: Test generalization to unseen geographic areas

**Implementation**:
- Cluster road segments by geographic proximity
- Hold out entire clusters for testing
- Useful for expansion to new city areas

## Model Training Pipeline

### Stage 1: Data Preparation
1. **Ingestion**: Collect data from APIs (parallel processing)
2. **Cleaning**: Handle missing values, outliers, timestamp standardization
3. **Aggregation**: Create 15-minute time buckets per segment
4. **Feature Engineering**: Generate all temporal, spatial, external features

### Stage 2: Individual Model Training
1. **ALS Training**: 
   - Create feature matrix and interaction matrix
   - Train ALS factorization (typically 50 factors)
   - Extract latent factors for each segment-time pair

2. **Prophet Training**:
   - Train separate models per segment (parallel processing)
   - Include external regressors (weather, events)
   - Generate baseline predictions and seasonality components

3. **XGBoost Training**:
   - Prepare tabular features including ALS factors
   - Hyperparameter tuning with time series CV
   - Feature importance analysis and SHAP values

### Stage 3: Ensemble Training
1. **Weight Learning**: Use Ridge regression on validation set
2. **Calibration**: Isotonic regression for probability calibration
3. **Validation**: Final performance assessment on held-out test set

## Prediction Pipeline

### Online Inference
```python
def predict_traffic_congestion(lat, lon, timestamp):
    # 1. Feature extraction
    features = extract_features(lat, lon, timestamp)
    
    # 2. Prophet prediction  
    prophet_pred = prophet_model.predict(features)
    
    # 3. ALS factors (from nearest trained segment or approximate)
    als_factors = get_als_factors(lat, lon, timestamp)
    
    # 4. XGBoost prediction
    xgb_features = combine_features(features, prophet_pred, als_factors)
    xgb_pred = xgb_model.predict(xgb_features)
    
    # 5. Ensemble combination
    ensemble_pred = ensemble_weights * [prophet_pred, xgb_pred]
    
    # 6. Calibration
    final_pred = calibrator.predict(ensemble_pred)
    
    return final_pred
```

### Batch Processing
- Process multiple segments/times simultaneously
- Leverage vectorized operations
- Cache intermediate results (ALS factors, weather data)

## Scalability Considerations

### Computational Complexity
- **Prophet**: O(n_segments * n_timepoints) - embarrassingly parallel
- **XGBoost**: O(n_samples * n_features * n_trees) - single model
- **ALS**: O(n_iterations * n_factors * n_interactions) - sparse matrix operations

### Memory Optimization
- Use sparse matrices for ALS (scipy.sparse)
- Parquet files with compression for data storage
- Incremental learning for XGBoost (if needed)
- Prophet model caching and lazy loading

### Distributed Training
```python
# Prophet: parallel across segments
with ProcessPoolExecutor(max_workers=n_cores) as executor:
    segment_models = executor.map(train_prophet_segment, segments)

# XGBoost: single model but can use distributed training
xgb_model = xgb.dask.DaskXGBRegressor(...)

# ALS: implicit library supports threading
model = implicit.als.AlternatingLeastSquares(use_native=True)
```

## Error Handling and Robustness

### Data Quality Issues
- **Missing segments**: Use spatial interpolation or clustering
- **Irregular timestamps**: Forward-fill with time limits
- **API failures**: Graceful degradation to synthetic/historical data
- **Outlier detection**: Winsorization and range clipping

### Model Failures
- **Prophet convergence**: Fallback to simpler seasonality
- **XGBoost overfitting**: Early stopping and regularization
- **ALS factors**: Handle cold start with content-based features

### Production Monitoring
- **Data drift**: Monitor feature distributions over time
- **Model drift**: Track prediction accuracy on recent data
- **API health**: Monitor response times and error rates
- **Performance alerts**: MAE degradation beyond thresholds

## Model Interpretability

### Feature Importance
1. **XGBoost**: Built-in feature importance and SHAP values
2. **Prophet**: Decompose into trend, seasonal, holiday components
3. **ALS**: Factor analysis and segment similarity matrices

### Explainable Predictions
```python
# SHAP values for individual predictions
shap_values = shap_explainer.shap_values(features)

# Prophet decomposition
forecast = prophet_model.predict(future)
trend = forecast['trend']
seasonal = forecast['weekly'] + forecast['daily']

# Ensemble contribution
prophet_contrib = ensemble_weights[0] * prophet_pred
xgb_contrib = ensemble_weights[1] * xgb_pred
```

## Why This Architecture Works

### 1. Complementary Strengths
- **Prophet**: Excellent at trend and seasonality, handles missing data
- **XGBoost**: Captures non-linear interactions, robust to noise
- **ALS**: Discovers hidden patterns, handles sparsity

### 2. Robust Ensemble
- **Diversity**: Different model types reduce correlated errors
- **Adaptive weights**: Learn optimal combination from data
- **Calibration**: Ensures well-calibrated probability outputs

### 3. Feature Synergy
- **ALS factors enhance XGBoost**: Provide compact latent representations
- **Prophet guides XGBoost**: Baseline reduces residual complexity
- **External data**: Weather/events inform all models consistently

### 4. Validation Rigor
- **Time series CV**: Prevents data leakage and overoptimistic results
- **Multiple metrics**: MAE, RMSE, R², MAPE for comprehensive evaluation
- **Threshold analysis**: Performance at different congestion levels

This architecture balances prediction accuracy, interpretability, and robustness while remaining computationally feasible for real-time urban traffic prediction.
