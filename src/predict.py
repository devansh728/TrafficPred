"""
Inference Module for Urban Traffic Prediction System

This module provides functions for making traffic congestion predictions
using the trained ensemble model. It supports both single predictions
and batch predictions.

Usage:
    python predict.py --lat 40.7589 --lon -73.9851 --time "2025-08-09T15:30:00Z"
    python predict.py --batch input_file.csv --output predictions.csv
"""

import pandas as pd
import numpy as np
import yaml
import logging
import argparse
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Union
import warnings

# Import prediction functions
from train.train_ensemble import predict_with_ensemble
from utils import setup_logging

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


class TrafficPredictor:
    """Traffic congestion predictor using trained ensemble model"""
    
    def __init__(self, config_path: str = 'config.yaml', models_dir: str = 'models'):
        """
        Initialize predictor
        
        Args:
            config_path: Path to configuration file
            models_dir: Directory containing trained models
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.models_dir = Path(models_dir)
        
        # Setup logging
        setup_logging(
            self.config['logging']['file'],
            self.config['logging']['level']
        )
        
        logger.info("Initialized TrafficPredictor")
        
        # Verify models exist
        self._verify_models()
    
    def _verify_models(self) -> None:
        """Verify that required model files exist"""
        required_files = [
            'ensemble_weights.pkl',
            'xgboost_model.pkl',
            'prophet_model_registry.pkl'
        ]
        
        missing_files = []
        for file in required_files:
            if not (self.models_dir / file).exists():
                missing_files.append(file)
        
        if missing_files:
            logger.error(f"Missing model files: {missing_files}")
            logger.error("Please run the training pipeline first: bash run_training.sh")
            raise FileNotFoundError(f"Required model files not found: {missing_files}")
        
        logger.info("All required model files found")
    
    def predict_single(self, lat: float, lon: float, timestamp: Union[str, datetime],
                      segment_id: Optional[str] = None) -> Dict[str, float]:
        """
        Predict traffic congestion for a single location and time
        
        Args:
            lat: Latitude
            lon: Longitude  
            timestamp: Timestamp (ISO format string or datetime)
            segment_id: Optional segment ID (will be generated if not provided)
            
        Returns:
            Dictionary with prediction and metadata
        """
        logger.info(f"Predicting for lat={lat}, lon={lon}, time={timestamp}")
        
        # Convert timestamp to datetime if needed
        if isinstance(timestamp, str):
            timestamp = pd.to_datetime(timestamp)
        
        # Create input DataFrame
        input_data = pd.DataFrame({
            'segment_id': [segment_id or f'pred_{hash(f"{lat}_{lon}")%10000:04d}'],
            'lat': [lat],
            'lon': [lon],
            'timestamp': [timestamp],
            'time_bucket': [timestamp.floor('15min')]  # Round to 15-minute bucket
        })
        
        # Add required features (simplified version - in production you'd fetch real data)
        input_data = self._add_prediction_features(input_data)
        
        try:
            # Generate prediction
            prediction = predict_with_ensemble(input_data, str(self.models_dir))
            
            # Create response
            result = {
                'congestion_score': float(prediction[0]),
                'congestion_level': self._get_congestion_level(prediction[0]),
                'prediction_confidence': self._estimate_confidence(input_data),
                'timestamp': timestamp.isoformat(),
                'location': {'lat': lat, 'lon': lon}
            }
            
            logger.info(f"Prediction: {result['congestion_score']:.3f} ({result['congestion_level']})")
            return result
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise
    
    def predict_batch(self, input_df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict traffic congestion for batch of locations/times
        
        Args:
            input_df: DataFrame with columns: lat, lon, timestamp, [segment_id]
            
        Returns:
            DataFrame with predictions added
        """
        logger.info(f"Batch prediction for {len(input_df)} samples")
        
        # Validate input
        required_cols = ['lat', 'lon', 'timestamp']
        missing_cols = [col for col in required_cols if col not in input_df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Prepare data
        batch_data = input_df.copy()
        batch_data['timestamp'] = pd.to_datetime(batch_data['timestamp'])
        batch_data['time_bucket'] = batch_data['timestamp'].dt.floor('15min')
        
        # Generate segment IDs if not provided
        if 'segment_id' not in batch_data.columns:
            batch_data['segment_id'] = batch_data.apply(
                lambda row: f'pred_{hash(f"{row.lat}_{row.lon}")%10000:04d}', axis=1
            )
        
        # Add features
        batch_data = self._add_prediction_features(batch_data)
        
        try:
            # Generate predictions
            predictions = predict_with_ensemble(batch_data, str(self.models_dir))
            
            # Add predictions to results
            result_df = input_df.copy()
            result_df['congestion_score'] = predictions
            result_df['congestion_level'] = result_df['congestion_score'].apply(self._get_congestion_level)
            result_df['prediction_confidence'] = result_df.apply(
                lambda row: self._estimate_confidence(batch_data[batch_data.index == row.name]), axis=1
            )
            
            logger.info(f"Batch prediction completed: mean congestion = {predictions.mean():.3f}")
            return result_df
            
        except Exception as e:
            logger.error(f"Batch prediction failed: {e}")
            raise
    
    def _add_prediction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add required features for prediction
        
        Note: In production, this would fetch real-time data from APIs.
        For this demo, we use reasonable defaults and simple heuristics.
        """
        df = df.copy()
        
        # Temporal features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['month'] = df['timestamp'].dt.month
        df['is_weekend'] = df['day_of_week'].isin([5, 6])
        df['is_holiday'] = False  # Simplified
        df['is_rush_hour'] = df['hour'].between(7, 9) | df['hour'].between(17, 19)
        df['is_morning_rush'] = df['hour'].between(7, 9)
        df['is_evening_rush'] = df['hour'].between(17, 19)
        
        # Cyclical encoding
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # Time of day categories
        def categorize_time_of_day(hour):
            if 6 <= hour < 12:
                return 'morning'
            elif 12 <= hour < 18:
                return 'afternoon'
            elif 18 <= hour < 22:
                return 'evening'
            else:
                return 'night'
        
        df['time_of_day'] = df['hour'].apply(categorize_time_of_day)
        
        # Spatial features (simplified - use defaults)
        df['cluster_id'] = np.random.randint(0, 10, len(df))  # Simplified clustering
        df['road_capacity'] = 1200  # Default capacity
        df['num_lanes'] = 2  # Default lanes
        df['road_length_m'] = 500  # Default length
        df['road_bearing'] = 45  # Default bearing
        
        # Road type (one-hot encoded)
        df['road_type_arterial'] = 1
        df['road_type_highway'] = 0
        df['road_type_local'] = 0
        
        # Weather features (use current conditions or defaults)
        df['weather_temp'] = 20.0  # Default 20°C
        df['weather_precip'] = 0.0  # No precipitation
        df['weather_wind'] = 10.0  # Light wind
        df['weather_condition_code'] = 800  # Clear
        df['weather_visibility'] = 10.0  # Good visibility
        df['weather_humidity'] = 60.0  # Moderate humidity
        df['weather_is_rain'] = False
        df['weather_is_snow'] = False
        df['weather_is_clear'] = True
        
        # Event features (defaults to no events)
        df['event_count_1km'] = 0
        df['event_popularity_sum_1km'] = 0.0
        df['event_count_2km'] = 0
        df['event_popularity_sum_2km'] = 0.0
        df['dist_to_nearest_event_m'] = 5000.0  # 5km default
        df['major_event_nearby'] = False
        
        # Transit features (defaults)
        df['transit_delay_avg_s'] = 30.0  # 30 second average delay
        df['transit_delay_max_s'] = 60.0
        df['transit_stops_1km'] = 2  # 2 stops nearby
        df['transit_routes_1km'] = 1  # 1 route nearby
        
        # Demographic features (simplified)
        city_center_lat = 40.7589
        city_center_lon = -73.9851
        df['dist_from_center_km'] = np.sqrt(
            (df['lat'] - city_center_lat)**2 + (df['lon'] - city_center_lon)**2
        ) * 111  # Approximate km conversion
        
        df['population_density'] = np.maximum(100, 5000 - 200 * df['dist_from_center_km'])
        df['commercial_density'] = np.maximum(10, 500 - 50 * df['dist_from_center_km'])
        df['night_activity_index'] = 0.5  # Default moderate activity
        
        # Lag and rolling features (use defaults for prediction)
        # Note: In production, these would come from recent historical data
        for lag in [1, 2, 3]:
            df[f'speed_lag_{lag}'] = 30.0  # Default historical speed
            df[f'congestion_score_lag_{lag}'] = 0.4  # Default historical congestion
            df[f'volume_lag_{lag}'] = 100.0  # Default historical volume
        
        for window in [4, 8]:
            df[f'speed_rolling_mean_{window}'] = 30.0
            df[f'speed_rolling_std_{window}'] = 5.0
            df[f'volume_rolling_mean_{window}'] = 100.0
        
        # ALS factors (would be generated from current features in production)
        for i in range(50):  # Assuming 50 ALS factors
            df[f'als_factor_{i}'] = np.random.normal(0, 0.1, len(df))
        
        return df
    
    def _get_congestion_level(self, score: float) -> str:
        """Convert congestion score to human-readable level"""
        if score < 0.3:
            return "Free Flow"
        elif score < 0.5:
            return "Light Traffic"
        elif score < 0.7:
            return "Moderate Traffic"
        elif score < 0.9:
            return "Heavy Traffic"
        else:
            return "Severe Congestion"
    
    def _estimate_confidence(self, df: pd.DataFrame) -> float:
        """
        Estimate prediction confidence based on data quality
        
        This is a simplified confidence estimator. In production,
        you might use model uncertainty estimates or historical accuracy.
        """
        # Base confidence
        confidence = 0.8
        
        # Reduce confidence for edge cases
        for _, row in df.iterrows():
            # Time of day (less confident at night/early morning)
            if row['hour'] < 6 or row['hour'] > 22:
                confidence *= 0.9
            
            # Weekend (different patterns)
            if row['is_weekend']:
                confidence *= 0.95
            
            # Distance from city center (less data availability)
            if row.get('dist_from_center_km', 0) > 20:
                confidence *= 0.9
        
        return round(confidence, 3)


def main():
    """Command-line interface for traffic prediction"""
    parser = argparse.ArgumentParser(description='Urban Traffic Congestion Prediction')
    
    # Single prediction
    parser.add_argument('--lat', type=float, help='Latitude for prediction')
    parser.add_argument('--lon', type=float, help='Longitude for prediction') 
    parser.add_argument('--time', type=str, help='Timestamp (ISO format)')
    parser.add_argument('--segment-id', type=str, help='Optional segment ID')
    
    # Batch prediction
    parser.add_argument('--batch', type=str, help='Input CSV file for batch prediction')
    parser.add_argument('--output', type=str, help='Output CSV file for batch predictions')
    
    # Configuration
    parser.add_argument('--config', type=str, default='config.yaml', help='Configuration file')
    parser.add_argument('--models-dir', type=str, default='models', help='Models directory')
    
    # Examples
    parser.add_argument('--example', action='store_true', help='Show usage examples')
    
    args = parser.parse_args()
    
    if args.example:
        print_examples()
        return
    
    # Initialize predictor
    try:
        predictor = TrafficPredictor(args.config, args.models_dir)
    except Exception as e:
        print(f"❌ Failed to initialize predictor: {e}")
        return
    
    # Single prediction
    if args.lat is not None and args.lon is not None:
        if args.time is None:
            # Use current time if not specified
            timestamp = datetime.now().isoformat()
            print(f"⏰ Using current time: {timestamp}")
        else:
            timestamp = args.time
        
        try:
            result = predictor.predict_single(args.lat, args.lon, timestamp, args.segment_id)
            
            print("\n🚦 Traffic Prediction Result:")
            print(f"   Location: {result['location']['lat']:.4f}, {result['location']['lon']:.4f}")
            print(f"   Time: {result['timestamp']}")
            print(f"   Congestion Score: {result['congestion_score']:.3f}")
            print(f"   Congestion Level: {result['congestion_level']}")
            print(f"   Confidence: {result['prediction_confidence']:.3f}")
            
        except Exception as e:
            print(f"❌ Prediction failed: {e}")
    
    # Batch prediction
    elif args.batch:
        if not Path(args.batch).exists():
            print(f"❌ Input file not found: {args.batch}")
            return
        
        try:
            input_df = pd.read_csv(args.batch)
            result_df = predictor.predict_batch(input_df)
            
            output_file = args.output or args.batch.replace('.csv', '_predictions.csv')
            result_df.to_csv(output_file, index=False)
            
            print(f"✅ Batch prediction completed: {len(result_df)} predictions")
            print(f"   Results saved to: {output_file}")
            print(f"   Average congestion: {result_df['congestion_score'].mean():.3f}")
            
        except Exception as e:
            print(f"❌ Batch prediction failed: {e}")
    
    else:
        print("❌ Please provide either single prediction coordinates (--lat, --lon) or batch file (--batch)")
        print("   Use --example to see usage examples")


def print_examples():
    """Print usage examples"""
    print("""
🚦 Urban Traffic Prediction - Usage Examples

1. Single Location Prediction:
   python src/predict.py --lat 40.7589 --lon -73.9851 --time "2025-08-09T15:30:00Z"

2. Current Time Prediction:
   python src/predict.py --lat 40.7589 --lon -73.9851

3. Batch Prediction:
   python src/predict.py --batch input_locations.csv --output predictions.csv

4. Custom Configuration:
   python src/predict.py --lat 40.7589 --lon -73.9851 --config custom_config.yaml

Input CSV Format for Batch Prediction:
   lat,lon,timestamp
   40.7589,-73.9851,2025-08-09T08:00:00Z
   40.7614,-73.9776,2025-08-09T08:15:00Z
   40.7505,-73.9934,2025-08-09T08:30:00Z

Output includes:
   - congestion_score: 0-1 scale (0=free flow, 1=gridlock)
   - congestion_level: Human-readable description
   - prediction_confidence: Confidence estimate (0-1)
""")


if __name__ == "__main__":
    main()
