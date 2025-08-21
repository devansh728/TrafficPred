"""
Unit tests for preprocessing module
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import yaml
from datetime import datetime, timedelta

import sys
sys.path.append('src')

from preprocess import TrafficDataPreprocessor
from synthetic_data import create_minimal_test_data


class TestTrafficDataPreprocessor:
    """Test cases for TrafficDataPreprocessor"""
    
    @pytest.fixture
    def sample_config(self):
        """Create sample configuration for testing"""
        return {
            'preprocessing': {
                'time_bucket_minutes': 15,
                'missing_data': {
                    'forward_fill_limit_minutes': 30,
                    'use_segment_median': True
                },
                'outlier_handling': {
                    'winsorize_percentiles': [1, 99],
                    'speed_range': [0, 120]
                },
                'feature_engineering': {
                    'lag_periods': [1, 2],
                    'rolling_windows': [4, 8]
                }
            },
            'paths': {
                'raw_data': 'data/test_raw',
                'processed_data': 'data/test_processed',
                'reports': 'reports/test'
            },
            'logging': {
                'level': 'INFO',
                'file': 'logs/test.log'
            }
        }
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing"""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing"""
        return create_minimal_test_data()
    
    def test_init(self, sample_config, temp_dir):
        """Test initialization of preprocessor"""
        # Save config to temp file
        config_path = Path(temp_dir) / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(sample_config, f)
        
        preprocessor = TrafficDataPreprocessor(str(config_path))
        
        assert preprocessor.time_bucket_minutes == 15
        assert preprocessor.missing_data_config['use_segment_median'] == True
    
    def test_clean_timestamps(self, sample_config, temp_dir, sample_data):
        """Test timestamp cleaning"""
        config_path = Path(temp_dir) / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(sample_config, f)
        
        preprocessor = TrafficDataPreprocessor(str(config_path))
        
        # Test with valid data
        traffic_df = sample_data['traffic'].copy()
        cleaned_df = preprocessor.clean_timestamps(traffic_df)
        
        assert len(cleaned_df) > 0
        assert cleaned_df['timestamp'].dtype == 'datetime64[ns, UTC]'
        assert cleaned_df['timestamp'].isnull().sum() == 0
    
    def test_create_time_buckets(self, sample_config, temp_dir, sample_data):
        """Test time bucket creation"""
        config_path = Path(temp_dir) / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(sample_config, f)
        
        preprocessor = TrafficDataPreprocessor(str(config_path))
        
        traffic_df = sample_data['traffic'].copy()
        bucketed_df = preprocessor.create_time_buckets(traffic_df)
        
        assert 'time_bucket' in bucketed_df.columns
        assert bucketed_df['time_bucket'].dtype == 'datetime64[ns, UTC]'
        
        # Check that time buckets are aligned to 15-minute intervals
        minutes = bucketed_df['time_bucket'].dt.minute
        assert all(minute % 15 == 0 for minute in minutes)
    
    def test_aggregate_traffic_data(self, sample_config, temp_dir, sample_data):
        """Test traffic data aggregation"""
        config_path = Path(temp_dir) / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(sample_config, f)
        
        preprocessor = TrafficDataPreprocessor(str(config_path))
        
        traffic_df = sample_data['traffic'].copy()
        aggregated_df = preprocessor.aggregate_traffic_data(traffic_df)
        
        # Check required columns exist
        required_cols = ['segment_id', 'time_bucket', 'congestion_score', 'speed']
        assert all(col in aggregated_df.columns for col in required_cols)
        
        # Check congestion score is in valid range
        assert aggregated_df['congestion_score'].min() >= 0
        assert aggregated_df['congestion_score'].max() <= 1
        
        # Check no duplicate segment-time combinations
        duplicates = aggregated_df.duplicated(subset=['segment_id', 'time_bucket']).sum()
        assert duplicates == 0
    
    def test_handle_missing_data(self, sample_config, temp_dir, sample_data):
        """Test missing data handling"""
        config_path = Path(temp_dir) / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(sample_config, f)
        
        preprocessor = TrafficDataPreprocessor(str(config_path))
        
        # Create data with missing values
        traffic_df = sample_data['traffic'].copy()
        traffic_df.loc[0:2, 'speed'] = np.nan
        traffic_df.loc[5:7, 'volume'] = np.nan
        
        # Add time buckets first
        traffic_df = preprocessor.create_time_buckets(traffic_df)
        
        cleaned_df = preprocessor.handle_missing_data(traffic_df)
        
        # Check that missing values are handled
        assert cleaned_df['speed'].isnull().sum() <= traffic_df['speed'].isnull().sum()
        assert cleaned_df['volume'].isnull().sum() <= traffic_df['volume'].isnull().sum()
    
    def test_handle_outliers(self, sample_config, temp_dir, sample_data):
        """Test outlier handling"""
        config_path = Path(temp_dir) / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(sample_config, f)
        
        preprocessor = TrafficDataPreprocessor(str(config_path))
        
        # Create data with outliers
        traffic_df = sample_data['traffic'].copy()
        traffic_df.loc[0, 'speed'] = 200  # Outlier speed
        traffic_df.loc[1, 'speed'] = -10  # Invalid speed
        
        cleaned_df = preprocessor.handle_outliers(traffic_df)
        
        # Check speed is within valid range
        assert cleaned_df['speed'].min() >= 0
        assert cleaned_df['speed'].max() <= 120
        
        # Check speed doesn't exceed free flow speed
        assert all(cleaned_df['speed'] <= cleaned_df['free_flow_speed'])
    
    def test_add_temporal_features(self, sample_config, temp_dir, sample_data):
        """Test temporal feature creation"""
        config_path = Path(temp_dir) / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(sample_config, f)
        
        preprocessor = TrafficDataPreprocessor(str(config_path))
        
        traffic_df = sample_data['traffic'].copy()
        traffic_df = preprocessor.create_time_buckets(traffic_df)
        
        featured_df = preprocessor.add_temporal_features(traffic_df)
        
        # Check temporal features exist
        temporal_cols = ['hour', 'day_of_week', 'month', 'is_weekend', 'is_rush_hour']
        assert all(col in featured_df.columns for col in temporal_cols)
        
        # Check value ranges
        assert featured_df['hour'].min() >= 0
        assert featured_df['hour'].max() <= 23
        assert featured_df['day_of_week'].min() >= 0
        assert featured_df['day_of_week'].max() <= 6
        
        # Check cyclical features exist
        cyclical_cols = ['hour_sin', 'hour_cos', 'day_sin', 'day_cos']
        assert all(col in featured_df.columns for col in cyclical_cols)
    
    def test_add_spatial_features(self, sample_config, temp_dir, sample_data):
        """Test spatial feature creation"""
        config_path = Path(temp_dir) / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(sample_config, f)
        
        preprocessor = TrafficDataPreprocessor(str(config_path))
        
        traffic_df = sample_data['traffic'].copy()
        featured_df = preprocessor.add_spatial_features(traffic_df)
        
        # Check spatial features exist
        spatial_cols = ['cluster_id', 'road_capacity', 'num_lanes', 'road_length_m']
        assert all(col in featured_df.columns for col in spatial_cols)
        
        # Check road type encoding
        road_type_cols = [col for col in featured_df.columns if col.startswith('road_type_')]
        assert len(road_type_cols) > 0
    
    def test_merge_weather_data(self, sample_config, temp_dir, sample_data):
        """Test weather data merging"""
        config_path = Path(temp_dir) / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(sample_config, f)
        
        preprocessor = TrafficDataPreprocessor(str(config_path))
        
        traffic_df = sample_data['traffic'].copy()
        weather_df = sample_data['weather'].copy()
        
        traffic_df = preprocessor.create_time_buckets(traffic_df)
        
        merged_df = preprocessor.merge_weather_data(traffic_df, weather_df)
        
        # Check weather columns exist
        weather_cols = ['weather_temp', 'weather_precip', 'weather_wind']
        assert all(col in merged_df.columns for col in weather_cols)
        
        # Check weather flags exist
        flag_cols = ['weather_is_rain', 'weather_is_snow', 'weather_is_clear']
        assert all(col in merged_df.columns for col in flag_cols)
        
        # Check no missing weather data (should be forward/backward filled)
        for col in weather_cols:
            assert merged_df[col].isnull().sum() == 0
    
    def test_merge_events_data(self, sample_config, temp_dir, sample_data):
        """Test events data merging"""
        config_path = Path(temp_dir) / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(sample_config, f)
        
        preprocessor = TrafficDataPreprocessor(str(config_path))
        
        traffic_df = sample_data['traffic'].copy()
        events_df = sample_data['events'].copy()
        
        traffic_df = preprocessor.create_time_buckets(traffic_df)
        
        merged_df = preprocessor.merge_events_data(traffic_df, events_df)
        
        # Check event features exist
        event_cols = ['event_count_1km', 'event_popularity_sum_1km', 'dist_to_nearest_event_m']
        assert all(col in merged_df.columns for col in event_cols)
        
        # Check values are non-negative
        for col in ['event_count_1km', 'event_popularity_sum_1km']:
            assert merged_df[col].min() >= 0
    
    def test_validate_processed_data(self, sample_config, temp_dir, sample_data):
        """Test data validation"""
        config_path = Path(temp_dir) / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(sample_config, f)
        
        preprocessor = TrafficDataPreprocessor(str(config_path))
        
        # Create valid processed data
        traffic_df = sample_data['traffic'].copy()
        traffic_df = preprocessor.create_time_buckets(traffic_df)
        traffic_df = preprocessor.add_temporal_features(traffic_df)
        
        # Should pass validation
        assert preprocessor.validate_processed_data(traffic_df) == True
        
        # Test with invalid data (missing required column)
        invalid_df = traffic_df.drop(columns=['congestion_score'])
        assert preprocessor.validate_processed_data(invalid_df) == False
        
        # Test with invalid congestion scores
        invalid_df2 = traffic_df.copy()
        invalid_df2.loc[0, 'congestion_score'] = 2.0  # Invalid value > 1
        assert preprocessor.validate_processed_data(invalid_df2) == False


def test_preprocessing_pipeline_integration():
    """Integration test for the full preprocessing pipeline"""
    
    # Create minimal test data
    test_data = create_minimal_test_data()
    
    # Create temporary directory and config
    with tempfile.TemporaryDirectory() as tmpdir:
        # Setup directory structure
        raw_dir = Path(tmpdir) / 'data' / 'raw'
        processed_dir = Path(tmpdir) / 'data' / 'processed'
        reports_dir = Path(tmpdir) / 'reports'
        
        raw_dir.mkdir(parents=True)
        processed_dir.mkdir(parents=True)
        reports_dir.mkdir(parents=True)
        
        # Save test data
        for name, df in test_data.items():
            df.to_parquet(raw_dir / f'{name}.parquet', index=False)
        
        # Create config
        config = {
            'preprocessing': {
                'time_bucket_minutes': 15,
                'missing_data': {
                    'forward_fill_limit_minutes': 30,
                    'use_segment_median': True
                },
                'outlier_handling': {
                    'winsorize_percentiles': [1, 99],
                    'speed_range': [0, 120]
                },
                'feature_engineering': {
                    'lag_periods': [1],
                    'rolling_windows': [4]
                }
            },
            'cross_validation': {
                'initial_train_days': 1,
                'forecast_horizon_days': 1
            },
            'paths': {
                'raw_data': str(raw_dir),
                'processed_data': str(processed_dir),
                'reports': str(reports_dir)
            },
            'logging': {
                'level': 'INFO',
                'file': str(Path(tmpdir) / 'test.log')
            }
        }
        
        config_path = Path(tmpdir) / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(config, f)
        
        # Run preprocessing pipeline
        preprocessor = TrafficDataPreprocessor(str(config_path))
        
        # This should complete without errors
        try:
            preprocessor.run_full_pipeline()
            
            # Check output files exist
            assert (processed_dir / 'train_features.parquet').exists()
            assert (processed_dir / 'test_features.parquet').exists()
            assert (processed_dir / 'feature_columns.txt').exists()
            
            # Load and check processed data
            train_df = pd.read_parquet(processed_dir / 'train_features.parquet')
            test_df = pd.read_parquet(processed_dir / 'test_features.parquet')
            
            assert len(train_df) > 0
            assert len(test_df) > 0
            assert 'congestion_score' in train_df.columns
            assert 'time_bucket' in train_df.columns
            
            pipeline_success = True
            
        except Exception as e:
            print(f"Pipeline failed: {e}")
            pipeline_success = False
        
        assert pipeline_success == True


if __name__ == "__main__":
    pytest.main([__file__])
