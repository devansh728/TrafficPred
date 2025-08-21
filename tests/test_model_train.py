"""
Unit tests for model training modules
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import yaml
import joblib

import sys
sys.path.append('src')
sys.path.append('src/train')

from train_als import ALSTrainer
from train_prophet import ProphetTrainer
from train_xgb import XGBoostTrainer
from synthetic_data import create_minimal_test_data
from preprocess import TrafficDataPreprocessor


class TestALSTrainer:
    """Test cases for ALS trainer"""
    
    @pytest.fixture
    def sample_config(self):
        """Create sample configuration"""
        return {
            'models': {
                'als': {
                    'factors': 10,
                    'regularization': 0.01,
                    'iterations': 5,
                    'alpha': 40.0,
                    'random_state': 42
                }
            },
            'paths': {
                'models': 'models/test'
            }
        }
    
    @pytest.fixture
    def processed_data(self):
        """Create processed test data"""
        # Generate synthetic data
        test_data = create_minimal_test_data()
        
        # Create a simple processed dataframe
        traffic_df = test_data['traffic'].copy()
        
        # Add required columns for ALS training
        traffic_df['weather_temp'] = 20.0
        traffic_df['weather_precip'] = 0.0
        traffic_df['weather_wind'] = 10.0
        traffic_df['event_count_1km'] = 0
        traffic_df['event_popularity_sum_1km'] = 0.0
        traffic_df['transit_delay_avg_s'] = 30.0
        traffic_df['hour_sin'] = np.sin(2 * np.pi * 12 / 24)
        traffic_df['hour_cos'] = np.cos(2 * np.pi * 12 / 24)
        traffic_df['road_capacity'] = 1000
        traffic_df['num_lanes'] = 2
        traffic_df['population_density'] = 1000
        
        return traffic_df
    
    def test_init(self, sample_config):
        """Test ALS trainer initialization"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / 'config.yaml'
            sample_config['paths']['models'] = tmpdir
            
            with open(config_path, 'w') as f:
                yaml.dump(sample_config, f)
            
            trainer = ALSTrainer(str(config_path))
            assert trainer.als_config['factors'] == 10
            assert trainer.als_config['random_state'] == 42
    
    def test_prepare_feature_matrix(self, sample_config, processed_data):
        """Test feature matrix preparation"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / 'config.yaml'
            sample_config['paths']['models'] = tmpdir
            
            with open(config_path, 'w') as f:
                yaml.dump(sample_config, f)
            
            trainer = ALSTrainer(str(config_path))
            
            feature_matrix, feature_names, df_index = trainer.prepare_feature_matrix(processed_data)
            
            assert isinstance(feature_matrix, np.ndarray)
            assert len(feature_names) > 0
            assert len(df_index) == len(processed_data)
            assert feature_matrix.shape[0] == len(processed_data)
            assert feature_matrix.shape[1] == len(feature_names)
    
    def test_create_interaction_matrix(self, sample_config, processed_data):
        """Test interaction matrix creation"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / 'config.yaml'
            sample_config['paths']['models'] = tmpdir
            
            with open(config_path, 'w') as f:
                yaml.dump(sample_config, f)
            
            trainer = ALSTrainer(str(config_path))
            
            feature_matrix, _, df_index = trainer.prepare_feature_matrix(processed_data)
            interaction_matrix = trainer.create_interaction_matrix(feature_matrix, df_index)
            
            assert interaction_matrix.shape[0] == len(processed_data)
            assert interaction_matrix.shape[1] == feature_matrix.shape[1]
            assert hasattr(interaction_matrix, 'nnz')  # Sparse matrix property


class TestProphetTrainer:
    """Test cases for Prophet trainer"""
    
    @pytest.fixture
    def sample_config(self):
        """Create sample configuration"""
        return {
            'models': {
                'prophet': {
                    'seasonality_mode': 'additive',
                    'yearly_seasonality': False,
                    'weekly_seasonality': True,
                    'daily_seasonality': True,
                    'add_country_holidays': False,
                    'country': 'US',
                    'parallel_segments': 1
                }
            },
            'paths': {
                'models': 'models/test'
            }
        }
    
    @pytest.fixture
    def processed_data(self):
        """Create processed test data for Prophet"""
        test_data = create_minimal_test_data()
        traffic_df = test_data['traffic'].copy()
        
        # Add time bucket column (Prophet needs this)
        traffic_df['time_bucket'] = traffic_df['timestamp']
        
        # Add required features
        traffic_df['weather_temp'] = 20.0
        traffic_df['event_count_1km'] = 0
        traffic_df['is_rush_hour'] = False
        traffic_df['is_weekend'] = False
        
        return traffic_df
    
    def test_init(self, sample_config):
        """Test Prophet trainer initialization"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / 'config.yaml'
            sample_config['paths']['models'] = tmpdir
            
            with open(config_path, 'w') as f:
                yaml.dump(sample_config, f)
            
            trainer = ProphetTrainer(str(config_path))
            assert trainer.prophet_config['seasonality_mode'] == 'additive'
    
    def test_prepare_prophet_data(self, sample_config, processed_data):
        """Test Prophet data preparation"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / 'config.yaml'
            sample_config['paths']['models'] = tmpdir
            
            with open(config_path, 'w') as f:
                yaml.dump(sample_config, f)
            
            trainer = ProphetTrainer(str(config_path))
            
            # Test with specific segment
            segment_id = processed_data['segment_id'].iloc[0]
            prophet_df = trainer.prepare_prophet_data(processed_data, segment_id)
            
            assert not prophet_df.empty
            assert 'ds' in prophet_df.columns
            assert 'y' in prophet_df.columns
            assert len(prophet_df) > 0
    
    def test_create_prophet_model(self, sample_config):
        """Test Prophet model creation"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / 'config.yaml'
            sample_config['paths']['models'] = tmpdir
            
            with open(config_path, 'w') as f:
                yaml.dump(sample_config, f)
            
            trainer = ProphetTrainer(str(config_path))
            
            regressor_cols = ['weather_temp', 'is_rush_hour']
            model = trainer.create_prophet_model(regressor_cols)
            
            assert hasattr(model, 'fit')
            assert hasattr(model, 'predict')


class TestXGBoostTrainer:
    """Test cases for XGBoost trainer"""
    
    @pytest.fixture
    def sample_config(self):
        """Create sample configuration"""
        return {
            'models': {
                'xgboost': {
                    'n_estimators': 10,
                    'max_depth': 3,
                    'learning_rate': 0.3,
                    'random_state': 42
                }
            },
            'tuning': {
                'enabled': False
            },
            'paths': {
                'models': 'models/test'
            }
        }
    
    @pytest.fixture
    def processed_data(self):
        """Create processed test data for XGBoost"""
        test_data = create_minimal_test_data()
        traffic_df = test_data['traffic'].copy()
        
        # Add all required features
        traffic_df['time_bucket'] = traffic_df['timestamp']
        traffic_df['hour'] = traffic_df['timestamp'].dt.hour
        traffic_df['day_of_week'] = traffic_df['timestamp'].dt.dayofweek
        traffic_df['is_weekend'] = traffic_df['day_of_week'].isin([5, 6])
        traffic_df['weather_temp'] = 20.0
        traffic_df['weather_precip'] = 0.0
        traffic_df['event_count_1km'] = 0
        traffic_df['road_capacity'] = 1000
        traffic_df['num_lanes'] = 2
        traffic_df['prophet_prediction'] = traffic_df['congestion_score'] + np.random.normal(0, 0.1, len(traffic_df))
        
        # Add some ALS factors
        for i in range(5):
            traffic_df[f'als_factor_{i}'] = np.random.normal(0, 1, len(traffic_df))
        
        return traffic_df
    
    def test_init(self, sample_config):
        """Test XGBoost trainer initialization"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / 'config.yaml'
            sample_config['paths']['models'] = tmpdir
            
            with open(config_path, 'w') as f:
                yaml.dump(sample_config, f)
            
            trainer = XGBoostTrainer(str(config_path))
            assert trainer.xgb_config['n_estimators'] == 10
            assert trainer.xgb_config['random_state'] == 42
    
    def test_prepare_features(self, sample_config, processed_data):
        """Test feature preparation"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / 'config.yaml'
            sample_config['paths']['models'] = tmpdir
            
            with open(config_path, 'w') as f:
                yaml.dump(sample_config, f)
            
            trainer = XGBoostTrainer(str(config_path))
            
            features_df, feature_names = trainer.prepare_features(processed_data)
            
            assert len(feature_names) > 0
            assert len(features_df) == len(processed_data)
            
            # Check that excluded columns are not in features
            excluded = ['segment_id', 'time_bucket', 'congestion_score']
            for col in excluded:
                assert col not in feature_names
    
    def test_create_time_series_splits(self, sample_config, processed_data):
        """Test time series split creation"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / 'config.yaml'
            sample_config['paths']['models'] = tmpdir
            
            with open(config_path, 'w') as f:
                yaml.dump(sample_config, f)
            
            trainer = XGBoostTrainer(str(config_path))
            
            splits = trainer.create_time_series_splits(processed_data, n_splits=2)
            
            assert len(splits) == 2
            for train_idx, val_idx in splits:
                assert len(train_idx) > 0
                assert len(val_idx) > 0
                assert len(set(train_idx) & set(val_idx)) == 0  # No overlap
    
    def test_calculate_metrics(self, sample_config):
        """Test metric calculation"""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / 'config.yaml'
            sample_config['paths']['models'] = tmpdir
            
            with open(config_path, 'w') as f:
                yaml.dump(sample_config, f)
            
            trainer = XGBoostTrainer(str(config_path))
            
            # Create sample predictions
            y_true = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
            y_pred = np.array([0.15, 0.25, 0.55, 0.65, 0.85])
            
            metrics = trainer.evaluate_model(None, None, None)
            
            # Mock the model.predict call
            class MockModel:
                def predict(self, X):
                    return y_pred
            
            mock_model = MockModel()
            mock_X = np.zeros((5, 1))  # Dummy features
            
            # Test metric calculation directly
            from utils import ModelUtils
            metrics = ModelUtils.calculate_metrics(y_true, y_pred)
            
            assert 'mae' in metrics
            assert 'rmse' in metrics
            assert 'r2' in metrics
            assert 'mape' in metrics
            assert metrics['mae'] >= 0
            assert metrics['rmse'] >= 0


def test_model_training_integration():
    """Integration test for model training pipeline"""
    
    # Generate test data
    test_data = create_minimal_test_data()
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Setup directories
        raw_dir = Path(tmpdir) / 'data' / 'raw'
        processed_dir = Path(tmpdir) / 'data' / 'processed'
        models_dir = Path(tmpdir) / 'models'
        
        raw_dir.mkdir(parents=True)
        processed_dir.mkdir(parents=True)
        models_dir.mkdir(parents=True)
        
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
            'models': {
                'als': {
                    'factors': 5,
                    'regularization': 0.01,
                    'iterations': 3,
                    'alpha': 10.0,
                    'random_state': 42
                },
                'prophet': {
                    'seasonality_mode': 'additive',
                    'yearly_seasonality': False,
                    'weekly_seasonality': False,
                    'daily_seasonality': True,
                    'add_country_holidays': False,
                    'parallel_segments': 1
                },
                'xgboost': {
                    'n_estimators': 10,
                    'max_depth': 3,
                    'learning_rate': 0.3,
                    'random_state': 42
                }
            },
            'tuning': {
                'enabled': False
            },
            'cross_validation': {
                'initial_train_days': 1,
                'forecast_horizon_days': 1
            },
            'paths': {
                'raw_data': str(raw_dir),
                'processed_data': str(processed_dir),
                'models': str(models_dir),
                'reports': str(Path(tmpdir) / 'reports')
            },
            'logging': {
                'level': 'INFO',
                'file': str(Path(tmpdir) / 'test.log')
            }
        }
        
        config_path = Path(tmpdir) / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(config, f)
        
        try:
            # Run preprocessing first
            preprocessor = TrafficDataPreprocessor(str(config_path))
            preprocessor.run_full_pipeline()
            
            # Load processed data
            train_df = pd.read_parquet(processed_dir / 'train_features.parquet')
            
            # Test ALS training (simplified)
            als_trainer = ALSTrainer(str(config_path))
            feature_matrix, feature_names, df_index = als_trainer.prepare_feature_matrix(train_df)
            
            # Should create feature matrix without errors
            assert feature_matrix.shape[0] > 0
            assert len(feature_names) > 0
            
            integration_success = True
            
        except Exception as e:
            print(f"Integration test failed: {e}")
            integration_success = False
        
        assert integration_success == True


if __name__ == "__main__":
    pytest.main([__file__])
