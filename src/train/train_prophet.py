"""
Prophet Time Series Training Module

This module implements time series forecasting using Facebook Prophet.
It trains separate Prophet models for each road segment or geo-cluster
to capture temporal patterns in traffic congestion.

Features:
- Parallel training across segments using joblib
- Holiday effects and seasonality modeling
- External regressors from weather and events
- Model validation and diagnostics
"""

import pandas as pd
import numpy as np
import yaml
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
import joblib
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import pickle

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


class ProphetTrainer:
    """Prophet time series trainer for traffic prediction"""
    
    def __init__(self, config_path: str = 'config.yaml'):
        """
        Initialize Prophet trainer
        
        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.prophet_config = self.config['models']['prophet']
        self.model_dir = Path(self.config['paths']['models'])
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Initialized Prophet trainer")
    
    def prepare_prophet_data(self, df: pd.DataFrame, segment_id: str) -> pd.DataFrame:
        """
        Prepare data for Prophet training for a specific segment
        
        Args:
            df: Training data
            segment_id: Segment ID to filter for
            
        Returns:
            DataFrame in Prophet format
        """
        # Filter for specific segment
        segment_df = df[df['segment_id'] == segment_id].copy()
        
        if len(segment_df) == 0:
            logger.warning(f"No data found for segment {segment_id}")
            return pd.DataFrame()
        
        # Sort by time
        segment_df = segment_df.sort_values('time_bucket')
        
        # Create Prophet format DataFrame
        prophet_df = pd.DataFrame({
            'ds': segment_df['time_bucket'],
            'y': segment_df['congestion_score']
        })
        
        # Add external regressors
        regressor_cols = []
        
        # Weather regressors
        if 'weather_temp' in segment_df.columns:
            prophet_df['weather_temp'] = segment_df['weather_temp'].values
            regressor_cols.append('weather_temp')
        
        if 'weather_precip' in segment_df.columns:
            prophet_df['weather_precip'] = segment_df['weather_precip'].values
            regressor_cols.append('weather_precip')
        
        if 'weather_wind' in segment_df.columns:
            prophet_df['weather_wind'] = segment_df['weather_wind'].values
            regressor_cols.append('weather_wind')
        
        # Event regressors
        if 'event_count_1km' in segment_df.columns:
            prophet_df['event_count'] = segment_df['event_count_1km'].values
            regressor_cols.append('event_count')
        
        if 'event_popularity_sum_1km' in segment_df.columns:
            prophet_df['event_popularity'] = segment_df['event_popularity_sum_1km'].values
            regressor_cols.append('event_popularity')
        
        # Rush hour indicator
        if 'is_rush_hour' in segment_df.columns:
            prophet_df['is_rush_hour'] = segment_df['is_rush_hour'].astype(int).values
            regressor_cols.append('is_rush_hour')
        
        # Weekend indicator
        if 'is_weekend' in segment_df.columns:
            prophet_df['is_weekend'] = segment_df['is_weekend'].astype(int).values
            regressor_cols.append('is_weekend')
        
        # Store regressor columns for later use
        prophet_df.attrs['regressor_cols'] = regressor_cols
        
        return prophet_df
    
    def create_prophet_model(self, regressor_cols: List[str]) -> Prophet:
        """
        Create and configure Prophet model
        
        Args:
            regressor_cols: List of external regressor column names
            
        Returns:
            Configured Prophet model
        """
        # Initialize Prophet model
        model = Prophet(
            seasonality_mode=self.prophet_config['seasonality_mode'],
            yearly_seasonality=self.prophet_config['yearly_seasonality'],
            weekly_seasonality=self.prophet_config['weekly_seasonality'],
            daily_seasonality=self.prophet_config['daily_seasonality'],
            interval_width=0.95,
            changepoint_prior_scale=0.05,
            seasonality_prior_scale=10.0,
            holidays_prior_scale=10.0
        )
        
        # Add country holidays
        if self.prophet_config['add_country_holidays']:
            model.add_country_holidays(country_name=self.prophet_config['country'])
        
        # Add external regressors
        for regressor in regressor_cols:
            model.add_regressor(regressor, standardize=True)
        
        return model
    
    def train_single_prophet_model(self, segment_data: Tuple[str, pd.DataFrame]) -> Tuple[str, Any, Dict]:
        """
        Train Prophet model for a single segment
        
        Args:
            segment_data: Tuple of (segment_id, segment_dataframe)
            
        Returns:
            Tuple of (segment_id, trained_model, metrics)
        """
        segment_id, df = segment_data
        
        try:
            # Prepare data
            prophet_df = self.prepare_prophet_data(df, segment_id)
            
            if len(prophet_df) < 10:  # Need minimum data points
                logger.warning(f"Insufficient data for segment {segment_id}: {len(prophet_df)} points")
                return segment_id, None, {}
            
            regressor_cols = prophet_df.attrs.get('regressor_cols', [])
            
            # Create and train model
            model = self.create_prophet_model(regressor_cols)
            model.fit(prophet_df)
            
            # Perform cross-validation if enough data
            metrics = {}
            if len(prophet_df) >= 30:  # Need sufficient data for CV
                try:
                    cv_results = cross_validation(
                        model, 
                        initial='15 days',
                        period='3 days',
                        horizon='7 days',
                        parallel='threads'
                    )
                    cv_metrics = performance_metrics(cv_results)
                    metrics = {
                        'mae': cv_metrics['mae'].mean(),
                        'mape': cv_metrics['mape'].mean(),
                        'rmse': cv_metrics['rmse'].mean(),
                        'cv_coverage': cv_metrics['coverage'].mean()
                    }
                except Exception as e:
                    logger.warning(f"Cross-validation failed for segment {segment_id}: {e}")
                    metrics = {'cv_error': str(e)}
            
            # Add basic metrics
            metrics.update({
                'segment_id': segment_id,
                'n_observations': len(prophet_df),
                'regressor_count': len(regressor_cols),
                'regressors': regressor_cols
            })
            
            logger.info(f"Trained Prophet model for segment {segment_id}: {len(prophet_df)} observations")
            return segment_id, model, metrics
            
        except Exception as e:
            logger.error(f"Error training Prophet model for segment {segment_id}: {e}")
            return segment_id, None, {'error': str(e)}
    
    def train_prophet_models_parallel(self, df: pd.DataFrame) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        Train Prophet models for all segments in parallel
        
        Args:
            df: Complete training dataset
            
        Returns:
            Tuple of (models_dict, metrics_df)
        """
        logger.info("Training Prophet models in parallel...")
        
        # Get unique segments
        segments = df['segment_id'].unique()
        logger.info(f"Training Prophet models for {len(segments)} segments")
        
        # Prepare segment data
        segment_data_list = []
        for segment_id in segments:
            segment_df = df[df['segment_id'] == segment_id].copy()
            if len(segment_df) >= 5:  # Minimum threshold
                segment_data_list.append((segment_id, df))  # Pass full df for context
        
        logger.info(f"Training models for {len(segment_data_list)} segments with sufficient data")
        
        # Train models in parallel
        n_jobs = min(self.prophet_config['parallel_segments'], len(segment_data_list))
        models_dict = {}
        all_metrics = []
        
        if n_jobs == 1:
            # Sequential processing
            for segment_data in segment_data_list:
                segment_id, model, metrics = self.train_single_prophet_model(segment_data)
                if model is not None:
                    models_dict[segment_id] = model
                all_metrics.append(metrics)
        else:
            # Parallel processing
            with ProcessPoolExecutor(max_workers=n_jobs) as executor:
                # Submit all training jobs
                future_to_segment = {
                    executor.submit(self.train_single_prophet_model, segment_data): segment_data[0]
                    for segment_data in segment_data_list
                }
                
                # Collect results
                for future in as_completed(future_to_segment):
                    segment_id = future_to_segment[future]
                    try:
                        segment_id, model, metrics = future.result()
                        if model is not None:
                            models_dict[segment_id] = model
                        all_metrics.append(metrics)
                    except Exception as e:
                        logger.error(f"Error in parallel training for segment {segment_id}: {e}")
                        all_metrics.append({'segment_id': segment_id, 'error': str(e)})
        
        # Create metrics DataFrame
        metrics_df = pd.DataFrame(all_metrics)
        
        logger.info(f"Successfully trained {len(models_dict)} Prophet models")
        return models_dict, metrics_df
    
    def generate_prophet_predictions(self, models_dict: Dict[str, Any], 
                                   df: pd.DataFrame, future_periods: int = 0) -> pd.DataFrame:
        """
        Generate predictions using trained Prophet models
        
        Args:
            models_dict: Dictionary of trained Prophet models
            df: Data to predict on
            future_periods: Number of future periods to forecast
            
        Returns:
            DataFrame with predictions
        """
        logger.info("Generating Prophet predictions...")
        
        all_predictions = []
        
        for segment_id in df['segment_id'].unique():
            if segment_id not in models_dict:
                logger.warning(f"No trained model found for segment {segment_id}")
                continue
            
            model = models_dict[segment_id]
            
            # Prepare data for this segment
            segment_df = df[df['segment_id'] == segment_id].copy()
            prophet_df = self.prepare_prophet_data(df, segment_id)
            
            if len(prophet_df) == 0:
                continue
            
            # Create future dataframe
            if future_periods > 0:
                future = model.make_future_dataframe(
                    periods=future_periods, 
                    freq='15min',
                    include_history=True
                )
                
                # Fill future regressor values (use last known values)
                regressor_cols = prophet_df.attrs.get('regressor_cols', [])
                for col in regressor_cols:
                    if col in prophet_df.columns:
                        last_value = prophet_df[col].iloc[-1]
                        future[col] = future[col].fillna(last_value)
            else:
                future = prophet_df[['ds'] + prophet_df.attrs.get('regressor_cols', [])]
            
            # Generate predictions
            try:
                forecast = model.predict(future)
                
                # Extract relevant predictions
                segment_predictions = pd.DataFrame({
                    'segment_id': segment_id,
                    'time_bucket': forecast['ds'],
                    'prophet_prediction': forecast['yhat'],
                    'prophet_lower': forecast['yhat_lower'],
                    'prophet_upper': forecast['yhat_upper'],
                    'prophet_trend': forecast['trend']
                })
                
                # Add seasonality components if available
                if 'weekly' in forecast.columns:
                    segment_predictions['prophet_weekly'] = forecast['weekly']
                if 'yearly' in forecast.columns:
                    segment_predictions['prophet_yearly'] = forecast['yearly']
                if 'daily' in forecast.columns:
                    segment_predictions['prophet_daily'] = forecast['daily']
                
                all_predictions.append(segment_predictions)
                
            except Exception as e:
                logger.error(f"Error generating predictions for segment {segment_id}: {e}")
        
        if all_predictions:
            predictions_df = pd.concat(all_predictions, ignore_index=True)
            logger.info(f"Generated Prophet predictions for {len(predictions_df)} segment-time pairs")
            return predictions_df
        else:
            logger.warning("No predictions generated")
            return pd.DataFrame()
    
    def save_prophet_artifacts(self, models_dict: Dict[str, Any], 
                             metrics_df: pd.DataFrame) -> None:
        """
        Save Prophet models and artifacts
        
        Args:
            models_dict: Dictionary of trained models
            metrics_df: Training metrics
        """
        logger.info("Saving Prophet artifacts...")
        
        # Save individual models
        models_dir = self.model_dir / 'prophet_models'
        models_dir.mkdir(exist_ok=True)
        
        saved_models = {}
        for segment_id, model in models_dict.items():
            model_file = models_dir / f'prophet_{segment_id}.pkl'
            with open(model_file, 'wb') as f:
                pickle.dump(model, f)
            saved_models[segment_id] = str(model_file)
        
        # Save model registry
        joblib.dump(saved_models, self.model_dir / 'prophet_model_registry.pkl')
        
        # Save metrics
        metrics_df.to_parquet(self.model_dir / 'prophet_metrics.parquet', index=False)
        
        # Save summary statistics
        summary_stats = {
            'n_models_trained': len(models_dict),
            'total_segments': len(metrics_df),
            'successful_models': len([m for m in metrics_df['segment_id'] if m in models_dict]),
            'avg_mae': metrics_df['mae'].mean() if 'mae' in metrics_df.columns else None,
            'avg_mape': metrics_df['mape'].mean() if 'mape' in metrics_df.columns else None,
            'avg_rmse': metrics_df['rmse'].mean() if 'rmse' in metrics_df.columns else None
        }
        
        # Save metadata
        metadata = {
            'model_type': 'Prophet',
            'training_timestamp': datetime.now().isoformat(),
            'model_config': self.prophet_config,
            'summary_stats': summary_stats,
            'n_models': len(models_dict)
        }
        
        import json
        with open(self.model_dir / 'prophet_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        logger.info(f"Saved {len(models_dict)} Prophet models to {models_dir}")
        logger.info(f"Model registry saved to prophet_model_registry.pkl")
    
    def train_and_save(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """
        Complete Prophet training pipeline
        
        Args:
            train_df: Training data
            
        Returns:
            DataFrame with Prophet predictions on training data
        """
        logger.info("Starting Prophet training pipeline...")
        
        try:
            # Train models
            models_dict, metrics_df = self.train_prophet_models_parallel(train_df)
            
            # Generate predictions on training data
            predictions_df = self.generate_prophet_predictions(models_dict, train_df)
            
            # Save artifacts
            self.save_prophet_artifacts(models_dict, metrics_df)
            
            # Add predictions to training data
            if not predictions_df.empty:
                train_with_prophet = train_df.merge(
                    predictions_df[['segment_id', 'time_bucket', 'prophet_prediction']],
                    on=['segment_id', 'time_bucket'],
                    how='left'
                )
                train_with_prophet['prophet_prediction'] = train_with_prophet['prophet_prediction'].fillna(
                    train_with_prophet['congestion_score']
                )
            else:
                train_with_prophet = train_df.copy()
                train_with_prophet['prophet_prediction'] = train_with_prophet['congestion_score']
            
            logger.info("Prophet training pipeline completed successfully!")
            return train_with_prophet
            
        except Exception as e:
            logger.error(f"Prophet training failed: {e}")
            raise


def load_prophet_models(models_dir: str = 'models') -> Dict[str, Any]:
    """
    Load saved Prophet models
    
    Args:
        models_dir: Directory containing saved models
        
    Returns:
        Dictionary of loaded Prophet models
    """
    models_path = Path(models_dir)
    
    # Load model registry
    registry = joblib.load(models_path / 'prophet_model_registry.pkl')
    
    # Load individual models
    models_dict = {}
    for segment_id, model_file in registry.items():
        try:
            with open(model_file, 'rb') as f:
                models_dict[segment_id] = pickle.load(f)
        except Exception as e:
            logger.warning(f"Failed to load Prophet model for segment {segment_id}: {e}")
    
    return models_dict


def predict_with_prophet(new_df: pd.DataFrame, models_dir: str = 'models') -> pd.DataFrame:
    """
    Generate predictions for new data using saved Prophet models
    
    Args:
        new_df: New data to predict on
        models_dir: Directory containing saved models
        
    Returns:
        DataFrame with Prophet predictions
    """
    models_dict = load_prophet_models(models_dir)
    
    trainer = ProphetTrainer()
    predictions_df = trainer.generate_prophet_predictions(models_dict, new_df)
    
    return predictions_df


def main():
    """Main function for Prophet training"""
    # Load processed training data
    train_df = pd.read_parquet('data/processed/train_features.parquet')
    
    # Initialize and run Prophet trainer
    trainer = ProphetTrainer()
    train_with_prophet = trainer.train_and_save(train_df)
    
    # Save training data with Prophet predictions
    train_with_prophet.to_parquet('data/processed/train_with_prophet.parquet', index=False)
    
    print(f"Prophet training completed for {len(train_with_prophet)} observations.")


if __name__ == "__main__":
    main()
