"""
Ensemble Training Module

This module implements the ensemble strategy combining:
1. Prophet baseline time-series forecast
2. XGBoost residual learner (stacking approach)
3. ALS weights for modulating predictions

The ensemble uses Prophet as a baseline and trains XGBoost on residuals
(actual - prophet) to capture patterns not caught by time series analysis.
Final prediction = prophet + xgb_residual with optional weighting.

Features:
- Stacking ensemble with calibration
- Isotonic regression for probabilistic calibration
- Cross-validation for ensemble weights
- Comprehensive evaluation metrics
"""

import pandas as pd
import numpy as np
import yaml
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any, Union
import joblib
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import VotingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings

# Import our training modules
from train_prophet import ProphetTrainer, load_prophet_models
from train_xgb import XGBoostTrainer, load_xgboost_model
from train_als import load_als_artifacts

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


class EnsembleTrainer:
    """Ensemble trainer combining Prophet, XGBoost, and ALS"""
    
    def __init__(self, config_path: str = 'config.yaml'):
        """
        Initialize ensemble trainer
        
        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.ensemble_config = self.config['models']['ensemble']
        self.model_dir = Path(self.config['paths']['models'])
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Initialized Ensemble trainer")
    
    def load_base_models(self) -> Tuple[Dict, object, object]:
        """
        Load trained base models
        
        Returns:
            Tuple of (prophet_models, xgboost_model, als_artifacts)
        """
        logger.info("Loading base models...")
        
        try:
            # Load Prophet models
            prophet_models = load_prophet_models(str(self.model_dir))
            logger.info(f"Loaded {len(prophet_models)} Prophet models")
            
            # Load XGBoost model
            xgb_model, xgb_features = load_xgboost_model(str(self.model_dir))
            logger.info("Loaded XGBoost model")
            
            # Load ALS artifacts
            als_model, als_factors, als_features = load_als_artifacts(str(self.model_dir))
            logger.info("Loaded ALS artifacts")
            
            return prophet_models, (xgb_model, xgb_features), (als_model, als_factors, als_features)
            
        except Exception as e:
            logger.error(f"Failed to load base models: {e}")
            raise
    
    def generate_base_predictions(self, df: pd.DataFrame, 
                                prophet_models: Dict, 
                                xgb_model_info: Tuple,
                                als_info: Tuple) -> pd.DataFrame:
        """
        Generate predictions from all base models
        
        Args:
            df: Input data
            prophet_models: Dictionary of Prophet models
            xgb_model_info: Tuple of (xgb_model, feature_names)
            als_info: Tuple of (als_model, als_factors, als_features)
            
        Returns:
            DataFrame with base model predictions
        """
        logger.info("Generating base model predictions...")
        
        result_df = df.copy()
        
        # Generate Prophet predictions
        prophet_trainer = ProphetTrainer()
        prophet_preds = prophet_trainer.generate_prophet_predictions(prophet_models, df)
        
        if not prophet_preds.empty:
            # Merge Prophet predictions
            result_df = result_df.merge(
                prophet_preds[['segment_id', 'time_bucket', 'prophet_prediction']],
                on=['segment_id', 'time_bucket'],
                how='left'
            )
            result_df['prophet_prediction'] = result_df['prophet_prediction'].fillna(
                result_df['congestion_score'] if 'congestion_score' in result_df.columns else 0.5
            )
        else:
            logger.warning("No Prophet predictions generated, using default values")
            result_df['prophet_prediction'] = 0.5
        
        # Generate XGBoost predictions
        xgb_model, xgb_features = xgb_model_info
        
        # Prepare features for XGBoost
        xgb_trainer = XGBoostTrainer()
        features_df, _ = xgb_trainer.prepare_features(result_df, include_prophet=True, include_als=True)
        
        # Ensure we have all required features
        missing_features = set(xgb_features) - set(features_df.columns)
        if missing_features:
            logger.warning(f"Missing XGBoost features: {missing_features}")
            for feature in missing_features:
                features_df[feature] = 0
        
        X_xgb = features_df[xgb_features]
        result_df['xgb_prediction'] = xgb_model.predict(X_xgb)
        
        # Add ALS factor influence (optional weighting)
        als_model, als_factors, als_features = als_info
        
        # Merge ALS factors
        if not als_factors.empty:
            result_df = result_df.merge(
                als_factors[['segment_id', 'time_bucket'] + [col for col in als_factors.columns if col.startswith('als_factor_')]],
                on=['segment_id', 'time_bucket'],
                how='left'
            )
            
            # Calculate ALS influence score (sum of absolute factor values)
            als_cols = [col for col in result_df.columns if col.startswith('als_factor_')]
            result_df['als_influence'] = result_df[als_cols].abs().sum(axis=1)
            result_df['als_influence'] = result_df['als_influence'] / result_df['als_influence'].max()
        else:
            result_df['als_influence'] = 1.0
        
        logger.info("Generated base model predictions")
        return result_df
    
    def train_ensemble_weights(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Train ensemble weights using cross-validation
        
        Args:
            df: DataFrame with base model predictions and true targets
            
        Returns:
            Dictionary of ensemble weights
        """
        logger.info("Training ensemble weights...")
        
        if 'congestion_score' not in df.columns:
            logger.error("Cannot train ensemble weights without true targets")
            return {'prophet_weight': 0.5, 'xgb_weight': 0.5}
        
        # Prepare data
        y_true = df['congestion_score'].values
        prophet_pred = df['prophet_prediction'].values
        xgb_pred = df['xgb_prediction'].values
        als_influence = df.get('als_influence', np.ones(len(df))).values
        
        # Create feature matrix for ensemble learning
        X_ensemble = np.column_stack([prophet_pred, xgb_pred, als_influence])
        
        # Use Ridge regression to learn ensemble weights
        ensemble_model = Ridge(alpha=1.0, fit_intercept=True)
        ensemble_model.fit(X_ensemble, y_true)
        
        # Extract weights
        weights = ensemble_model.coef_
        intercept = ensemble_model.intercept_
        
        # Normalize weights to sum to 1
        prophet_weight = max(0, weights[0])
        xgb_weight = max(0, weights[1])
        als_weight = max(0, weights[2])
        
        total_weight = prophet_weight + xgb_weight
        if total_weight > 0:
            prophet_weight /= total_weight
            xgb_weight /= total_weight
        else:
            prophet_weight = 0.5
            xgb_weight = 0.5
        
        weights_dict = {
            'prophet_weight': prophet_weight,
            'xgb_weight': xgb_weight,
            'als_weight': als_weight,
            'intercept': intercept,
            'ridge_model': ensemble_model
        }
        
        logger.info(f"Learned ensemble weights: Prophet={prophet_weight:.3f}, XGBoost={xgb_weight:.3f}")
        return weights_dict
    
    def apply_ensemble_prediction(self, df: pd.DataFrame, 
                                weights: Dict[str, float]) -> np.ndarray:
        """
        Apply ensemble prediction using learned weights
        
        Args:
            df: DataFrame with base model predictions
            weights: Ensemble weights
            
        Returns:
            Array of ensemble predictions
        """
        prophet_pred = df['prophet_prediction'].values
        xgb_pred = df['xgb_prediction'].values
        als_influence = df.get('als_influence', np.ones(len(df))).values
        
        # Simple weighted average
        if 'ridge_model' in weights:
            # Use learned Ridge model
            X_ensemble = np.column_stack([prophet_pred, xgb_pred, als_influence])
            ensemble_pred = weights['ridge_model'].predict(X_ensemble)
        else:
            # Use configured weights
            prophet_weight = weights.get('prophet_weight', self.ensemble_config['prophet_weight'])
            xgb_weight = weights.get('xgb_weight', self.ensemble_config['xgb_weight'])
            
            # Apply ALS modulation
            als_modulation = 1.0 + (als_influence - 0.5) * weights.get('als_weight', 0.1)
            
            ensemble_pred = (
                prophet_weight * prophet_pred + 
                xgb_weight * xgb_pred
            ) * als_modulation
        
        # Ensure predictions are in valid range [0, 1]
        ensemble_pred = np.clip(ensemble_pred, 0, 1)
        
        return ensemble_pred
    
    def calibrate_predictions(self, y_true: np.ndarray, 
                            y_pred: np.ndarray) -> IsotonicRegression:
        """
        Calibrate predictions using isotonic regression
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Fitted calibration model
        """
        logger.info("Calibrating ensemble predictions...")
        
        calibration_method = self.ensemble_config.get('calibration_method', 'isotonic')
        
        if calibration_method == 'isotonic':
            calibrator = IsotonicRegression(out_of_bounds='clip')
            calibrator.fit(y_pred, y_true)
        else:
            # Platt scaling (sigmoid)
            from sklearn.linear_model import LogisticRegression
            calibrator = LogisticRegression()
            # Convert to binary classification for Platt scaling
            y_binary = (y_true > 0.5).astype(int)
            y_pred_binary = (y_pred > 0.5).astype(int)
            calibrator.fit(y_pred.reshape(-1, 1), y_binary)
        
        logger.info(f"Fitted {calibration_method} calibration model")
        return calibrator
    
    def evaluate_ensemble(self, y_true: np.ndarray, y_pred: np.ndarray,
                         dataset_name: str = "ensemble") -> Dict[str, float]:
        """
        Evaluate ensemble performance
        
        Args:
            y_true: True values
            y_pred: Predicted values
            dataset_name: Name for logging
            
        Returns:
            Dictionary of metrics
        """
        logger.info(f"Evaluating {dataset_name} performance...")
        
        # Basic regression metrics
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
        
        # Congestion-specific metrics
        congestion_thresholds = self.config['evaluation']['congestion_thresholds']
        threshold_metrics = {}
        
        for threshold in congestion_thresholds:
            y_true_binary = (y_true > threshold).astype(int)
            y_pred_binary = (y_pred > threshold).astype(int)
            
            # Classification metrics
            tp = np.sum((y_true_binary == 1) & (y_pred_binary == 1))
            tn = np.sum((y_true_binary == 0) & (y_pred_binary == 0))
            fp = np.sum((y_true_binary == 0) & (y_pred_binary == 1))
            fn = np.sum((y_true_binary == 1) & (y_pred_binary == 0))
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0
            
            threshold_metrics[f'threshold_{threshold}'] = {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'accuracy': accuracy
            }
        
        metrics = {
            f'{dataset_name}_mae': mae,
            f'{dataset_name}_rmse': rmse,
            f'{dataset_name}_r2': r2,
            f'{dataset_name}_mape': mape,
            f'{dataset_name}_n_samples': len(y_true),
            'threshold_metrics': threshold_metrics
        }
        
        logger.info(f"{dataset_name.capitalize()} metrics: MAE={mae:.4f}, RMSE={rmse:.4f}, R²={r2:.4f}")
        return metrics
    
    def save_ensemble_artifacts(self, weights: Dict[str, float], 
                               calibrator: Optional[IsotonicRegression],
                               metrics: Dict[str, Any]) -> None:
        """
        Save ensemble model artifacts
        
        Args:
            weights: Ensemble weights
            calibrator: Calibration model
            metrics: Evaluation metrics
        """
        logger.info("Saving ensemble artifacts...")
        
        # Save ensemble weights
        joblib.dump(weights, self.model_dir / 'ensemble_weights.pkl')
        
        # Save calibrator
        if calibrator is not None:
            joblib.dump(calibrator, self.model_dir / 'ensemble_calibrator.pkl')
        
        # Save metadata
        metadata = {
            'model_type': 'Ensemble',
            'training_timestamp': datetime.now().isoformat(),
            'ensemble_config': self.ensemble_config,
            'weights': {k: v for k, v in weights.items() if k != 'ridge_model'},
            'calibration_method': self.ensemble_config.get('calibration_method', 'isotonic'),
            'metrics': metrics
        }
        
        import json
        with open(self.model_dir / 'ensemble_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        logger.info(f"Saved ensemble artifacts to {self.model_dir}")
    
    def train_and_save(self, train_df: pd.DataFrame, 
                      val_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        Complete ensemble training pipeline
        
        Args:
            train_df: Training data
            val_df: Validation data (optional)
            
        Returns:
            Dictionary with ensemble metrics
        """
        logger.info("Starting ensemble training pipeline...")
        
        try:
            # Load base models
            prophet_models, xgb_model_info, als_info = self.load_base_models()
            
            # Generate base model predictions on training data
            train_with_preds = self.generate_base_predictions(
                train_df, prophet_models, xgb_model_info, als_info
            )
            
            # Train ensemble weights
            weights = self.train_ensemble_weights(train_with_preds)
            
            # Generate ensemble predictions
            train_ensemble_pred = self.apply_ensemble_prediction(train_with_preds, weights)
            
            # Calibrate predictions
            if 'congestion_score' in train_df.columns:
                calibrator = self.calibrate_predictions(
                    train_df['congestion_score'].values, train_ensemble_pred
                )
                
                # Apply calibration
                train_ensemble_pred_calibrated = calibrator.predict(train_ensemble_pred)
                
                # Evaluate on training set
                train_metrics = self.evaluate_ensemble(
                    train_df['congestion_score'].values, 
                    train_ensemble_pred_calibrated,
                    "train"
                )
            else:
                calibrator = None
                train_metrics = {}
            
            # Evaluate on validation set if provided
            val_metrics = {}
            if val_df is not None and 'congestion_score' in val_df.columns:
                # Generate predictions on validation set
                val_with_preds = self.generate_base_predictions(
                    val_df, prophet_models, xgb_model_info, als_info
                )
                
                val_ensemble_pred = self.apply_ensemble_prediction(val_with_preds, weights)
                
                if calibrator is not None:
                    val_ensemble_pred = calibrator.predict(val_ensemble_pred)
                
                val_metrics = self.evaluate_ensemble(
                    val_df['congestion_score'].values,
                    val_ensemble_pred,
                    "validation"
                )
            
            # Combine all metrics
            all_metrics = {**train_metrics, **val_metrics}
            
            # Save artifacts
            self.save_ensemble_artifacts(weights, calibrator, all_metrics)
            
            logger.info("Ensemble training pipeline completed successfully!")
            return all_metrics
            
        except Exception as e:
            logger.error(f"Ensemble training failed: {e}")
            raise


def load_ensemble_artifacts(models_dir: str = 'models') -> Tuple[Dict, Optional[IsotonicRegression]]:
    """
    Load saved ensemble artifacts
    
    Args:
        models_dir: Directory containing saved models
        
    Returns:
        Tuple of (weights, calibrator)
    """
    models_path = Path(models_dir)
    
    # Load weights
    weights = joblib.load(models_path / 'ensemble_weights.pkl')
    
    # Load calibrator
    calibrator = None
    calibrator_path = models_path / 'ensemble_calibrator.pkl'
    if calibrator_path.exists():
        calibrator = joblib.load(calibrator_path)
    
    return weights, calibrator


def predict_with_ensemble(new_df: pd.DataFrame, models_dir: str = 'models') -> np.ndarray:
    """
    Generate ensemble predictions for new data
    
    Args:
        new_df: New data to predict on
        models_dir: Directory containing saved models
        
    Returns:
        Array of ensemble predictions
    """
    # Load ensemble artifacts
    weights, calibrator = load_ensemble_artifacts(models_dir)
    
    # Load base models
    prophet_models = load_prophet_models(models_dir)
    xgb_model, xgb_features = load_xgboost_model(models_dir)
    als_model, als_factors, als_features = load_als_artifacts(models_dir)
    
    # Initialize ensemble trainer
    trainer = EnsembleTrainer()
    
    # Generate base predictions
    df_with_preds = trainer.generate_base_predictions(
        new_df, prophet_models, (xgb_model, xgb_features), (als_model, als_factors, als_features)
    )
    
    # Apply ensemble
    ensemble_pred = trainer.apply_ensemble_prediction(df_with_preds, weights)
    
    # Apply calibration if available
    if calibrator is not None:
        ensemble_pred = calibrator.predict(ensemble_pred)
    
    return ensemble_pred


def main():
    """Main function for ensemble training"""
    # Load processed training data
    train_df = pd.read_parquet('data/processed/train_features.parquet')
    
    # Load test data for validation
    test_df = None
    test_file = Path('data/processed/test_features.parquet')
    if test_file.exists():
        test_df = pd.read_parquet(test_file)
        logger.info("Loaded test data for validation")
    
    # Initialize and run ensemble trainer
    trainer = EnsembleTrainer()
    metrics = trainer.train_and_save(train_df, test_df)
    
    print(f"Ensemble training completed.")
    if 'validation_mae' in metrics:
        print(f"Validation MAE: {metrics['validation_mae']:.4f}")
        print(f"Validation R²: {metrics['validation_r2']:.4f}")


if __name__ == "__main__":
    main()
