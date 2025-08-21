"""
XGBoost Training Module

This module implements gradient boosting regression using XGBoost
to predict traffic congestion. It uses tabular features including:
- Temporal features (hour, day, seasonality)
- Spatial features (road characteristics, location)
- Weather and event features
- ALS latent factors as additional inputs
- Prophet predictions as features

Features:
- Hyperparameter tuning with Optuna
- Feature importance analysis
- Cross-validation with time series splits
- SHAP explainability
"""

import pandas as pd
import numpy as np
import yaml
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
import joblib
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import optuna
import shap
import warnings

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


class XGBoostTrainer:
    """XGBoost trainer for traffic prediction"""
    
    def __init__(self, config_path: str = 'config.yaml'):
        """
        Initialize XGBoost trainer
        
        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.xgb_config = self.config['models']['xgboost']
        self.tuning_config = self.config['tuning']
        self.model_dir = Path(self.config['paths']['models'])
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Initialized XGBoost trainer")
    
    def prepare_features(self, df: pd.DataFrame, include_prophet: bool = True,
                        include_als: bool = True) -> Tuple[pd.DataFrame, List[str]]:
        """
        Prepare features for XGBoost training
        
        Args:
            df: Input DataFrame
            include_prophet: Whether to include Prophet predictions as features
            include_als: Whether to include ALS factors as features
            
        Returns:
            Tuple of (features_df, feature_names)
        """
        logger.info("Preparing features for XGBoost...")
        
        features_df = df.copy()
        exclude_cols = ['segment_id', 'time_bucket', 'congestion_score', 'travel_time_ratio']
        
        # Get feature columns
        feature_cols = [col for col in features_df.columns if col not in exclude_cols]
        
        # Optionally exclude Prophet predictions if training Prophet residuals
        if not include_prophet:
            feature_cols = [col for col in feature_cols if not col.startswith('prophet_')]
        
        # Optionally exclude ALS factors
        if not include_als:
            feature_cols = [col for col in feature_cols if not col.startswith('als_factor_')]
        
        # Handle categorical variables
        categorical_cols = features_df.select_dtypes(include=['object', 'category']).columns
        categorical_cols = [col for col in categorical_cols if col in feature_cols]
        
        if categorical_cols:
            logger.info(f"Encoding categorical columns: {categorical_cols}")
            for col in categorical_cols:
                # Simple label encoding for tree-based models
                features_df[col] = pd.Categorical(features_df[col]).codes
        
        # Handle missing values
        for col in feature_cols:
            if features_df[col].isnull().any():
                if features_df[col].dtype in ['int64', 'float64']:
                    features_df[col] = features_df[col].fillna(features_df[col].median())
                else:
                    features_df[col] = features_df[col].fillna(-1)
        
        logger.info(f"Prepared {len(feature_cols)} features for XGBoost")
        return features_df, feature_cols
    
    def create_time_series_splits(self, df: pd.DataFrame, n_splits: int = 5) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Create time series cross-validation splits
        
        Args:
            df: DataFrame with time_bucket column
            n_splits: Number of CV splits
            
        Returns:
            List of (train_indices, val_indices) tuples
        """
        logger.info(f"Creating {n_splits} time series CV splits...")
        
        # Sort by time
        df_sorted = df.sort_values('time_bucket').reset_index(drop=True)
        
        # Create time-based splits
        tscv = TimeSeriesSplit(n_splits=n_splits)
        splits = []
        
        for train_idx, val_idx in tscv.split(df_sorted):
            splits.append((train_idx, val_idx))
        
        logger.info(f"Created {len(splits)} time series splits")
        return splits
    
    def objective_function(self, trial: optuna.Trial, X: pd.DataFrame, y: pd.Series,
                          cv_splits: List[Tuple[np.ndarray, np.ndarray]]) -> float:
        """
        Optuna objective function for hyperparameter tuning
        
        Args:
            trial: Optuna trial object
            X: Feature matrix
            y: Target vector
            cv_splits: Cross-validation splits
            
        Returns:
            Mean validation score
        """
        # Suggest hyperparameters
        params = {
            'objective': 'reg:squarederror',
            'eval_metric': 'mae',
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
            'random_state': 42,
            'verbosity': 0
        }
        
        # Cross-validation
        val_scores = []
        
        for train_idx, val_idx in cv_splits:
            X_train_fold = X.iloc[train_idx]
            X_val_fold = X.iloc[val_idx]
            y_train_fold = y.iloc[train_idx]
            y_val_fold = y.iloc[val_idx]
            
            # Train model
            model = xgb.XGBRegressor(**params)
            model.fit(
                X_train_fold, y_train_fold,
                eval_set=[(X_val_fold, y_val_fold)],
                early_stopping_rounds=50,
                verbose=False
            )
            
            # Predict and evaluate
            y_pred = model.predict(X_val_fold)
            mae = mean_absolute_error(y_val_fold, y_pred)
            val_scores.append(mae)
        
        return np.mean(val_scores)
    
    def tune_hyperparameters(self, X: pd.DataFrame, y: pd.Series,
                           cv_splits: List[Tuple[np.ndarray, np.ndarray]]) -> Dict[str, Any]:
        """
        Tune hyperparameters using Optuna
        
        Args:
            X: Feature matrix
            y: Target vector
            cv_splits: Cross-validation splits
            
        Returns:
            Best hyperparameters
        """
        if not self.tuning_config['enabled']:
            logger.info("Hyperparameter tuning disabled, using default parameters")
            return self.xgb_config
        
        logger.info("Starting hyperparameter tuning with Optuna...")
        
        # Create study
        study = optuna.create_study(
            direction='minimize',
            sampler=optuna.samplers.TPESampler(seed=42)
        )
        
        # Optimize
        study.optimize(
            lambda trial: self.objective_function(trial, X, y, cv_splits),
            n_trials=self.tuning_config['n_trials'],
            timeout=self.tuning_config['timeout_minutes'] * 60,
            show_progress_bar=True
        )
        
        # Get best parameters
        best_params = study.best_params
        best_params.update({
            'objective': 'reg:squarederror',
            'eval_metric': 'mae',
            'random_state': 42,
            'verbosity': 0
        })
        
        logger.info(f"Best hyperparameters: {best_params}")
        logger.info(f"Best CV score: {study.best_value:.4f}")
        
        # Save tuning results
        tuning_results = {
            'best_params': best_params,
            'best_score': study.best_value,
            'n_trials': len(study.trials),
            'study_summary': {
                'best_trial': study.best_trial.number,
                'best_value': study.best_value
            }
        }
        
        import json
        with open(self.model_dir / 'xgb_tuning_results.json', 'w') as f:
            json.dump(tuning_results, f, indent=2)
        
        return best_params
    
    def train_xgboost_model(self, X_train: pd.DataFrame, y_train: pd.Series,
                          X_val: pd.DataFrame, y_val: pd.Series,
                          params: Dict[str, Any]) -> xgb.XGBRegressor:
        """
        Train XGBoost model
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            params: Model hyperparameters
            
        Returns:
            Trained XGBoost model
        """
        logger.info("Training XGBoost model...")
        
        # Create model
        model = xgb.XGBRegressor(**params)
        
        # Train with early stopping
        model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            eval_names=['train', 'val'],
            early_stopping_rounds=50,
            verbose=True
        )
        
        logger.info("XGBoost training completed")
        return model
    
    def evaluate_model(self, model: xgb.XGBRegressor, X: pd.DataFrame, 
                      y: pd.Series, dataset_name: str = "validation") -> Dict[str, float]:
        """
        Evaluate model performance
        
        Args:
            model: Trained model
            X: Features
            y: True targets
            dataset_name: Name of dataset being evaluated
            
        Returns:
            Dictionary of metrics
        """
        logger.info(f"Evaluating model on {dataset_name} set...")
        
        # Make predictions
        y_pred = model.predict(X)
        
        # Calculate metrics
        mae = mean_absolute_error(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        r2 = r2_score(y, y_pred)
        
        # MAPE (handle division by zero)
        mape = np.mean(np.abs((y - y_pred) / (y + 1e-8))) * 100
        
        metrics = {
            f'{dataset_name}_mae': mae,
            f'{dataset_name}_rmse': rmse,
            f'{dataset_name}_r2': r2,
            f'{dataset_name}_mape': mape,
            f'{dataset_name}_n_samples': len(y)
        }
        
        logger.info(f"{dataset_name.capitalize()} metrics: MAE={mae:.4f}, RMSE={rmse:.4f}, R²={r2:.4f}")
        return metrics
    
    def analyze_feature_importance(self, model: xgb.XGBRegressor, 
                                 feature_names: List[str]) -> pd.DataFrame:
        """
        Analyze feature importance
        
        Args:
            model: Trained model
            feature_names: List of feature names
            
        Returns:
            DataFrame with feature importance
        """
        logger.info("Analyzing feature importance...")
        
        # Get feature importance
        importance_gain = model.feature_importances_
        importance_split = model.get_booster().get_score(importance_type='frequency')
        
        # Create importance DataFrame
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance_gain': importance_gain,
            'importance_split': [importance_split.get(f'f{i}', 0) for i in range(len(feature_names))]
        })
        
        # Sort by importance
        importance_df = importance_df.sort_values('importance_gain', ascending=False)
        
        # Add relative importance
        importance_df['importance_gain_pct'] = (
            importance_df['importance_gain'] / importance_df['importance_gain'].sum() * 100
        )
        
        logger.info(f"Top 10 features by importance:")
        for _, row in importance_df.head(10).iterrows():
            logger.info(f"  {row['feature']}: {row['importance_gain_pct']:.2f}%")
        
        return importance_df
    
    def generate_shap_values(self, model: xgb.XGBRegressor, X_sample: pd.DataFrame,
                           max_samples: int = 1000) -> Tuple[shap.Explainer, np.ndarray]:
        """
        Generate SHAP values for model explainability
        
        Args:
            model: Trained model
            X_sample: Sample data for SHAP analysis
            max_samples: Maximum number of samples to use
            
        Returns:
            Tuple of (explainer, shap_values)
        """
        logger.info("Generating SHAP values...")
        
        # Sample data if too large
        if len(X_sample) > max_samples:
            X_sample = X_sample.sample(max_samples, random_state=42)
        
        # Create SHAP explainer
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        
        logger.info(f"Generated SHAP values for {len(X_sample)} samples")
        return explainer, shap_values
    
    def save_xgboost_artifacts(self, model: xgb.XGBRegressor, feature_names: List[str],
                             importance_df: pd.DataFrame, metrics: Dict[str, float],
                             shap_explainer: Optional[shap.Explainer] = None) -> None:
        """
        Save XGBoost model and artifacts
        
        Args:
            model: Trained model
            feature_names: List of feature names
            importance_df: Feature importance DataFrame
            metrics: Training metrics
            shap_explainer: SHAP explainer (optional)
        """
        logger.info("Saving XGBoost artifacts...")
        
        # Save model
        model_path = self.model_dir / 'xgboost_model.pkl'
        joblib.dump(model, model_path)
        
        # Save feature names
        with open(self.model_dir / 'xgb_feature_names.txt', 'w') as f:
            for name in feature_names:
                f.write(f"{name}\n")
        
        # Save feature importance
        importance_df.to_csv(self.model_dir / 'xgb_feature_importance.csv', index=False)
        
        # Save top features for quick reference
        top_features = importance_df.head(10)[['feature', 'importance_gain_pct']]
        top_features.to_csv(self.model_dir / 'xgb_top_features.csv', index=False)
        
        # Save SHAP explainer
        if shap_explainer is not None:
            joblib.dump(shap_explainer, self.model_dir / 'xgb_shap_explainer.pkl')
        
        # Save metadata
        metadata = {
            'model_type': 'XGBoost',
            'training_timestamp': datetime.now().isoformat(),
            'model_config': self.xgb_config,
            'n_features': len(feature_names),
            'feature_names': feature_names,
            'metrics': metrics,
            'top_features': top_features.to_dict('records')
        }
        
        import json
        with open(self.model_dir / 'xgb_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        logger.info(f"Saved XGBoost artifacts to {self.model_dir}")
    
    def create_residual_target(self, df: pd.DataFrame, prophet_col: str = 'prophet_prediction') -> pd.Series:
        """
        Create residual target for ensemble training (actual - prophet)
        
        Args:
            df: DataFrame with actual and prophet predictions
            prophet_col: Column name with Prophet predictions
            
        Returns:
            Series with residual targets
        """
        if prophet_col in df.columns:
            residuals = df['congestion_score'] - df[prophet_col]
            logger.info(f"Created residual targets: mean={residuals.mean():.4f}, std={residuals.std():.4f}")
            return residuals
        else:
            logger.warning(f"Prophet column {prophet_col} not found, using original targets")
            return df['congestion_score']
    
    def train_and_save(self, train_df: pd.DataFrame, val_df: Optional[pd.DataFrame] = None,
                      train_residuals: bool = False) -> Tuple[xgb.XGBRegressor, Dict[str, float]]:
        """
        Complete XGBoost training pipeline
        
        Args:
            train_df: Training data
            val_df: Validation data (optional)
            train_residuals: Whether to train on Prophet residuals
            
        Returns:
            Tuple of (trained_model, metrics)
        """
        logger.info("Starting XGBoost training pipeline...")
        
        try:
            # Prepare features
            features_df, feature_names = self.prepare_features(
                train_df, 
                include_prophet=not train_residuals,
                include_als=True
            )
            
            # Prepare targets
            if train_residuals:
                y = self.create_residual_target(train_df)
                logger.info("Training XGBoost on Prophet residuals")
            else:
                y = train_df['congestion_score']
                logger.info("Training XGBoost on original targets")
            
            X = features_df[feature_names]
            
            # Create validation split if not provided
            if val_df is None:
                # Use last 20% as validation
                split_idx = int(len(X) * 0.8)
                X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
                y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]
            else:
                X_train, y_train = X, y
                val_features_df, _ = self.prepare_features(
                    val_df,
                    include_prophet=not train_residuals,
                    include_als=True
                )
                X_val = val_features_df[feature_names]
                if train_residuals:
                    y_val = self.create_residual_target(val_df)
                else:
                    y_val = val_df['congestion_score']
            
            # Create CV splits for hyperparameter tuning
            cv_splits = self.create_time_series_splits(
                pd.concat([X_train, y_train], axis=1),
                n_splits=3
            )
            
            # Tune hyperparameters
            best_params = self.tune_hyperparameters(X_train, y_train, cv_splits)
            
            # Train final model
            model = self.train_xgboost_model(X_train, y_train, X_val, y_val, best_params)
            
            # Evaluate model
            train_metrics = self.evaluate_model(model, X_train, y_train, "train")
            val_metrics = self.evaluate_model(model, X_val, y_val, "validation")
            
            all_metrics = {**train_metrics, **val_metrics}
            
            # Feature importance analysis
            importance_df = self.analyze_feature_importance(model, feature_names)
            
            # SHAP analysis
            shap_explainer, _ = self.generate_shap_values(model, X_train.sample(min(500, len(X_train))))
            
            # Save artifacts
            self.save_xgboost_artifacts(model, feature_names, importance_df, all_metrics, shap_explainer)
            
            logger.info("XGBoost training pipeline completed successfully!")
            return model, all_metrics
            
        except Exception as e:
            logger.error(f"XGBoost training failed: {e}")
            raise


def load_xgboost_model(models_dir: str = 'models') -> Tuple[xgb.XGBRegressor, List[str]]:
    """
    Load saved XGBoost model
    
    Args:
        models_dir: Directory containing saved models
        
    Returns:
        Tuple of (model, feature_names)
    """
    models_path = Path(models_dir)
    
    # Load model
    model = joblib.load(models_path / 'xgboost_model.pkl')
    
    # Load feature names
    with open(models_path / 'xgb_feature_names.txt', 'r') as f:
        feature_names = [line.strip() for line in f]
    
    return model, feature_names


def predict_with_xgboost(new_df: pd.DataFrame, models_dir: str = 'models') -> np.ndarray:
    """
    Generate predictions for new data using saved XGBoost model
    
    Args:
        new_df: New data to predict on
        models_dir: Directory containing saved models
        
    Returns:
        Array of predictions
    """
    model, feature_names = load_xgboost_model(models_dir)
    
    # Prepare features
    trainer = XGBoostTrainer()
    features_df, _ = trainer.prepare_features(new_df)
    X = features_df[feature_names]
    
    # Generate predictions
    predictions = model.predict(X)
    return predictions


def main():
    """Main function for XGBoost training"""
    # Load processed training data
    train_df = pd.read_parquet('data/processed/train_features.parquet')
    
    # Try to load data with Prophet predictions
    prophet_file = Path('data/processed/train_with_prophet.parquet')
    if prophet_file.exists():
        train_df = pd.read_parquet(prophet_file)
        logger.info("Loaded training data with Prophet predictions")
    
    # Initialize and run XGBoost trainer
    trainer = XGBoostTrainer()
    model, metrics = trainer.train_and_save(train_df, train_residuals=False)
    
    print(f"XGBoost training completed.")
    print(f"Validation MAE: {metrics.get('validation_mae', 'N/A'):.4f}")
    print(f"Validation R²: {metrics.get('validation_r2', 'N/A'):.4f}")


if __name__ == "__main__":
    main()
