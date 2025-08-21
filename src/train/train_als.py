"""
ALS (Alternating Least Squares) Training Module

This module implements matrix factorization using the implicit library
to learn latent factors from traffic, weather, events, and transit data.

The ALS model creates a factor matrix where:
- Rows: (segment_id, time_bucket) combinations
- Columns: Feature vectors (weather, events, transit, historical traffic)
- Factorization: Learns latent representations for each segment-time pair

These latent factors are then used as additional features for the XGBoost model.
"""

import pandas as pd
import numpy as np
import yaml
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple, List, Optional
import joblib
from scipy.sparse import csr_matrix
import implicit
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


class ALSTrainer:
    """ALS Matrix Factorization trainer for traffic prediction"""
    
    def __init__(self, config_path: str = 'config.yaml'):
        """
        Initialize ALS trainer
        
        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.als_config = self.config['models']['als']
        self.model_dir = Path(self.config['paths']['models'])
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Initialized ALS trainer")
    
    def prepare_feature_matrix(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[str], pd.DataFrame]:
        """
        Prepare feature matrix for ALS factorization
        
        Args:
            df: Processed training data
            
        Returns:
            Tuple of (feature_matrix, feature_names, index_mapping)
        """
        logger.info("Preparing feature matrix for ALS...")
        
        # Select features for the matrix
        feature_cols = []
        
        # Weather features
        weather_cols = [col for col in df.columns if col.startswith('weather_')]
        feature_cols.extend(weather_cols)
        
        # Event features
        event_cols = [col for col in df.columns if col.startswith('event_')]
        feature_cols.extend(event_cols)
        
        # Transit features
        transit_cols = [col for col in df.columns if col.startswith('transit_')]
        feature_cols.extend(transit_cols)
        
        # Temporal features (cyclical)
        temporal_cols = ['hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'month_sin', 'month_cos']
        temporal_cols = [col for col in temporal_cols if col in df.columns]
        feature_cols.extend(temporal_cols)
        
        # Spatial features
        spatial_cols = ['road_capacity', 'num_lanes', 'road_length_m'] + \
                      [col for col in df.columns if col.startswith('road_type_')]
        spatial_cols = [col for col in spatial_cols if col in df.columns]
        feature_cols.extend(spatial_cols)
        
        # Historical traffic features (selected lag and rolling features)
        historical_cols = []
        for col in df.columns:
            if ('lag_1' in col or 'lag_2' in col or 'rolling_mean_4' in col) and \
               any(var in col for var in ['speed', 'congestion', 'volume']):
                historical_cols.append(col)
        feature_cols.extend(historical_cols)
        
        # Demographic features
        demo_cols = ['population_density', 'commercial_density']
        demo_cols = [col for col in demo_cols if col in df.columns]
        feature_cols.extend(demo_cols)
        
        logger.info(f"Selected {len(feature_cols)} features for ALS matrix")
        
        # Create feature matrix
        feature_matrix = df[feature_cols].fillna(0).values
        
        # Standardize features
        scaler = StandardScaler()
        feature_matrix = scaler.fit_transform(feature_matrix)
        
        # Create index mapping for (segment_id, time_bucket) pairs
        df_index = df[['segment_id', 'time_bucket']].copy()
        df_index['matrix_row'] = range(len(df_index))
        
        # Save scaler for later use
        joblib.dump(scaler, self.model_dir / 'als_feature_scaler.pkl')
        
        logger.info(f"Feature matrix shape: {feature_matrix.shape}")
        return feature_matrix, feature_cols, df_index
    
    def create_interaction_matrix(self, feature_matrix: np.ndarray, 
                                df_index: pd.DataFrame) -> csr_matrix:
        """
        Create sparse interaction matrix for ALS
        
        Args:
            feature_matrix: Standardized feature matrix
            df_index: Index mapping DataFrame
            
        Returns:
            Sparse interaction matrix
        """
        logger.info("Creating interaction matrix for ALS...")
        
        # For ALS, we need to create a user-item interaction matrix
        # We'll treat each (segment_id, time_bucket) as a "user"
        # and each feature dimension as an "item"
        
        n_observations, n_features = feature_matrix.shape
        
        # Create interactions based on feature values
        # Higher feature values = stronger interactions
        
        # Apply sigmoid transformation to create interaction strengths
        interaction_strengths = 1 / (1 + np.exp(-feature_matrix))
        
        # Convert to binary interactions for ALS (confidence weighting)
        # Use a threshold to determine significant interactions
        threshold = 0.6
        binary_interactions = (interaction_strengths > threshold).astype(float)
        
        # Add confidence weights (higher for stronger original values)
        confidence_weights = 1 + interaction_strengths * 10  # Scale confidence
        interactions_weighted = binary_interactions * confidence_weights
        
        # Convert to sparse matrix
        sparse_matrix = csr_matrix(interactions_weighted)
        
        logger.info(f"Interaction matrix shape: {sparse_matrix.shape}")
        logger.info(f"Matrix density: {sparse_matrix.nnz / (sparse_matrix.shape[0] * sparse_matrix.shape[1]):.4f}")
        
        return sparse_matrix
    
    def train_als_model(self, interaction_matrix: csr_matrix) -> implicit.als.AlternatingLeastSquares:
        """
        Train ALS model
        
        Args:
            interaction_matrix: Sparse interaction matrix
            
        Returns:
            Trained ALS model
        """
        logger.info("Training ALS model...")
        
        # Initialize ALS model
        model = implicit.als.AlternatingLeastSquares(
            factors=self.als_config['factors'],
            regularization=self.als_config['regularization'],
            iterations=self.als_config['iterations'],
            alpha=self.als_config['alpha'],
            random_state=self.als_config['random_state']
        )
        
        # Train model
        model.fit(interaction_matrix)
        
        logger.info("ALS model training completed")
        return model
    
    def extract_user_factors(self, model: implicit.als.AlternatingLeastSquares,
                           df_index: pd.DataFrame) -> pd.DataFrame:
        """
        Extract user factors (latent features) from trained model
        
        Args:
            model: Trained ALS model
            df_index: Index mapping DataFrame
            
        Returns:
            DataFrame with ALS factors for each segment-time pair
        """
        logger.info("Extracting ALS factors...")
        
        # Get user factors (one vector per observation)
        user_factors = model.user_factors
        
        # Create DataFrame with factors
        factor_cols = [f'als_factor_{i}' for i in range(user_factors.shape[1])]
        factors_df = pd.DataFrame(user_factors, columns=factor_cols)
        
        # Add segment and time information
        factors_df['segment_id'] = df_index['segment_id'].values
        factors_df['time_bucket'] = df_index['time_bucket'].values
        
        logger.info(f"Extracted {user_factors.shape[1]} ALS factors for {len(factors_df)} observations")
        return factors_df
    
    def validate_als_model(self, model: implicit.als.AlternatingLeastSquares,
                         interaction_matrix: csr_matrix, 
                         test_ratio: float = 0.2) -> Dict[str, float]:
        """
        Validate ALS model using reconstruction error
        
        Args:
            model: Trained ALS model
            interaction_matrix: Original interaction matrix
            test_ratio: Ratio of interactions to hold out for testing
            
        Returns:
            Dictionary of validation metrics
        """
        logger.info("Validating ALS model...")
        
        # Create train/test split for validation
        n_observations = interaction_matrix.shape[0]
        test_size = int(n_observations * test_ratio)
        
        # Random indices for test set
        np.random.seed(42)
        test_indices = np.random.choice(n_observations, test_size, replace=False)
        train_indices = np.setdiff1d(np.arange(n_observations), test_indices)
        
        # Create train matrix (mask out test interactions)
        train_matrix = interaction_matrix.copy()
        train_matrix[test_indices] = 0
        train_matrix.eliminate_zeros()
        
        # Retrain model on train matrix
        val_model = implicit.als.AlternatingLeastSquares(
            factors=self.als_config['factors'],
            regularization=self.als_config['regularization'],
            iterations=self.als_config['iterations'],
            alpha=self.als_config['alpha'],
            random_state=self.als_config['random_state']
        )
        val_model.fit(train_matrix)
        
        # Reconstruct full matrix
        reconstructed = val_model.user_factors @ val_model.item_factors.T
        
        # Calculate reconstruction error on test set
        test_matrix = interaction_matrix[test_indices]
        test_reconstructed = reconstructed[test_indices]
        
        # Calculate metrics
        mse = np.mean((test_matrix.toarray() - test_reconstructed) ** 2)
        mae = np.mean(np.abs(test_matrix.toarray() - test_reconstructed))
        
        # Calculate explained variance
        var_original = np.var(test_matrix.toarray())
        var_residual = np.var(test_matrix.toarray() - test_reconstructed)
        explained_variance = 1 - (var_residual / var_original) if var_original > 0 else 0
        
        metrics = {
            'reconstruction_mse': mse,
            'reconstruction_mae': mae,
            'explained_variance': explained_variance,
            'n_factors': val_model.factors,
            'n_test_observations': test_size
        }
        
        logger.info(f"ALS validation metrics: {metrics}")
        return metrics
    
    def save_als_artifacts(self, model: implicit.als.AlternatingLeastSquares,
                         factors_df: pd.DataFrame, feature_names: List[str],
                         validation_metrics: Dict[str, float]) -> None:
        """
        Save ALS model and artifacts
        
        Args:
            model: Trained ALS model
            factors_df: DataFrame with extracted factors
            feature_names: List of feature names used
            validation_metrics: Validation metrics
        """
        logger.info("Saving ALS artifacts...")
        
        # Save trained model
        model_path = self.model_dir / 'als_model.pkl'
        joblib.dump(model, model_path)
        
        # Save factors DataFrame
        factors_path = self.model_dir / 'als_factors.parquet'
        factors_df.to_parquet(factors_path, index=False)
        
        # Save feature names
        with open(self.model_dir / 'als_feature_names.txt', 'w') as f:
            for name in feature_names:
                f.write(f"{name}\n")
        
        # Save metadata
        metadata = {
            'model_type': 'ALS',
            'training_timestamp': datetime.now().isoformat(),
            'model_config': self.als_config,
            'n_factors': self.als_config['factors'],
            'n_features': len(feature_names),
            'n_observations': len(factors_df),
            'validation_metrics': validation_metrics,
            'feature_names': feature_names
        }
        
        import json
        with open(self.model_dir / 'als_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        logger.info(f"Saved ALS artifacts to {self.model_dir}")
        logger.info(f"Model file: {model_path}")
        logger.info(f"Factors file: {factors_path}")
    
    def train_and_save(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """
        Complete ALS training pipeline
        
        Args:
            train_df: Training data
            
        Returns:
            DataFrame with ALS factors
        """
        logger.info("Starting ALS training pipeline...")
        
        try:
            # Prepare feature matrix
            feature_matrix, feature_names, df_index = self.prepare_feature_matrix(train_df)
            
            # Create interaction matrix
            interaction_matrix = self.create_interaction_matrix(feature_matrix, df_index)
            
            # Train ALS model
            model = self.train_als_model(interaction_matrix)
            
            # Extract factors
            factors_df = self.extract_user_factors(model, df_index)
            
            # Validate model
            validation_metrics = self.validate_als_model(model, interaction_matrix)
            
            # Save artifacts
            self.save_als_artifacts(model, factors_df, feature_names, validation_metrics)
            
            logger.info("ALS training pipeline completed successfully!")
            return factors_df
            
        except Exception as e:
            logger.error(f"ALS training failed: {e}")
            raise


def load_als_artifacts(models_dir: str = 'models') -> Tuple[object, pd.DataFrame, List[str]]:
    """
    Load saved ALS artifacts for inference
    
    Args:
        models_dir: Directory containing saved models
        
    Returns:
        Tuple of (model, factors_df, feature_names)
    """
    models_path = Path(models_dir)
    
    # Load model
    model = joblib.load(models_path / 'als_model.pkl')
    
    # Load factors
    factors_df = pd.read_parquet(models_path / 'als_factors.parquet')
    
    # Load feature names
    with open(models_path / 'als_feature_names.txt', 'r') as f:
        feature_names = [line.strip() for line in f]
    
    return model, factors_df, feature_names


def generate_als_factors_for_new_data(new_df: pd.DataFrame, models_dir: str = 'models') -> pd.DataFrame:
    """
    Generate ALS factors for new data using trained model
    
    Args:
        new_df: New data to generate factors for
        models_dir: Directory containing saved models
        
    Returns:
        DataFrame with ALS factors for new data
    """
    model, _, feature_names = load_als_artifacts(models_dir)
    
    # Load scaler
    scaler = joblib.load(Path(models_dir) / 'als_feature_scaler.pkl')
    
    # Prepare feature matrix for new data
    trainer = ALSTrainer()
    feature_matrix, _, df_index = trainer.prepare_feature_matrix(new_df)
    
    # Apply same scaling
    feature_matrix_scaled = scaler.transform(feature_matrix)
    
    # Create interaction matrix
    interaction_matrix = trainer.create_interaction_matrix(feature_matrix_scaled, df_index)
    
    # Generate factors using transform (for new users)
    # Note: implicit library doesn't have direct transform, so we approximate
    # by fitting on combined data or using the learned item factors
    
    # For simplicity, we'll create factors by matrix multiplication
    # This is an approximation - in production, you might retrain periodically
    item_factors = model.item_factors
    user_features = interaction_matrix.toarray()
    
    # Simple approximation: weighted average of item factors
    new_factors = []
    for i in range(len(user_features)):
        weights = user_features[i] / (user_features[i].sum() + 1e-8)
        factor_vector = np.average(item_factors, axis=0, weights=weights)
        new_factors.append(factor_vector)
    
    new_factors = np.array(new_factors)
    
    # Create factors DataFrame
    factor_cols = [f'als_factor_{i}' for i in range(new_factors.shape[1])]
    factors_df = pd.DataFrame(new_factors, columns=factor_cols)
    factors_df['segment_id'] = df_index['segment_id'].values
    factors_df['time_bucket'] = df_index['time_bucket'].values
    
    return factors_df


def main():
    """Main function for ALS training"""
    # Load processed training data
    train_df = pd.read_parquet('data/processed/train_features.parquet')
    
    # Initialize and run ALS trainer
    trainer = ALSTrainer()
    factors_df = trainer.train_and_save(train_df)
    
    print(f"ALS training completed. Generated {factors_df.shape[1]-2} factors for {len(factors_df)} observations.")


if __name__ == "__main__":
    main()
