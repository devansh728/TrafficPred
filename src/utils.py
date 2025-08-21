"""
Utility functions for the Urban Traffic Prediction System

This module contains helper functions for:
- Geospatial operations
- Date/time handling
- Model evaluation metrics
- Data transformations
"""

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from datetime import datetime, timedelta
import holidays
import pytz
from typing import List, Tuple, Dict, Any, Optional
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import logging

logger = logging.getLogger(__name__)


class GeoUtils:
    """Geospatial utility functions"""
    
    @staticmethod
    def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """
        Calculate haversine distance between two points in kilometers
        
        Args:
            lat1, lon1: Latitude and longitude of first point
            lat2, lon2: Latitude and longitude of second point
            
        Returns:
            Distance in kilometers
        """
        # Convert to radians
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        
        # Haversine formula
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        
        # Earth radius in kilometers
        r = 6371
        return r * c
    
    @staticmethod
    def calculate_bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """
        Calculate bearing between two points in degrees
        
        Returns:
            Bearing in degrees (0-360)
        """
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        
        dlon = lon2 - lon1
        y = np.sin(dlon) * np.cos(lat2)
        x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
        
        bearing = np.arctan2(y, x)
        bearing = np.degrees(bearing)
        bearing = (bearing + 360) % 360
        
        return bearing
    
    @staticmethod
    def find_nearby_points(df: pd.DataFrame, center_lat: float, center_lon: float, 
                          radius_km: float) -> pd.DataFrame:
        """
        Find points within radius of center point
        
        Args:
            df: DataFrame with 'lat' and 'lon' columns
            center_lat, center_lon: Center point coordinates
            radius_km: Search radius in kilometers
            
        Returns:
            Filtered DataFrame with points within radius
        """
        distances = df.apply(
            lambda row: GeoUtils.haversine_distance(
                center_lat, center_lon, row['lat'], row['lon']
            ), axis=1
        )
        return df[distances <= radius_km].copy()
    
    @staticmethod
    def create_spatial_grid(bounds: Dict[str, float], grid_size_km: float) -> List[Tuple[float, float]]:
        """
        Create a spatial grid of points
        
        Args:
            bounds: Dict with 'north', 'south', 'east', 'west' keys
            grid_size_km: Grid cell size in kilometers
            
        Returns:
            List of (lat, lon) tuples
        """
        # Approximate conversion: 1 degree ≈ 111 km
        lat_step = grid_size_km / 111.0
        lon_step = grid_size_km / (111.0 * np.cos(np.radians((bounds['north'] + bounds['south']) / 2)))
        
        grid_points = []
        lat = bounds['south']
        while lat <= bounds['north']:
            lon = bounds['west']
            while lon <= bounds['east']:
                grid_points.append((lat, lon))
                lon += lon_step
            lat += lat_step
            
        return grid_points
    
    @staticmethod
    def assign_cluster_ids(df: pd.DataFrame, n_clusters: int = 10) -> pd.DataFrame:
        """
        Assign spatial cluster IDs to points using K-means
        
        Args:
            df: DataFrame with 'lat' and 'lon' columns
            n_clusters: Number of clusters
            
        Returns:
            DataFrame with added 'cluster_id' column
        """
        from sklearn.cluster import KMeans
        
        if len(df) < n_clusters:
            df['cluster_id'] = range(len(df))
            return df
        
        coordinates = df[['lat', 'lon']].values
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        df['cluster_id'] = kmeans.fit_predict(coordinates)
        
        return df


class DateTimeUtils:
    """Date and time utility functions"""
    
    @staticmethod
    def get_timezone(timezone_str: str = 'US/Eastern') -> pytz.timezone:
        """Get timezone object"""
        return pytz.timezone(timezone_str)
    
    @staticmethod
    def add_temporal_features(df: pd.DataFrame, timestamp_col: str = 'timestamp',
                            timezone_str: str = 'US/Eastern') -> pd.DataFrame:
        """
        Add temporal features to DataFrame
        
        Args:
            df: DataFrame with timestamp column
            timestamp_col: Name of timestamp column
            timezone_str: Target timezone
            
        Returns:
            DataFrame with added temporal features
        """
        df = df.copy()
        
        # Ensure datetime and convert to timezone
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        tz = DateTimeUtils.get_timezone(timezone_str)
        
        if df[timestamp_col].dt.tz is None:
            df[timestamp_col] = df[timestamp_col].dt.tz_localize('UTC')
        
        local_time = df[timestamp_col].dt.tz_convert(tz)
        
        # Extract temporal features
        df['hour'] = local_time.dt.hour
        df['day_of_week'] = local_time.dt.dayofweek  # Monday=0
        df['month'] = local_time.dt.month
        df['day_of_year'] = local_time.dt.dayofyear
        df['week_of_year'] = local_time.dt.isocalendar().week
        
        # Binary features
        df['is_weekend'] = df['day_of_week'].isin([5, 6])
        df['is_holiday'] = local_time.dt.date.apply(
            lambda x: x in holidays.US(years=x.year)
        )
        
        # Rush hour indicators
        df['is_morning_rush'] = df['hour'].between(7, 9)
        df['is_evening_rush'] = df['hour'].between(17, 19)
        df['is_rush_hour'] = df['is_morning_rush'] | df['is_evening_rush']
        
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
        
        return df
    
    @staticmethod
    def create_time_buckets(df: pd.DataFrame, timestamp_col: str = 'timestamp',
                          bucket_minutes: int = 15) -> pd.DataFrame:
        """
        Create time buckets by rounding timestamps
        
        Args:
            df: DataFrame with timestamp column
            timestamp_col: Name of timestamp column
            bucket_minutes: Bucket size in minutes
            
        Returns:
            DataFrame with 'time_bucket' column
        """
        df = df.copy()
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        
        # Round to nearest bucket
        df['time_bucket'] = df[timestamp_col].dt.floor(f'{bucket_minutes}min')
        
        return df
    
    @staticmethod
    def get_time_splits(df: pd.DataFrame, timestamp_col: str = 'timestamp',
                       train_days: int = 30, test_days: int = 7) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Create temporal train/test split
        
        Args:
            df: DataFrame with timestamp column
            timestamp_col: Name of timestamp column
            train_days: Number of days for training
            test_days: Number of days for testing
            
        Returns:
            Tuple of (train_df, test_df)
        """
        df = df.copy().sort_values(timestamp_col)
        
        max_time = df[timestamp_col].max()
        test_start = max_time - timedelta(days=test_days)
        train_start = test_start - timedelta(days=train_days)
        
        train_df = df[
            (df[timestamp_col] >= train_start) & 
            (df[timestamp_col] < test_start)
        ].copy()
        
        test_df = df[df[timestamp_col] >= test_start].copy()
        
        return train_df, test_df


class FeatureUtils:
    """Feature engineering utility functions"""
    
    @staticmethod
    def create_lag_features(df: pd.DataFrame, value_col: str, group_col: str,
                          lag_periods: List[int], sort_col: str = 'timestamp') -> pd.DataFrame:
        """
        Create lag features for time series data
        
        Args:
            df: DataFrame
            value_col: Column to create lags for
            group_col: Column to group by (e.g., segment_id)
            lag_periods: List of lag periods
            sort_col: Column to sort by
            
        Returns:
            DataFrame with lag features
        """
        df = df.copy().sort_values([group_col, sort_col])
        
        for lag in lag_periods:
            df[f'{value_col}_lag_{lag}'] = df.groupby(group_col)[value_col].shift(lag)
        
        return df
    
    @staticmethod
    def create_rolling_features(df: pd.DataFrame, value_col: str, group_col: str,
                              windows: List[int], sort_col: str = 'timestamp') -> pd.DataFrame:
        """
        Create rolling window features
        
        Args:
            df: DataFrame
            value_col: Column to create rolling features for
            group_col: Column to group by
            windows: List of window sizes
            sort_col: Column to sort by
            
        Returns:
            DataFrame with rolling features
        """
        df = df.copy().sort_values([group_col, sort_col])
        
        for window in windows:
            rolling = df.groupby(group_col)[value_col].rolling(window, min_periods=1)
            df[f'{value_col}_rolling_mean_{window}'] = rolling.mean().values
            df[f'{value_col}_rolling_std_{window}'] = rolling.std().values
            df[f'{value_col}_rolling_min_{window}'] = rolling.min().values
            df[f'{value_col}_rolling_max_{window}'] = rolling.max().values
        
        return df
    
    @staticmethod
    def winsorize_outliers(df: pd.DataFrame, columns: List[str], 
                          percentiles: Tuple[float, float] = (1, 99)) -> pd.DataFrame:
        """
        Winsorize outliers by clipping to percentiles
        
        Args:
            df: DataFrame
            columns: Columns to winsorize
            percentiles: Lower and upper percentiles for clipping
            
        Returns:
            DataFrame with winsorized columns
        """
        df = df.copy()
        
        for col in columns:
            if col in df.columns:
                lower = np.percentile(df[col].dropna(), percentiles[0])
                upper = np.percentile(df[col].dropna(), percentiles[1])
                df[col] = np.clip(df[col], lower, upper)
        
        return df
    
    @staticmethod
    def encode_categorical(df: pd.DataFrame, column: str, method: str = 'onehot') -> pd.DataFrame:
        """
        Encode categorical variables
        
        Args:
            df: DataFrame
            column: Column to encode
            method: Encoding method ('onehot', 'label', or 'target')
            
        Returns:
            DataFrame with encoded features
        """
        df = df.copy()
        
        if method == 'onehot':
            dummies = pd.get_dummies(df[column], prefix=column, dummy_na=True)
            df = pd.concat([df, dummies], axis=1)
            df = df.drop(columns=[column])
        elif method == 'label':
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            df[f'{column}_encoded'] = le.fit_transform(df[column].fillna('missing'))
        
        return df


class ModelUtils:
    """Model utility functions"""
    
    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate regression metrics
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of metrics
        """
        # Remove any NaN values
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true_clean = y_true[mask]
        y_pred_clean = y_pred[mask]
        
        if len(y_true_clean) == 0:
            return {'mae': np.nan, 'rmse': np.nan, 'mape': np.nan, 'r2': np.nan}
        
        mae = mean_absolute_error(y_true_clean, y_pred_clean)
        rmse = np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_true_clean - y_pred_clean) / (y_true_clean + 1e-8))) * 100
        
        r2 = r2_score(y_true_clean, y_pred_clean)
        
        return {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'r2': r2,
            'n_samples': len(y_true_clean)
        }
    
    @staticmethod
    def create_cv_folds(df: pd.DataFrame, timestamp_col: str = 'timestamp',
                       method: str = 'expanding_window', n_splits: int = 5,
                       test_size_days: int = 7) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Create cross-validation folds for time series
        
        Args:
            df: DataFrame with timestamp column
            timestamp_col: Name of timestamp column
            method: CV method ('expanding_window' or 'rolling_window')
            n_splits: Number of splits
            test_size_days: Size of test set in days
            
        Returns:
            List of (train_indices, test_indices) tuples
        """
        df = df.copy().sort_values(timestamp_col).reset_index(drop=True)
        
        min_time = df[timestamp_col].min()
        max_time = df[timestamp_col].max()
        total_days = (max_time - min_time).days
        
        folds = []
        
        for i in range(n_splits):
            test_end = max_time - timedelta(days=i * test_size_days)
            test_start = test_end - timedelta(days=test_size_days)
            
            if method == 'expanding_window':
                train_start = min_time
            else:  # rolling_window
                train_days = min(30, total_days - (i + 1) * test_size_days)
                train_start = test_start - timedelta(days=train_days)
            
            train_indices = df[
                (df[timestamp_col] >= train_start) &
                (df[timestamp_col] < test_start)
            ].index.values
            
            test_indices = df[
                (df[timestamp_col] >= test_start) &
                (df[timestamp_col] <= test_end)
            ].index.values
            
            if len(train_indices) > 0 and len(test_indices) > 0:
                folds.append((train_indices, test_indices))
        
        return folds
    
    @staticmethod
    def save_model_metadata(model_name: str, config: Dict, metrics: Dict,
                          model_path: str, timestamp: datetime) -> None:
        """
        Save model metadata
        
        Args:
            model_name: Name of the model
            config: Model configuration
            metrics: Training metrics
            model_path: Path where model is saved
            timestamp: Training timestamp
        """
        import json
        from pathlib import Path
        
        metadata = {
            'model_name': model_name,
            'training_timestamp': timestamp.isoformat(),
            'model_path': model_path,
            'config': config,
            'metrics': metrics,
            'version': config.get('project', {}).get('version', '1.0.0')
        }
        
        metadata_path = Path(model_path).parent / f'{model_name}_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        logger.info(f"Saved model metadata to {metadata_path}")


class DataQuality:
    """Data quality assessment utilities"""
    
    @staticmethod
    def assess_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Comprehensive data quality assessment
        
        Args:
            df: DataFrame to assess
            
        Returns:
            Dictionary with quality metrics
        """
        quality_report = {
            'n_rows': len(df),
            'n_columns': len(df.columns),
            'missing_data': {},
            'duplicates': {},
            'data_types': {},
            'value_ranges': {}
        }
        
        # Missing data analysis
        for col in df.columns:
            missing_count = df[col].isnull().sum()
            quality_report['missing_data'][col] = {
                'count': missing_count,
                'percentage': (missing_count / len(df)) * 100
            }
        
        # Duplicate analysis
        quality_report['duplicates']['total_duplicates'] = df.duplicated().sum()
        quality_report['duplicates']['duplicate_percentage'] = (df.duplicated().sum() / len(df)) * 100
        
        # Data types
        for col in df.columns:
            quality_report['data_types'][col] = str(df[col].dtype)
        
        # Value ranges for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if not df[col].empty:
                quality_report['value_ranges'][col] = {
                    'min': df[col].min(),
                    'max': df[col].max(),
                    'mean': df[col].mean(),
                    'std': df[col].std()
                }
        
        return quality_report
    
    @staticmethod
    def detect_anomalies(df: pd.DataFrame, column: str, method: str = 'iqr') -> pd.Series:
        """
        Detect anomalies in a column
        
        Args:
            df: DataFrame
            column: Column to analyze
            method: Detection method ('iqr' or 'zscore')
            
        Returns:
            Boolean series indicating anomalies
        """
        if method == 'iqr':
            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            return (df[column] < lower_bound) | (df[column] > upper_bound)
        
        elif method == 'zscore':
            z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
            return z_scores > 3
        
        return pd.Series([False] * len(df), index=df.index)


def setup_logging(log_file: str = 'logs/traffic_ml.log', level: str = 'INFO') -> None:
    """
    Setup logging configuration
    
    Args:
        log_file: Path to log file
        level: Logging level
    """
    from pathlib import Path
    
    # Create logs directory if it doesn't exist
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
