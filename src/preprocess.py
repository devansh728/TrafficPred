"""
Data Preprocessing Module for Urban Traffic Prediction System

This module handles:
- Loading raw data from Parquet files
- Cleaning and validating data
- Feature engineering (temporal, spatial, lag, rolling)
- Creating target variables
- Saving processed data for training

Key Features:
- Deterministic preprocessing pipeline
- Missing data imputation with documented strategies
- Outlier detection and handling
- Comprehensive feature engineering
- Data validation and quality checks
"""

import pandas as pd
import numpy as np
import yaml
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings

from utils import (
    DateTimeUtils, GeoUtils, FeatureUtils, 
    DataQuality, setup_logging
)

warnings.filterwarnings('ignore', category=FutureWarning)
logger = logging.getLogger(__name__)


class TrafficDataPreprocessor:
    """Main preprocessing class for traffic prediction data"""
    
    def __init__(self, config_path: str = 'config.yaml'):
        """
        Initialize preprocessor with configuration
        
        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.time_bucket_minutes = self.config['preprocessing']['time_bucket_minutes']
        self.missing_data_config = self.config['preprocessing']['missing_data']
        self.outlier_config = self.config['preprocessing']['outlier_handling']
        self.feature_config = self.config['preprocessing']['feature_engineering']
        
        # Setup logging
        setup_logging(
            self.config['logging']['file'],
            self.config['logging']['level']
        )
        
        logger.info("Initialized TrafficDataPreprocessor")
    
    def load_raw_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load all raw data files
        
        Returns:
            Tuple of (traffic_df, weather_df, events_df, transit_df)
        """
        raw_data_path = Path(self.config['paths']['raw_data'])
        
        logger.info("Loading raw data files...")
        
        # Load traffic data
        traffic_df = pd.read_parquet(raw_data_path / 'traffic.parquet')
        logger.info(f"Loaded {len(traffic_df)} traffic records")
        
        # Load weather data
        weather_df = pd.read_parquet(raw_data_path / 'weather.parquet')
        logger.info(f"Loaded {len(weather_df)} weather records")
        
        # Load events data
        events_df = pd.read_parquet(raw_data_path / 'events.parquet')
        logger.info(f"Loaded {len(events_df)} events records")
        
        # Load transit data
        transit_df = pd.read_parquet(raw_data_path / 'transit.parquet')
        logger.info(f"Loaded {len(transit_df)} transit records")
        
        return traffic_df, weather_df, events_df, transit_df
    
    def clean_timestamps(self, df: pd.DataFrame, timestamp_col: str = 'timestamp') -> pd.DataFrame:
        """
        Clean and standardize timestamps
        
        Args:
            df: DataFrame with timestamp column
            timestamp_col: Name of timestamp column
            
        Returns:
            DataFrame with cleaned timestamps
        """
        df = df.copy()
        
        # Convert to datetime
        df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True)
        
        # Remove any invalid timestamps
        df = df.dropna(subset=[timestamp_col])
        
        # Remove future timestamps (data quality issue)
        now = datetime.utcnow()
        df = df[df[timestamp_col] <= now]
        
        logger.info(f"Cleaned timestamps for {len(df)} records")
        return df
    
    def create_time_buckets(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create time buckets for aggregation
        
        Args:
            df: DataFrame with timestamp column
            
        Returns:
            DataFrame with time_bucket column
        """
        df = DateTimeUtils.create_time_buckets(
            df, 'timestamp', self.time_bucket_minutes
        )
        logger.info(f"Created time buckets with {self.time_bucket_minutes}-minute intervals")
        return df
    
    def aggregate_traffic_data(self, traffic_df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate traffic data by segment and time bucket
        
        Args:
            traffic_df: Raw traffic DataFrame
            
        Returns:
            Aggregated traffic DataFrame
        """
        logger.info("Aggregating traffic data by segment and time bucket...")
        
        # Create time buckets
        traffic_df = self.create_time_buckets(traffic_df)
        
        # Define aggregation functions
        agg_funcs = {
            'lat': 'first',
            'lon': 'first',
            'speed': 'mean',
            'free_flow_speed': 'first',
            'volume': 'sum',
            'occupancy': 'mean',
            'travel_time': 'mean'
        }
        
        # Aggregate by segment and time bucket
        aggregated = traffic_df.groupby(['segment_id', 'time_bucket']).agg(agg_funcs).reset_index()
        
        # Calculate congestion score
        aggregated['congestion_score'] = 1.0 - (aggregated['speed'] / aggregated['free_flow_speed'])
        aggregated['congestion_score'] = np.clip(aggregated['congestion_score'], 0, 1)
        
        # Calculate travel time ratio
        expected_travel_time = 1000 / (aggregated['free_flow_speed'] / 3.6)  # seconds for 1km
        aggregated['travel_time_ratio'] = aggregated['travel_time'] / expected_travel_time
        
        logger.info(f"Aggregated to {len(aggregated)} segment-time records")
        return aggregated
    
    def handle_missing_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing data according to configuration
        
        Args:
            df: DataFrame to process
            
        Returns:
            DataFrame with imputed missing values
        """
        logger.info("Handling missing data...")
        df = df.copy()
        
        # Forward fill within segments (limited to configured minutes)
        if self.missing_data_config['forward_fill_limit_minutes'] > 0:
            limit_periods = int(
                self.missing_data_config['forward_fill_limit_minutes'] / self.time_bucket_minutes
            )
            
            # Sort by segment and time
            df = df.sort_values(['segment_id', 'time_bucket'])
            
            # Forward fill speed and volume within each segment
            for col in ['speed', 'volume', 'occupancy']:
                if col in df.columns:
                    df[col] = df.groupby('segment_id')[col].fillna(method='ffill', limit=limit_periods)
        
        # Use segment median as fallback
        if self.missing_data_config['use_segment_median']:
            for col in ['speed', 'volume', 'occupancy']:
                if col in df.columns:
                    segment_medians = df.groupby('segment_id')[col].median()
                    df[col] = df.apply(
                        lambda row: segment_medians[row['segment_id']] 
                        if pd.isna(row[col]) else row[col], axis=1
                    )
        
        # Fill remaining missing values with global medians
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().any():
                df[col] = df[col].fillna(df[col].median())
        
        logger.info("Completed missing data imputation")
        return df
    
    def handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle outliers using winsorization and range clipping
        
        Args:
            df: DataFrame to process
            
        Returns:
            DataFrame with outliers handled
        """
        logger.info("Handling outliers...")
        df = df.copy()
        
        # Winsorize continuous variables
        winsorize_cols = ['speed', 'volume', 'occupancy', 'travel_time']
        percentiles = tuple(self.outlier_config['winsorize_percentiles'])
        
        df = FeatureUtils.winsorize_outliers(df, winsorize_cols, percentiles)
        
        # Apply speed range limits
        speed_range = self.outlier_config['speed_range']
        df['speed'] = np.clip(df['speed'], speed_range[0], speed_range[1])
        
        # Ensure logical consistency
        df['speed'] = np.minimum(df['speed'], df['free_flow_speed'])
        
        logger.info("Completed outlier handling")
        return df
    
    def add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add temporal features
        
        Args:
            df: DataFrame with time_bucket column
            
        Returns:
            DataFrame with temporal features
        """
        logger.info("Adding temporal features...")
        
        # Use time_bucket as the timestamp for feature extraction
        df = DateTimeUtils.add_temporal_features(df, 'time_bucket')
        
        # Add cyclical encoding for temporal features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        logger.info("Added temporal features")
        return df
    
    def add_spatial_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add spatial features
        
        Args:
            df: DataFrame with lat/lon columns
            
        Returns:
            DataFrame with spatial features
        """
        logger.info("Adding spatial features...")
        df = df.copy()
        
        # Assign cluster IDs for spatial grouping
        df = GeoUtils.assign_cluster_ids(df, n_clusters=20)
        
        # Add synthetic road characteristics (in production, get from OSM or road authority)
        np.random.seed(42)  # For reproducibility
        segment_features = {}
        
        for segment_id in df['segment_id'].unique():
            # Generate consistent features per segment
            hash_val = hash(segment_id) % 10000
            np.random.seed(hash_val)
            
            segment_features[segment_id] = {
                'road_capacity': np.random.choice([800, 1200, 1600, 2000, 2400], 
                                                p=[0.3, 0.3, 0.2, 0.15, 0.05]),
                'num_lanes': np.random.choice([1, 2, 3, 4], p=[0.3, 0.4, 0.2, 0.1]),
                'road_type': np.random.choice(['local', 'arterial', 'highway'], 
                                            p=[0.5, 0.3, 0.2]),
                'road_length_m': np.random.uniform(100, 800),
                'road_bearing': np.random.uniform(0, 360)
            }
        
        # Apply features to dataframe
        for feature in ['road_capacity', 'num_lanes', 'road_type', 'road_length_m', 'road_bearing']:
            df[feature] = df['segment_id'].map(lambda x: segment_features[x][feature])
        
        # Encode categorical road type
        df = FeatureUtils.encode_categorical(df, 'road_type', method='onehot')
        
        logger.info("Added spatial features")
        return df
    
    def merge_weather_data(self, traffic_df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
        """
        Merge weather data with traffic data
        
        Args:
            traffic_df: Traffic DataFrame
            weather_df: Weather DataFrame
            
        Returns:
            Merged DataFrame with weather features
        """
        logger.info("Merging weather data...")
        
        # Clean weather timestamps and create buckets
        weather_df = self.clean_timestamps(weather_df)
        weather_df = self.create_time_buckets(weather_df)
        
        # Aggregate weather by time bucket (take mean of all weather stations)
        weather_agg = weather_df.groupby('time_bucket').agg({
            'weather_temp': 'mean',
            'weather_precip': 'mean',
            'weather_wind': 'mean',
            'weather_condition_code': 'first',
            'weather_visibility': 'mean',
            'weather_humidity': 'mean'
        }).reset_index()
        
        # Create weather condition flags
        weather_agg['weather_is_rain'] = weather_agg['weather_condition_code'].between(200, 599)
        weather_agg['weather_is_snow'] = weather_agg['weather_condition_code'].between(600, 699)
        weather_agg['weather_is_clear'] = weather_agg['weather_condition_code'] == 800
        
        # Merge with traffic data
        merged = traffic_df.merge(weather_agg, on='time_bucket', how='left')
        
        # Forward fill weather data to handle missing time buckets
        weather_cols = [col for col in merged.columns if col.startswith('weather_')]
        merged[weather_cols] = merged[weather_cols].fillna(method='ffill')
        merged[weather_cols] = merged[weather_cols].fillna(method='bfill')
        
        logger.info(f"Merged weather data, resulting in {len(merged)} records")
        return merged
    
    def merge_events_data(self, traffic_df: pd.DataFrame, events_df: pd.DataFrame) -> pd.DataFrame:
        """
        Merge events data with traffic data
        
        Args:
            traffic_df: Traffic DataFrame with lat/lon columns
            events_df: Events DataFrame
            
        Returns:
            DataFrame with event features
        """
        logger.info("Merging events data...")
        
        # Clean events timestamps
        events_df = self.clean_timestamps(events_df)
        events_df = self.clean_timestamps(events_df, 'end_timestamp')
        
        # For each traffic record, find nearby events
        traffic_with_events = []
        
        for _, traffic_row in traffic_df.iterrows():
            # Find events that are active during this time bucket
            active_events = events_df[
                (events_df['timestamp'] <= traffic_row['time_bucket']) &
                (events_df['end_timestamp'] >= traffic_row['time_bucket'])
            ]
            
            # Calculate distances to all active events
            if len(active_events) > 0:
                distances = active_events.apply(
                    lambda event: GeoUtils.haversine_distance(
                        traffic_row['lat'], traffic_row['lon'],
                        event['lat'], event['lon']
                    ), axis=1
                )
                
                # Find events within different radii
                events_1km = active_events[distances <= 1.0]
                events_2km = active_events[distances <= 2.0]
                
                # Calculate event features
                event_features = {
                    'event_count_1km': len(events_1km),
                    'event_popularity_sum_1km': events_1km['event_popularity'].sum(),
                    'event_count_2km': len(events_2km),
                    'event_popularity_sum_2km': events_2km['event_popularity'].sum(),
                    'dist_to_nearest_event_m': distances.min() * 1000 if len(distances) > 0 else np.inf,
                    'major_event_nearby': (events_2km['expected_attendance'] > 5000).any()
                }
            else:
                event_features = {
                    'event_count_1km': 0,
                    'event_popularity_sum_1km': 0.0,
                    'event_count_2km': 0,
                    'event_popularity_sum_2km': 0.0,
                    'dist_to_nearest_event_m': np.inf,
                    'major_event_nearby': False
                }
            
            # Add to traffic row
            row_dict = traffic_row.to_dict()
            row_dict.update(event_features)
            traffic_with_events.append(row_dict)
        
        merged = pd.DataFrame(traffic_with_events)
        
        # Handle infinite distances
        merged['dist_to_nearest_event_m'] = merged['dist_to_nearest_event_m'].replace(
            np.inf, merged['dist_to_nearest_event_m'][merged['dist_to_nearest_event_m'] != np.inf].max()
        )
        
        logger.info(f"Merged events data, resulting in {len(merged)} records")
        return merged
    
    def merge_transit_data(self, traffic_df: pd.DataFrame, transit_df: pd.DataFrame) -> pd.DataFrame:
        """
        Merge transit data with traffic data
        
        Args:
            traffic_df: Traffic DataFrame
            transit_df: Transit DataFrame
            
        Returns:
            DataFrame with transit features
        """
        logger.info("Merging transit data...")
        
        # Clean transit timestamps and create buckets
        transit_df = self.clean_timestamps(transit_df)
        transit_df = self.create_time_buckets(transit_df)
        
        # Calculate average delay by time bucket and location
        transit_features = []
        
        for _, traffic_row in traffic_df.iterrows():
            # Find nearby transit stops (within 1km)
            nearby_transit = GeoUtils.find_nearby_points(
                transit_df, traffic_row['lat'], traffic_row['lon'], radius_km=1.0
            )
            
            # Filter to same time bucket
            time_transit = nearby_transit[
                nearby_transit['time_bucket'] == traffic_row['time_bucket']
            ]
            
            if len(time_transit) > 0:
                transit_features.append({
                    'transit_delay_avg_s': time_transit['delay_seconds'].mean(),
                    'transit_delay_max_s': time_transit['delay_seconds'].max(),
                    'transit_stops_1km': len(time_transit['stop_id'].unique()),
                    'transit_routes_1km': len(time_transit['route_id'].unique())
                })
            else:
                transit_features.append({
                    'transit_delay_avg_s': 0.0,
                    'transit_delay_max_s': 0.0,
                    'transit_stops_1km': 0,
                    'transit_routes_1km': 0
                })
        
        # Add transit features to traffic dataframe
        transit_features_df = pd.DataFrame(transit_features)
        merged = pd.concat([traffic_df.reset_index(drop=True), transit_features_df], axis=1)
        
        logger.info(f"Merged transit data, resulting in {len(merged)} records")
        return merged
    
    def add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add lag features for time series
        
        Args:
            df: DataFrame sorted by segment_id and time_bucket
            
        Returns:
            DataFrame with lag features
        """
        logger.info("Adding lag features...")
        
        # Sort data
        df = df.sort_values(['segment_id', 'time_bucket'])
        
        # Create lag features for key variables
        lag_periods = self.feature_config['lag_periods']
        
        for variable in ['speed', 'congestion_score', 'volume']:
            if variable in df.columns:
                df = FeatureUtils.create_lag_features(
                    df, variable, 'segment_id', lag_periods, 'time_bucket'
                )
        
        logger.info(f"Added lag features for {len(lag_periods)} periods")
        return df
    
    def add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add rolling window features
        
        Args:
            df: DataFrame sorted by segment_id and time_bucket
            
        Returns:
            DataFrame with rolling features
        """
        logger.info("Adding rolling features...")
        
        # Sort data
        df = df.sort_values(['segment_id', 'time_bucket'])
        
        # Create rolling features
        windows = self.feature_config['rolling_windows']
        
        for variable in ['speed', 'volume', 'congestion_score']:
            if variable in df.columns:
                df = FeatureUtils.create_rolling_features(
                    df, variable, 'segment_id', windows, 'time_bucket'
                )
        
        logger.info(f"Added rolling features for windows: {windows}")
        return df
    
    def create_demographic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create demographic proxy features
        
        Args:
            df: DataFrame with lat/lon columns
            
        Returns:
            DataFrame with demographic features
        """
        logger.info("Creating demographic features...")
        
        # Generate synthetic demographic features based on location
        # In production, these would come from census or other demographic data
        
        bounds = self.config['geography']['city_bounds']
        center_lat = (bounds['north'] + bounds['south']) / 2
        center_lon = (bounds['east'] + bounds['west']) / 2
        
        # Distance from city center (proxy for urban density)
        df['dist_from_center_km'] = df.apply(
            lambda row: GeoUtils.haversine_distance(
                center_lat, center_lon, row['lat'], row['lon']
            ), axis=1
        )
        
        # Population density proxy (higher near center, varies by direction)
        df['population_density'] = np.maximum(
            100, 5000 - 200 * df['dist_from_center_km'] + 
            np.random.normal(0, 500, len(df))
        )
        
        # Commercial density proxy
        df['commercial_density'] = np.maximum(
            10, 500 - 50 * df['dist_from_center_km'] + 
            np.random.normal(0, 100, len(df))
        )
        
        # Night activity index (entertainment, nightlife)
        df['night_activity_index'] = np.random.uniform(0.1, 1.0, len(df))
        
        logger.info("Added demographic features")
        return df
    
    def validate_processed_data(self, df: pd.DataFrame) -> bool:
        """
        Validate processed data quality
        
        Args:
            df: Processed DataFrame
            
        Returns:
            True if validation passes
        """
        logger.info("Validating processed data...")
        
        # Check for required columns
        required_cols = [
            'time_bucket', 'segment_id', 'lat', 'lon', 
            'congestion_score', 'speed', 'hour', 'day_of_week'
        ]
        
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            logger.error(f"Missing required columns: {missing_cols}")
            return False
        
        # Check data ranges
        if not (0 <= df['congestion_score'].min() and df['congestion_score'].max() <= 1):
            logger.error("Congestion score out of range [0, 1]")
            return False
        
        if not (0 <= df['hour'].min() and df['hour'].max() <= 23):
            logger.error("Hour out of range [0, 23]")
            return False
        
        # Check for excessive missing data
        missing_pct = (df.isnull().sum() / len(df)) * 100
        if missing_pct.max() > 50:
            logger.error(f"Excessive missing data: {missing_pct.max():.1f}%")
            return False
        
        # Check for duplicates
        duplicates = df.duplicated(subset=['segment_id', 'time_bucket']).sum()
        if duplicates > 0:
            logger.error(f"Found {duplicates} duplicate segment-time combinations")
            return False
        
        logger.info("Data validation passed")
        return True
    
    def create_train_test_split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Create temporal train/test split
        
        Args:
            df: Complete processed dataset
            
        Returns:
            Tuple of (train_df, test_df)
        """
        logger.info("Creating train/test split...")
        
        cv_config = self.config['cross_validation']
        train_days = cv_config['initial_train_days']
        test_days = cv_config['forecast_horizon_days']
        
        train_df, test_df = DateTimeUtils.get_time_splits(
            df, 'time_bucket', train_days, test_days
        )
        
        logger.info(f"Train set: {len(train_df)} records, Test set: {len(test_df)} records")
        return train_df, test_df
    
    def save_processed_data(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
        """
        Save processed data to Parquet files
        
        Args:
            train_df: Training data
            test_df: Test data
        """
        processed_dir = Path(self.config['paths']['processed_data'])
        processed_dir.mkdir(parents=True, exist_ok=True)
        
        # Save training and test data
        train_df.to_parquet(processed_dir / 'train_features.parquet', index=False)
        test_df.to_parquet(processed_dir / 'test_features.parquet', index=False)
        
        logger.info(f"Saved processed data to {processed_dir}")
        
        # Save feature list for reference
        feature_cols = [col for col in train_df.columns 
                       if col not in ['segment_id', 'time_bucket', 'congestion_score', 'travel_time_ratio']]
        
        with open(processed_dir / 'feature_columns.txt', 'w') as f:
            for col in sorted(feature_cols):
                f.write(f"{col}\n")
        
        logger.info(f"Saved {len(feature_cols)} feature columns to feature_columns.txt")
    
    def run_full_pipeline(self) -> None:
        """
        Run the complete preprocessing pipeline
        """
        logger.info("Starting full preprocessing pipeline...")
        
        try:
            # Load raw data
            traffic_df, weather_df, events_df, transit_df = self.load_raw_data()
            
            # Clean and aggregate traffic data
            traffic_df = self.clean_timestamps(traffic_df)
            traffic_df = self.aggregate_traffic_data(traffic_df)
            
            # Handle data quality issues
            traffic_df = self.handle_missing_data(traffic_df)
            traffic_df = self.handle_outliers(traffic_df)
            
            # Add temporal features
            traffic_df = self.add_temporal_features(traffic_df)
            
            # Add spatial features
            traffic_df = self.add_spatial_features(traffic_df)
            
            # Merge external data sources
            traffic_df = self.merge_weather_data(traffic_df, weather_df)
            traffic_df = self.merge_events_data(traffic_df, events_df)
            traffic_df = self.merge_transit_data(traffic_df, transit_df)
            
            # Add demographic features
            traffic_df = self.create_demographic_features(traffic_df)
            
            # Add time series features
            traffic_df = self.add_lag_features(traffic_df)
            traffic_df = self.add_rolling_features(traffic_df)
            
            # Final data validation
            if not self.validate_processed_data(traffic_df):
                raise ValueError("Data validation failed")
            
            # Create train/test split
            train_df, test_df = self.create_train_test_split(traffic_df)
            
            # Save processed data
            self.save_processed_data(train_df, test_df)
            
            # Generate data quality report
            quality_report = DataQuality.assess_data_quality(train_df)
            
            # Save quality report
            import json
            with open(Path(self.config['paths']['reports']) / 'data_quality_report.json', 'w') as f:
                json.dump(quality_report, f, indent=2, default=str)
            
            logger.info("Preprocessing pipeline completed successfully!")
            logger.info(f"Final dataset shape: {traffic_df.shape}")
            logger.info(f"Training set: {train_df.shape}")
            logger.info(f"Test set: {test_df.shape}")
            
        except Exception as e:
            logger.error(f"Preprocessing pipeline failed: {e}")
            raise


def main():
    """Main function to run preprocessing"""
    preprocessor = TrafficDataPreprocessor()
    preprocessor.run_full_pipeline()


if __name__ == "__main__":
    main()
