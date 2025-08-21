"""
Synthetic Data Generator for Testing

This module creates realistic synthetic traffic data for testing purposes.
It generates time series data with realistic patterns including:
- Rush hour congestion
- Weekend effects
- Weather influence
- Event impacts
- Seasonal patterns

Used for unit testing and CI/CD pipeline testing.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import random


class SyntheticTrafficDataGenerator:
    """Generate synthetic traffic data for testing"""
    
    def __init__(self, random_seed: int = 42):
        """
        Initialize generator
        
        Args:
            random_seed: Random seed for reproducibility
        """
        np.random.seed(random_seed)
        random.seed(random_seed)
        self.random_seed = random_seed
    
    def generate_road_segments(self, n_segments: int = 20) -> List[Dict]:
        """
        Generate synthetic road segments
        
        Args:
            n_segments: Number of segments to generate
            
        Returns:
            List of segment dictionaries
        """
        segments = []
        
        # NYC-like bounds
        lat_min, lat_max = 40.68, 40.82
        lon_min, lon_max = -74.05, -73.93
        
        for i in range(n_segments):
            segments.append({
                'segment_id': f'test_seg_{i:03d}',
                'lat': np.random.uniform(lat_min, lat_max),
                'lon': np.random.uniform(lon_min, lon_max),
                'free_flow_speed': np.random.uniform(30, 60),
                'road_type': np.random.choice(['highway', 'arterial', 'local'], p=[0.2, 0.3, 0.5]),
                'num_lanes': np.random.choice([1, 2, 3, 4], p=[0.3, 0.4, 0.2, 0.1]),
                'road_capacity': np.random.choice([800, 1200, 1600, 2000], p=[0.4, 0.3, 0.2, 0.1])
            })
        
        return segments
    
    def generate_time_series(self, start_date: str = '2024-01-01', 
                           end_date: str = '2024-01-07',
                           freq: str = '15min') -> pd.DatetimeIndex:
        """
        Generate time series index
        
        Args:
            start_date: Start date string
            end_date: End date string
            freq: Frequency string
            
        Returns:
            DatetimeIndex
        """
        return pd.date_range(start=start_date, end=end_date, freq=freq)
    
    def calculate_base_congestion(self, timestamp: datetime, segment: Dict) -> float:
        """
        Calculate base congestion level based on time patterns
        
        Args:
            timestamp: Timestamp
            segment: Segment information
            
        Returns:
            Base congestion score (0-1)
        """
        hour = timestamp.hour
        day_of_week = timestamp.weekday()
        
        # Base congestion by road type
        road_type_base = {
            'highway': 0.3,
            'arterial': 0.4,
            'local': 0.2
        }
        base_congestion = road_type_base.get(segment['road_type'], 0.3)
        
        # Rush hour effect
        if (7 <= hour <= 9) or (17 <= hour <= 19):
            rush_multiplier = 2.0
        elif (6 <= hour <= 10) or (16 <= hour <= 20):
            rush_multiplier = 1.5
        else:
            rush_multiplier = 0.8 if 22 <= hour or hour <= 6 else 1.0
        
        # Weekend effect (less congestion)
        if day_of_week >= 5:  # Weekend
            weekend_multiplier = 0.7
        else:
            weekend_multiplier = 1.0
        
        # Apply effects
        congestion = base_congestion * rush_multiplier * weekend_multiplier
        
        # Add some randomness
        congestion *= np.random.normal(1.0, 0.2)
        
        # Clip to valid range
        return np.clip(congestion, 0, 1)
    
    def generate_traffic_data(self, segments: List[Dict], 
                            time_series: pd.DatetimeIndex) -> pd.DataFrame:
        """
        Generate synthetic traffic data
        
        Args:
            segments: List of road segments
            time_series: Time series index
            
        Returns:
            Traffic DataFrame
        """
        data_rows = []
        
        for timestamp in time_series:
            for segment in segments:
                # Calculate base congestion
                congestion_score = self.calculate_base_congestion(timestamp, segment)
                
                # Calculate derived metrics
                current_speed = segment['free_flow_speed'] * (1 - congestion_score)
                current_speed = max(5, current_speed)  # Minimum speed
                
                travel_time = (1000 / current_speed) * 3.6  # seconds for 1km
                volume = np.random.poisson(segment['num_lanes'] * (5 + congestion_score * 10))
                occupancy = min(0.9, congestion_score + np.random.normal(0, 0.1))
                
                data_rows.append({
                    'timestamp': timestamp,
                    'segment_id': segment['segment_id'],
                    'lat': segment['lat'],
                    'lon': segment['lon'],
                    'speed': current_speed,
                    'free_flow_speed': segment['free_flow_speed'],
                    'volume': volume,
                    'occupancy': max(0, occupancy),
                    'travel_time': travel_time,
                    'congestion_score': congestion_score
                })
        
        return pd.DataFrame(data_rows)
    
    def generate_weather_data(self, time_series: pd.DatetimeIndex,
                            center_lat: float = 40.7589,
                            center_lon: float = -73.9851) -> pd.DataFrame:
        """
        Generate synthetic weather data
        
        Args:
            time_series: Time series index
            center_lat: Center latitude
            center_lon: Center longitude
            
        Returns:
            Weather DataFrame
        """
        data_rows = []
        base_temp = 15  # Base temperature in Celsius
        
        for timestamp in time_series:
            # Daily temperature cycle
            hour = timestamp.hour
            temp_cycle = 8 * np.sin((hour - 6) * np.pi / 12)  # Peak at 2 PM
            
            # Seasonal variation (simplified)
            day_of_year = timestamp.timetuple().tm_yday
            seasonal_temp = 10 * np.sin((day_of_year - 80) * 2 * np.pi / 365)
            
            temperature = base_temp + temp_cycle + seasonal_temp + np.random.normal(0, 3)
            
            # Precipitation (10% chance of rain)
            precip = np.random.exponential(2) if np.random.random() < 0.1 else 0
            
            # Wind speed
            wind_speed = np.random.uniform(5, 25)
            
            # Weather condition code
            if precip > 0.5:
                condition_code = 500  # Rain
            elif precip > 0:
                condition_code = 300  # Drizzle
            else:
                condition_code = 800  # Clear
            
            data_rows.append({
                'timestamp': timestamp,
                'lat': center_lat,
                'lon': center_lon,
                'weather_temp': temperature,
                'weather_precip': precip,
                'weather_wind': wind_speed,
                'weather_condition_code': condition_code,
                'weather_visibility': np.random.uniform(8, 10) if precip == 0 else np.random.uniform(2, 8),
                'weather_humidity': np.random.uniform(40, 80)
            })
        
        return pd.DataFrame(data_rows)
    
    def generate_events_data(self, time_series: pd.DatetimeIndex,
                           bounds: Dict[str, float] = None) -> pd.DataFrame:
        """
        Generate synthetic events data
        
        Args:
            time_series: Time series index
            bounds: Geographic bounds
            
        Returns:
            Events DataFrame
        """
        if bounds is None:
            bounds = {'north': 40.82, 'south': 40.68, 'east': -73.93, 'west': -74.05}
        
        # Generate random events
        start_time = time_series[0]
        end_time = time_series[-1]
        duration = end_time - start_time
        
        # Average 2 events per day
        n_events = int(duration.days * 2)
        
        data_rows = []
        for i in range(n_events):
            # Random event time
            event_start = start_time + timedelta(
                seconds=np.random.uniform(0, duration.total_seconds())
            )
            
            # Random location
            lat = np.random.uniform(bounds['south'], bounds['north'])
            lon = np.random.uniform(bounds['west'], bounds['east'])
            
            # Event characteristics
            event_type = np.random.choice(['concert', 'sports', 'conference', 'festival'])
            attendance = np.random.choice([100, 500, 1000, 5000], p=[0.4, 0.3, 0.2, 0.1])
            popularity = min(1.0, attendance / 5000)
            duration_hours = np.random.uniform(1, 4)
            
            data_rows.append({
                'timestamp': event_start,
                'event_id': f'test_event_{i:03d}',
                'lat': lat,
                'lon': lon,
                'event_type': event_type,
                'expected_attendance': attendance,
                'event_popularity': popularity,
                'duration_hours': duration_hours,
                'end_timestamp': event_start + timedelta(hours=duration_hours)
            })
        
        return pd.DataFrame(data_rows)
    
    def generate_transit_data(self, time_series: pd.DatetimeIndex,
                            bounds: Dict[str, float] = None) -> pd.DataFrame:
        """
        Generate synthetic transit data
        
        Args:
            time_series: Time series index
            bounds: Geographic bounds
            
        Returns:
            Transit DataFrame
        """
        if bounds is None:
            bounds = {'north': 40.82, 'south': 40.68, 'east': -73.93, 'west': -74.05}
        
        # Generate transit stops
        n_stops = 15
        stops = []
        for i in range(n_stops):
            stops.append({
                'stop_id': f'test_stop_{i:03d}',
                'lat': np.random.uniform(bounds['south'], bounds['north']),
                'lon': np.random.uniform(bounds['west'], bounds['east']),
                'route_id': f"route_{np.random.randint(1, 6)}"
            })
        
        data_rows = []
        
        # Generate observations every 10 minutes for subset of stops
        for timestamp in time_series[::4]:  # Every hour (4 * 15min)
            # Sample some stops
            active_stops = np.random.choice(stops, size=min(5, len(stops)), replace=False)
            
            for stop in active_stops:
                # Simulate delays (worse during rush hour)
                hour = timestamp.hour
                if (7 <= hour <= 9) or (17 <= hour <= 19):
                    base_delay = 120  # 2 minutes base delay during rush
                else:
                    base_delay = 30   # 30 seconds normal
                
                delay = max(0, np.random.normal(base_delay, 60))
                
                data_rows.append({
                    'timestamp': timestamp,
                    'route_id': stop['route_id'],
                    'stop_id': stop['stop_id'],
                    'lat': stop['lat'],
                    'lon': stop['lon'],
                    'scheduled_time': timestamp,
                    'actual_time': timestamp + timedelta(seconds=delay),
                    'delay_seconds': delay,
                    'vehicle_id': f"vehicle_{np.random.randint(1000, 9999)}"
                })
        
        return pd.DataFrame(data_rows)
    
    def generate_complete_dataset(self, n_segments: int = 20,
                                start_date: str = '2024-01-01',
                                end_date: str = '2024-01-07',
                                freq: str = '15min') -> Dict[str, pd.DataFrame]:
        """
        Generate complete synthetic dataset
        
        Args:
            n_segments: Number of road segments
            start_date: Start date
            end_date: End date
            freq: Time frequency
            
        Returns:
            Dictionary of DataFrames
        """
        # Generate components
        segments = self.generate_road_segments(n_segments)
        time_series = self.generate_time_series(start_date, end_date, freq)
        
        # Generate data
        traffic_df = self.generate_traffic_data(segments, time_series)
        weather_df = self.generate_weather_data(time_series)
        events_df = self.generate_events_data(time_series)
        transit_df = self.generate_transit_data(time_series)
        
        return {
            'traffic': traffic_df,
            'weather': weather_df,
            'events': events_df,
            'transit': transit_df
        }
    
    def save_synthetic_data(self, output_dir: str = 'data/synthetic',
                          **kwargs) -> None:
        """
        Generate and save synthetic data to files
        
        Args:
            output_dir: Output directory
            **kwargs: Arguments for generate_complete_dataset
        """
        from pathlib import Path
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Generate data
        datasets = self.generate_complete_dataset(**kwargs)
        
        # Save to parquet files
        for name, df in datasets.items():
            file_path = output_path / f'{name}.parquet'
            df.to_parquet(file_path, index=False)
            print(f"Saved {len(df)} {name} records to {file_path}")


def create_minimal_test_data() -> Dict[str, pd.DataFrame]:
    """
    Create minimal test data for unit tests
    
    Returns:
        Dictionary of minimal test DataFrames
    """
    generator = SyntheticTrafficDataGenerator(random_seed=42)
    
    # Generate very small dataset for fast testing
    segments = generator.generate_road_segments(n_segments=3)
    time_series = generator.generate_time_series(
        start_date='2024-01-01 00:00:00',
        end_date='2024-01-01 02:00:00',  # Just 2 hours
        freq='15min'
    )
    
    datasets = {
        'traffic': generator.generate_traffic_data(segments, time_series),
        'weather': generator.generate_weather_data(time_series),
        'events': generator.generate_events_data(time_series),
        'transit': generator.generate_transit_data(time_series)
    }
    
    return datasets


if __name__ == "__main__":
    # Generate and save synthetic data for testing
    generator = SyntheticTrafficDataGenerator()
    generator.save_synthetic_data(
        output_dir='data/synthetic',
        n_segments=50,
        start_date='2024-01-01',
        end_date='2024-01-08',  # One week
        freq='15min'
    )
    
    print("Synthetic data generation completed!")
