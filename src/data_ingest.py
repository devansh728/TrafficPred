"""
Data Ingestion Module for Urban Traffic Prediction System

This module handles data collection from various APIs:
- Traffic data (TomTom/HERE or placeholder)
- Weather data (OpenWeatherMap)
- Events data (Eventbrite or CSV)
- Transit data (GTFS feeds)

All data is saved to Parquet files in data/raw/ directory.
"""

import os
import logging
import requests
import pandas as pd
import numpy as np
import yaml
import time
import zipfile
import io
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import geopandas as gpd
from shapely.geometry import Point
import aiohttp
import asyncio
import gtfs_kit as gk


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrafficDataIngester:
    """Handles traffic data collection from APIs"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.api_key = os.getenv(config['data_sources']['traffic_api']['api_key'].replace('${', '').replace('}', ''))
        self.base_url = config['data_sources']['traffic_api']['base_url']
        self.rate_limit = config['data_sources']['traffic_api']['rate_limit']
        
    def generate_road_segments(self) -> List[Dict]:
        """Generate road segments for the target area"""
        bounds = self.config['geography']['city_bounds']
        grid_size = self.config['geography']['grid_size_m']
        
        # Create grid of road segments (simplified approach)
        lat_range = np.arange(bounds['south'], bounds['north'], 0.005)  # ~500m
        lon_range = np.arange(bounds['west'], bounds['east'], 0.005)
        
        segments = []
        segment_id = 0
        
        for lat in lat_range:
            for lon in lon_range:
                segments.append({
                    'segment_id': f'seg_{segment_id:06d}',
                    'lat': lat,
                    'lon': lon,
                    'free_flow_speed': np.random.uniform(30, 60),  # km/h
                    'road_type': np.random.choice(['highway', 'arterial', 'local'], p=[0.2, 0.3, 0.5]),
                    'num_lanes': np.random.choice([1, 2, 3, 4], p=[0.3, 0.4, 0.2, 0.1])
                })
                segment_id += 1
                
        return segments
    
    async def fetch_traffic_data(self, segments: List[Dict], hours_back: int = 24) -> pd.DataFrame:
        """Fetch traffic data for road segments"""
        logger.info(f"Fetching traffic data for {len(segments)} segments")
        
        # For demo purposes, generate synthetic traffic data
        # In production, replace with actual API calls
        data_rows = []
        
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(hours=hours_back)
        
        # Generate time series data
        time_range = pd.date_range(start=start_time, end=end_time, freq='15min')
        
        for segment in segments:
            for timestamp in time_range:
                # Simulate traffic patterns
                hour = timestamp.hour
                day_of_week = timestamp.weekday()
                
                # Rush hour effect
                rush_multiplier = 1.0
                if (7 <= hour <= 9) or (17 <= hour <= 19):
                    rush_multiplier = 0.6  # Slower during rush
                elif 22 <= hour or hour <= 6:
                    rush_multiplier = 1.2  # Faster at night
                    
                # Weekend effect
                if day_of_week >= 5:  # Weekend
                    rush_multiplier *= 1.1
                
                # Add some randomness
                noise = np.random.normal(0.9, 0.2)
                current_speed = segment['free_flow_speed'] * rush_multiplier * noise
                current_speed = max(5, min(current_speed, segment['free_flow_speed']))
                
                # Calculate derived metrics
                travel_time = (1000 / current_speed) * 3.6  # seconds for 1km
                volume = np.random.poisson(segment['num_lanes'] * 8)  # vehicles/min
                occupancy = min(0.9, volume / (segment['num_lanes'] * 15))
                
                data_rows.append({
                    'timestamp': timestamp,
                    'segment_id': segment['segment_id'],
                    'lat': segment['lat'],
                    'lon': segment['lon'],
                    'speed': current_speed,
                    'free_flow_speed': segment['free_flow_speed'],
                    'volume': volume,
                    'occupancy': occupancy,
                    'travel_time': travel_time
                })
                
        return pd.DataFrame(data_rows)
    
    def fetch_real_traffic_data(self, segment: Dict) -> Optional[Dict]:
        """Fetch real traffic data from API (placeholder for actual implementation)"""
        if not self.api_key:
            logger.warning("Traffic API key not found, using synthetic data")
            return None
            
        # Example TomTom API call (implement based on your API)
        try:
            params = {
                'key': self.api_key,
                'point': f"{segment['lat']},{segment['lon']}",
                'unit': 'KMPH'
            }
            response = requests.get(self.base_url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            # Parse API response according to provider format
            return {
                'speed': data.get('currentSpeed', segment['free_flow_speed'] * 0.8),
                'free_flow_speed': data.get('freeFlowSpeed', segment['free_flow_speed']),
                'travel_time': data.get('currentTravelTime', 0)
            }
        except Exception as e:
            logger.error(f"Error fetching traffic data: {e}")
            return None


class WeatherDataIngester:
    """Handles weather data collection"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.api_key = os.getenv(config['data_sources']['weather_api']['api_key'].replace('${', '').replace('}', ''))
        self.base_url = config['data_sources']['weather_api']['base_url']
        
    async def fetch_weather_data(self, hours_back: int = 24) -> pd.DataFrame:
        """Fetch weather data for the target area"""
        logger.info(f"Fetching weather data for past {hours_back} hours")
        
        bounds = self.config['geography']['city_bounds']
        center_lat = (bounds['north'] + bounds['south']) / 2
        center_lon = (bounds['east'] + bounds['west']) / 2
        
        if not self.api_key:
            logger.warning("Weather API key not found, generating synthetic data")
            return self._generate_synthetic_weather(center_lat, center_lon, hours_back)
        
        # Fetch historical weather data
        data_rows = []
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(hours=hours_back)
        
        # OpenWeatherMap historical API call
        try:
            for hour_offset in range(0, hours_back):
                timestamp = end_time - timedelta(hours=hour_offset)
                dt = int(timestamp.timestamp())
                
                params = {
                    'lat': center_lat,
                    'lon': center_lon,
                    'dt': dt,
                    'appid': self.api_key,
                    'units': 'metric'
                }
                
                response = requests.get(f"{self.base_url}/onecall/timemachine", 
                                      params=params, timeout=10)
                response.raise_for_status()
                data = response.json()
                
                if 'hourly' in data and data['hourly']:
                    weather = data['hourly'][0]
                    data_rows.append({
                        'timestamp': timestamp,
                        'lat': center_lat,
                        'lon': center_lon,
                        'weather_temp': weather.get('temp', 20),
                        'weather_precip': weather.get('rain', {}).get('1h', 0),
                        'weather_wind': weather.get('wind_speed', 0) * 3.6,  # m/s to km/h
                        'weather_condition_code': weather.get('weather', [{}])[0].get('id', 800),
                        'weather_visibility': weather.get('visibility', 10000) / 1000,  # m to km
                        'weather_humidity': weather.get('humidity', 50)
                    })
                
                # Rate limiting
                time.sleep(1.0 / self.config['data_sources']['weather_api']['rate_limit'])
                
        except Exception as e:
            logger.error(f"Error fetching weather data: {e}")
            return self._generate_synthetic_weather(center_lat, center_lon, hours_back)
        
        return pd.DataFrame(data_rows)
    
    def _generate_synthetic_weather(self, lat: float, lon: float, hours_back: int) -> pd.DataFrame:
        """Generate synthetic weather data"""
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(hours=hours_back)
        time_range = pd.date_range(start=start_time, end=end_time, freq='1H')
        
        data_rows = []
        base_temp = 22  # Base temperature
        
        for timestamp in time_range:
            # Simulate daily temperature cycle
            hour = timestamp.hour
            temp_cycle = 5 * np.sin((hour - 6) * np.pi / 12)  # Peak at 2 PM
            temp = base_temp + temp_cycle + np.random.normal(0, 2)
            
            # Random precipitation
            precip = np.random.exponential(0.5) if np.random.random() < 0.1 else 0
            
            data_rows.append({
                'timestamp': timestamp,
                'lat': lat,
                'lon': lon,
                'weather_temp': temp,
                'weather_precip': precip,
                'weather_wind': np.random.uniform(5, 25),
                'weather_condition_code': 500 if precip > 0 else 800,
                'weather_visibility': np.random.uniform(8, 10) if precip == 0 else np.random.uniform(2, 8),
                'weather_humidity': np.random.uniform(40, 80)
            })
            
        return pd.DataFrame(data_rows)


class EventsDataIngester:
    """Handles events data collection"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.api_key = os.getenv(config['data_sources']['events_api']['api_key'].replace('${', '').replace('}', ''))
        
    async def fetch_events_data(self, days_ahead: int = 7) -> pd.DataFrame:
        """Fetch events data"""
        logger.info(f"Fetching events data for next {days_ahead} days")
        
        # Generate synthetic events data
        return self._generate_synthetic_events(days_ahead)
    
    def _generate_synthetic_events(self, days_ahead: int) -> pd.DataFrame:
        """Generate synthetic events data"""
        bounds = self.config['geography']['city_bounds']
        
        # Generate random events
        num_events = np.random.poisson(days_ahead * 5)  # ~5 events per day
        data_rows = []
        
        for i in range(num_events):
            start_time = datetime.utcnow() + timedelta(
                hours=np.random.uniform(0, days_ahead * 24)
            )
            
            # Random location within bounds
            lat = np.random.uniform(bounds['south'], bounds['north'])
            lon = np.random.uniform(bounds['west'], bounds['east'])
            
            # Event characteristics
            event_type = np.random.choice([
                'concert', 'sports', 'conference', 'festival', 'theater'
            ])
            
            attendance = np.random.choice([100, 500, 1000, 5000, 20000], 
                                        p=[0.4, 0.3, 0.2, 0.08, 0.02])
            
            popularity = min(1.0, attendance / 10000)
            duration = np.random.uniform(1, 4)  # hours
            
            data_rows.append({
                'timestamp': start_time,
                'event_id': f'evt_{i:06d}',
                'lat': lat,
                'lon': lon,
                'event_type': event_type,
                'expected_attendance': attendance,
                'event_popularity': popularity,
                'duration_hours': duration,
                'end_timestamp': start_time + timedelta(hours=duration)
            })
            
        return pd.DataFrame(data_rows)


class TransitDataIngester:
    """Handles transit data collection from GTFS feeds"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.feed_url = config['data_sources']['gtfs_feed']['feed_url']
        
    async def fetch_transit_data(self, hours_back: int = 24) -> pd.DataFrame:
        """Fetch transit delay data"""
        logger.info(f"Fetching transit data for past {hours_back} hours")
        
        # For demo, generate synthetic transit data
        return self._generate_synthetic_transit(hours_back)
    
    def _download_gtfs_feed(self) -> Optional[gk.Feed]:
        """Download and parse GTFS feed"""
        try:
            response = requests.get(self.feed_url, timeout=30)
            response.raise_for_status()
            
            # Parse GTFS feed
            feed = gk.read_feed(io.BytesIO(response.content), dist_units='km')
            return feed
        except Exception as e:
            logger.error(f"Error downloading GTFS feed: {e}")
            return None
    
    def _generate_synthetic_transit(self, hours_back: int) -> pd.DataFrame:
        """Generate synthetic transit data"""
        bounds = self.config['geography']['city_bounds']
        
        # Generate synthetic stops
        num_stops = 50
        stops = []
        for i in range(num_stops):
            stops.append({
                'stop_id': f'stop_{i:04d}',
                'lat': np.random.uniform(bounds['south'], bounds['north']),
                'lon': np.random.uniform(bounds['west'], bounds['east']),
                'route_id': f"route_{np.random.randint(1, 10)}"
            })
        
        # Generate delay observations
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(hours=hours_back)
        time_range = pd.date_range(start=start_time, end=end_time, freq='10min')
        
        data_rows = []
        for timestamp in time_range:
            for stop in np.random.choice(stops, size=min(10, len(stops)), replace=False):
                # Simulate scheduled vs actual times
                scheduled = timestamp
                # Delays are typically longer during rush hours
                hour = timestamp.hour
                delay_base = 60 if (7 <= hour <= 9) or (17 <= hour <= 19) else 30
                delay = max(0, np.random.normal(delay_base, 30))
                
                data_rows.append({
                    'timestamp': timestamp,
                    'route_id': stop['route_id'],
                    'stop_id': stop['stop_id'],
                    'lat': stop['lat'],
                    'lon': stop['lon'],
                    'scheduled_time': scheduled,
                    'actual_time': scheduled + timedelta(seconds=delay),
                    'delay_seconds': delay,
                    'vehicle_id': f"vehicle_{np.random.randint(1000, 9999)}"
                })
        
        return pd.DataFrame(data_rows)


class DataValidator:
    """Validates raw data quality and completeness"""
    
    @staticmethod
    def validate_raw_data(data_dir: str) -> Dict[str, bool]:
        """Validate all raw data files"""
        results = {}
        
        # Check traffic data
        traffic_file = Path(data_dir) / 'traffic.parquet'
        if traffic_file.exists():
            df = pd.read_parquet(traffic_file)
            results['traffic'] = DataValidator._validate_traffic_data(df)
        else:
            results['traffic'] = False
            
        # Check weather data
        weather_file = Path(data_dir) / 'weather.parquet'
        if weather_file.exists():
            df = pd.read_parquet(weather_file)
            results['weather'] = DataValidator._validate_weather_data(df)
        else:
            results['weather'] = False
            
        # Check events data
        events_file = Path(data_dir) / 'events.parquet'
        if events_file.exists():
            df = pd.read_parquet(events_file)
            results['events'] = DataValidator._validate_events_data(df)
        else:
            results['events'] = False
            
        # Check transit data
        transit_file = Path(data_dir) / 'transit.parquet'
        if transit_file.exists():
            df = pd.read_parquet(transit_file)
            results['transit'] = DataValidator._validate_transit_data(df)
        else:
            results['transit'] = False
            
        return results
    
    @staticmethod
    def _validate_traffic_data(df: pd.DataFrame) -> bool:
        """Validate traffic data schema and ranges"""
        required_cols = ['timestamp', 'segment_id', 'lat', 'lon', 'speed', 'free_flow_speed']
        
        # Check required columns
        if not all(col in df.columns for col in required_cols):
            return False
            
        # Check data ranges
        if not (-90 <= df['lat'].min() and df['lat'].max() <= 90):
            return False
        if not (-180 <= df['lon'].min() and df['lon'].max() <= 180):
            return False
        if not (0 <= df['speed'].min() and df['speed'].max() <= 120):
            return False
            
        return True
    
    @staticmethod
    def _validate_weather_data(df: pd.DataFrame) -> bool:
        """Validate weather data schema and ranges"""
        required_cols = ['timestamp', 'lat', 'lon', 'weather_temp', 'weather_precip', 'weather_wind']
        
        if not all(col in df.columns for col in required_cols):
            return False
            
        # Reasonable temperature range
        if not (-40 <= df['weather_temp'].min() and df['weather_temp'].max() <= 50):
            return False
            
        return True
    
    @staticmethod
    def _validate_events_data(df: pd.DataFrame) -> bool:
        """Validate events data schema"""
        required_cols = ['timestamp', 'event_id', 'lat', 'lon', 'event_type', 'expected_attendance']
        return all(col in df.columns for col in required_cols)
    
    @staticmethod
    def _validate_transit_data(df: pd.DataFrame) -> bool:
        """Validate transit data schema"""
        required_cols = ['timestamp', 'route_id', 'stop_id', 'lat', 'lon', 'delay_seconds']
        return all(col in df.columns for col in required_cols)


async def ingest_and_save(config_path: str = 'config.yaml', hours_back: int = 24) -> None:
    """Main ingestion function that collects all data and saves to Parquet files"""
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create output directory
    raw_data_dir = Path(config['paths']['raw_data'])
    raw_data_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("Starting data ingestion process...")
    
    # Initialize ingesters
    traffic_ingester = TrafficDataIngester(config)
    weather_ingester = WeatherDataIngester(config)
    events_ingester = EventsDataIngester(config)
    transit_ingester = TransitDataIngester(config)
    
    try:
        # Generate road segments
        logger.info("Generating road segments...")
        segments = traffic_ingester.generate_road_segments()
        logger.info(f"Generated {len(segments)} road segments")
        
        # Fetch all data in parallel
        logger.info("Fetching data from all sources...")
        
        traffic_task = traffic_ingester.fetch_traffic_data(segments, hours_back)
        weather_task = weather_ingester.fetch_weather_data(hours_back)
        events_task = events_ingester.fetch_events_data(days_ahead=7)
        transit_task = transit_ingester.fetch_transit_data(hours_back)
        
        # Wait for all tasks to complete
        traffic_df, weather_df, events_df, transit_df = await asyncio.gather(
            traffic_task, weather_task, events_task, transit_task
        )
        
        # Save to Parquet files
        logger.info("Saving data to Parquet files...")
        
        traffic_df.to_parquet(raw_data_dir / 'traffic.parquet', index=False)
        logger.info(f"Saved {len(traffic_df)} traffic records")
        
        weather_df.to_parquet(raw_data_dir / 'weather.parquet', index=False)
        logger.info(f"Saved {len(weather_df)} weather records")
        
        events_df.to_parquet(raw_data_dir / 'events.parquet', index=False)
        logger.info(f"Saved {len(events_df)} event records")
        
        transit_df.to_parquet(raw_data_dir / 'transit.parquet', index=False)
        logger.info(f"Saved {len(transit_df)} transit records")
        
        # Validate data
        logger.info("Validating raw data...")
        validation_results = DataValidator.validate_raw_data(str(raw_data_dir))
        
        for data_type, is_valid in validation_results.items():
            if is_valid:
                logger.info(f"✓ {data_type} data validation passed")
            else:
                logger.warning(f"✗ {data_type} data validation failed")
        
        logger.info("Data ingestion completed successfully!")
        
    except Exception as e:
        logger.error(f"Error during data ingestion: {e}")
        raise


if __name__ == "__main__":
    # Run the ingestion process
    asyncio.run(ingest_and_save())
