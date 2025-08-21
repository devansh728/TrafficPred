# Data Schema Documentation

## Overview
This document describes the expected data schema for the urban traffic prediction system. Data flows from raw API ingests to processed features used for model training.

## Raw Data Schema

### Traffic Data (`data/raw/traffic.parquet`)
| Column | Type | Description | Example | Required |
|--------|------|-------------|---------|----------|
| timestamp | datetime64[ns, UTC] | ISO8601 timestamp in UTC | 2025-08-09T11:05:00Z | Yes |
| segment_id | string | Unique road segment identifier | "seg_12345" | Yes |
| lat | float64 | Latitude of segment centroid | 40.7589 | Yes |
| lon | float64 | Longitude of segment centroid | -73.9851 | Yes |
| speed | float64 | Current average speed (km/h) | 35.5 | Yes |
| free_flow_speed | float64 | Speed under free flow conditions (km/h) | 50.0 | Yes |
| volume | float64 | Vehicle volume (vehicles/min) | 12.3 | No |
| occupancy | float64 | Road occupancy percentage | 0.65 | No |
| travel_time | float64 | Actual travel time (seconds) | 120.5 | No |

### Weather Data (`data/raw/weather.parquet`)
| Column | Type | Description | Example | Required |
|--------|------|-------------|---------|----------|
| timestamp | datetime64[ns, UTC] | ISO8601 timestamp in UTC | 2025-08-09T11:00:00Z | Yes |
| lat | float64 | Weather station latitude | 40.7589 | Yes |
| lon | float64 | Weather station longitude | -73.9851 | Yes |
| weather_temp | float64 | Temperature (Celsius) | 22.5 | Yes |
| weather_precip | float64 | Precipitation intensity (mm/h) | 0.0 | Yes |
| weather_wind | float64 | Wind speed (km/h) | 15.2 | Yes |
| weather_condition_code | int64 | Weather condition code | 800 | Yes |
| weather_visibility | float64 | Visibility (km) | 10.0 | No |
| weather_humidity | float64 | Relative humidity (%) | 65.0 | No |

### Events Data (`data/raw/events.parquet`)
| Column | Type | Description | Example | Required |
|--------|------|-------------|---------|----------|
| timestamp | datetime64[ns, UTC] | Event start time | 2025-08-09T19:00:00Z | Yes |
| event_id | string | Unique event identifier | "evt_67890" | Yes |
| lat | float64 | Event latitude | 40.7614 | Yes |
| lon | float64 | Event longitude | -73.9776 | Yes |
| event_type | string | Type of event | "concert" | Yes |
| expected_attendance | int64 | Expected number of attendees | 5000 | Yes |
| event_popularity | float64 | Popularity score (0-1) | 0.85 | Yes |
| duration_hours | float64 | Event duration in hours | 3.0 | No |
| end_timestamp | datetime64[ns, UTC] | Event end time | 2025-08-09T22:00:00Z | No |

### Transit Data (`data/raw/transit.parquet`)
| Column | Type | Description | Example | Required |
|--------|------|-------------|---------|----------|
| timestamp | datetime64[ns, UTC] | Observation timestamp | 2025-08-09T11:05:00Z | Yes |
| route_id | string | Transit route identifier | "M15" | Yes |
| stop_id | string | Transit stop identifier | "stop_1234" | Yes |
| lat | float64 | Stop latitude | 40.7589 | Yes |
| lon | float64 | Stop longitude | -73.9851 | Yes |
| scheduled_time | datetime64[ns, UTC] | Scheduled arrival/departure | 2025-08-09T11:00:00Z | Yes |
| actual_time | datetime64[ns, UTC] | Actual arrival/departure | 2025-08-09T11:03:00Z | Yes |
| delay_seconds | float64 | Delay in seconds (positive = late) | 180.0 | Yes |
| vehicle_id | string | Vehicle identifier | "bus_5678" | No |

## Processed Data Schema

### Training Data (`data/processed/train_features.parquet`)
| Column | Type | Description | Required |
|--------|------|-------------|----------|
| time_bucket | datetime64[ns, UTC] | Aggregated time bucket (15-min intervals) | Yes |
| segment_id | string | Road segment identifier | Yes |
| lat | float64 | Segment latitude | Yes |
| lon | float64 | Segment longitude | Yes |
| **Target Variables** |
| congestion_score | float64 | Target: congestion level (0-1) | Yes |
| travel_time_ratio | float64 | Target: travel_time / free_flow_time | Yes |
| **Temporal Features** |
| hour | int8 | Hour of day (0-23) | Yes |
| day_of_week | int8 | Day of week (0-6) | Yes |
| month | int8 | Month (1-12) | Yes |
| is_weekend | bool | Weekend indicator | Yes |
| is_holiday | bool | Holiday indicator | Yes |
| **Spatial Features** |
| road_capacity | float64 | Estimated road capacity | Yes |
| num_lanes | int8 | Number of lanes | Yes |
| road_type | string | Type of road (highway, arterial, local) | Yes |
| road_length_m | float64 | Segment length in meters | Yes |
| road_bearing | float64 | Road bearing/direction (0-360 degrees) | Yes |
| **Weather Features** |
| weather_temp_c | float64 | Temperature (Celsius) | Yes |
| weather_precip_mm | float64 | Precipitation (mm/h) | Yes |
| weather_wind_kmh | float64 | Wind speed (km/h) | Yes |
| weather_is_rain | bool | Rain indicator | Yes |
| weather_is_snow | bool | Snow indicator | Yes |
| **Event Features** |
| event_count_1km | int32 | Events within 1km | Yes |
| event_popularity_sum_1km | float64 | Sum of event popularity scores | Yes |
| dist_to_nearest_event_m | float64 | Distance to nearest event (meters) | Yes |
| major_event_nearby | bool | Major event within 2km | Yes |
| **Transit Features** |
| transit_delay_avg_s | float64 | Average transit delay (seconds) | Yes |
| transit_stops_1km | int32 | Number of transit stops within 1km | Yes |
| **Lag Features** |
| speed_lag_1 | float64 | Speed 1 time bucket ago | Yes |
| speed_lag_2 | float64 | Speed 2 time buckets ago | Yes |
| speed_lag_3 | float64 | Speed 3 time buckets ago | Yes |
| congestion_lag_1 | float64 | Congestion 1 time bucket ago | Yes |
| **Rolling Features** |
| speed_rolling_mean_4 | float64 | 4-period rolling mean speed | Yes |
| speed_rolling_std_4 | float64 | 4-period rolling std speed | Yes |
| volume_rolling_mean_8 | float64 | 8-period rolling mean volume | Yes |
| **ALS Features** |
| als_factor_0 | float64 | ALS latent factor 0 | Yes |
| als_factor_1 | float64 | ALS latent factor 1 | Yes |
| ... | ... | ... (up to 50 factors) | ... |
| als_factor_49 | float64 | ALS latent factor 49 | Yes |
| **Demographic Features** |
| population_density | float64 | Population per km² | No |
| commercial_density | float64 | Commercial establishments per km² | No |

## Data Quality Requirements

### Missing Data Handling
- **Forward Fill**: Up to 30 minutes for continuous sensors
- **Segment Median**: Fallback for missing traffic data
- **Weather Interpolation**: Spatial interpolation for weather gaps
- **Event Imputation**: Zero-fill for missing event data

### Outlier Detection
- **Speed**: Must be between 0-120 km/h
- **Travel Time**: Must be positive and < 10x free flow time
- **Weather**: Temperature between -40°C to 50°C
- **Winsorization**: 1st and 99th percentiles for continuous variables

### Data Validation Rules
1. All timestamps must be in UTC
2. Latitude: -90 to 90 degrees
3. Longitude: -180 to 180 degrees
4. Congestion score: 0 to 1
5. No duplicate (segment_id, time_bucket) combinations
6. Sequential time buckets (no gaps > 1 hour)

### Required Data Frequency
- **Traffic Data**: Every 5-15 minutes per segment
- **Weather Data**: Every 30-60 minutes
- **Transit Data**: Real-time (as available)
- **Events Data**: Updated daily

## Feature Engineering Notes

### Temporal Features
- Uses UTC timestamps converted to local timezone for hour/day calculations
- Holiday calendar based on US federal holidays
- Rush hour indicators: 7-9 AM and 5-7 PM on weekdays

### Spatial Features
- Road capacity estimated from OpenStreetMap data or traffic authority specs
- Bearing calculated from segment start/end coordinates
- Neighboring segments identified using spatial clustering

### ALS Matrix Structure
- Rows: (segment_id, time_bucket) combinations
- Columns: Concatenated feature vectors (weather, events, transit, historical)
- Factorization produces latent representations for each segment-time pair

### Target Variable Construction
```python
congestion_score = 1.0 - (current_speed / free_flow_speed)
travel_time_ratio = actual_travel_time / free_flow_travel_time
```

## Data Storage Format
- **Raw Data**: Parquet files with snappy compression
- **Processed Data**: Parquet files partitioned by date
- **Model Features**: Dense arrays for training efficiency
- **Metadata**: YAML files with data lineage and statistics
