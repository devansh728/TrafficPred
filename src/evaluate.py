"""
Model Evaluation Module

This module provides comprehensive evaluation of the traffic prediction models including:
- Regression metrics (MAE, RMSE, MAPE, R²)
- Congestion threshold analysis
- Per-segment performance analysis
- Temporal pattern analysis
- Visualization and reporting

Features:
- Multiple evaluation metrics
- Statistical significance testing
- Performance by time periods and road types
- Exportable reports and visualizations
"""

import pandas as pd
import numpy as np
import yaml
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    classification_report, confusion_matrix
)
from scipy import stats
import warnings

# Import prediction functions
from train.train_ensemble import predict_with_ensemble
from utils import ModelUtils, setup_logging

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


class TrafficModelEvaluator:
    """Comprehensive evaluator for traffic prediction models"""
    
    def __init__(self, config_path: str = 'config.yaml'):
        """
        Initialize evaluator
        
        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.eval_config = self.config['evaluation']
        self.reports_dir = Path(self.config['paths']['reports'])
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        setup_logging(
            self.config['logging']['file'],
            self.config['logging']['level']
        )
        
        logger.info("Initialized TrafficModelEvaluator")
    
    def load_test_data_and_predictions(self, test_file: str = 'data/processed/test_features.parquet',
                                     models_dir: str = 'models') -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Load test data and generate predictions
        
        Args:
            test_file: Path to test data file
            models_dir: Directory containing trained models
            
        Returns:
            Tuple of (test_data, predictions)
        """
        logger.info("Loading test data and generating predictions...")
        
        # Load test data
        test_df = pd.read_parquet(test_file)
        logger.info(f"Loaded {len(test_df)} test samples")
        
        # Generate predictions
        predictions = predict_with_ensemble(test_df, models_dir)
        logger.info("Generated ensemble predictions")
        
        return test_df, predictions
    
    def calculate_regression_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                                   prefix: str = "") -> Dict[str, float]:
        """
        Calculate comprehensive regression metrics
        
        Args:
            y_true: True values
            y_pred: Predicted values
            prefix: Prefix for metric names
            
        Returns:
            Dictionary of metrics
        """
        # Remove any NaN values
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true_clean = y_true[mask]
        y_pred_clean = y_pred[mask]
        
        if len(y_true_clean) == 0:
            logger.warning("No valid predictions for metric calculation")
            return {}
        
        # Basic metrics
        mae = mean_absolute_error(y_true_clean, y_pred_clean)
        rmse = np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))
        r2 = r2_score(y_true_clean, y_pred_clean)
        
        # MAPE (handle division by zero)
        mape = np.mean(np.abs((y_true_clean - y_pred_clean) / (y_true_clean + 1e-8))) * 100
        
        # Additional metrics
        residuals = y_true_clean - y_pred_clean
        
        metrics = {
            f'{prefix}mae': mae,
            f'{prefix}rmse': rmse,
            f'{prefix}r2': r2,
            f'{prefix}mape': mape,
            f'{prefix}mean_residual': np.mean(residuals),
            f'{prefix}std_residual': np.std(residuals),
            f'{prefix}median_absolute_error': np.median(np.abs(residuals)),
            f'{prefix}max_error': np.max(np.abs(residuals)),
            f'{prefix}n_samples': len(y_true_clean)
        }
        
        # Percentile-based metrics
        for percentile in [90, 95, 99]:
            metrics[f'{prefix}p{percentile}_error'] = np.percentile(np.abs(residuals), percentile)
        
        return metrics
    
    def analyze_congestion_thresholds(self, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
        """
        Analyze performance at different congestion thresholds
        
        Args:
            y_true: True congestion scores
            y_pred: Predicted congestion scores
            
        Returns:
            DataFrame with threshold analysis
        """
        logger.info("Analyzing congestion threshold performance...")
        
        thresholds = self.eval_config['congestion_thresholds']
        threshold_results = []
        
        for threshold in thresholds:
            # Convert to binary classification
            y_true_binary = (y_true > threshold).astype(int)
            y_pred_binary = (y_pred > threshold).astype(int)
            
            # Calculate confusion matrix
            tn, fp, fn, tp = confusion_matrix(y_true_binary, y_pred_binary).ravel()
            
            # Calculate metrics
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            accuracy = (tp + tn) / len(y_true)
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            
            # False positive and false negative rates
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
            
            threshold_results.append({
                'threshold': threshold,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'accuracy': accuracy,
                'specificity': specificity,
                'false_positive_rate': fpr,
                'false_negative_rate': fnr,
                'true_positives': tp,
                'true_negatives': tn,
                'false_positives': fp,
                'false_negatives': fn,
                'positive_samples': np.sum(y_true_binary),
                'predicted_positive': np.sum(y_pred_binary)
            })
        
        threshold_df = pd.DataFrame(threshold_results)
        logger.info(f"Analyzed {len(thresholds)} congestion thresholds")
        
        return threshold_df
    
    def analyze_per_segment_performance(self, test_df: pd.DataFrame, y_true: np.ndarray,
                                      y_pred: np.ndarray) -> pd.DataFrame:
        """
        Analyze performance per road segment
        
        Args:
            test_df: Test data with segment information
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            DataFrame with per-segment metrics
        """
        logger.info("Analyzing per-segment performance...")
        
        # Create analysis DataFrame
        analysis_df = test_df.copy()
        analysis_df['y_true'] = y_true
        analysis_df['y_pred'] = y_pred
        analysis_df['residual'] = y_true - y_pred
        analysis_df['abs_error'] = np.abs(y_true - y_pred)
        
        # Group by segment
        segment_metrics = []
        
        for segment_id in analysis_df['segment_id'].unique():
            segment_data = analysis_df[analysis_df['segment_id'] == segment_id]
            
            if len(segment_data) < 5:  # Skip segments with too few samples
                continue
            
            metrics = self.calculate_regression_metrics(
                segment_data['y_true'].values,
                segment_data['y_pred'].values
            )
            
            # Add segment-specific information
            metrics.update({
                'segment_id': segment_id,
                'n_observations': len(segment_data),
                'avg_congestion': segment_data['y_true'].mean(),
                'congestion_std': segment_data['y_true'].std(),
                'road_type': segment_data['road_type_highway'].iloc[0] if 'road_type_highway' in segment_data.columns else 'unknown'
            })
            
            # Add location info if available
            if 'lat' in segment_data.columns and 'lon' in segment_data.columns:
                metrics.update({
                    'lat': segment_data['lat'].iloc[0],
                    'lon': segment_data['lon'].iloc[0]
                })
            
            segment_metrics.append(metrics)
        
        segment_df = pd.DataFrame(segment_metrics)
        logger.info(f"Analyzed {len(segment_df)} road segments")
        
        return segment_df
    
    def analyze_temporal_performance(self, test_df: pd.DataFrame, y_true: np.ndarray,
                                   y_pred: np.ndarray) -> Dict[str, pd.DataFrame]:
        """
        Analyze performance across different temporal patterns
        
        Args:
            test_df: Test data with temporal information
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of temporal analysis DataFrames
        """
        logger.info("Analyzing temporal performance patterns...")
        
        # Create analysis DataFrame
        analysis_df = test_df.copy()
        analysis_df['y_true'] = y_true
        analysis_df['y_pred'] = y_pred
        analysis_df['abs_error'] = np.abs(y_true - y_pred)
        
        temporal_results = {}
        
        # By hour of day
        if 'hour' in analysis_df.columns:
            hourly_metrics = []
            for hour in range(24):
                hour_data = analysis_df[analysis_df['hour'] == hour]
                if len(hour_data) > 0:
                    metrics = self.calculate_regression_metrics(
                        hour_data['y_true'].values,
                        hour_data['y_pred'].values
                    )
                    metrics['hour'] = hour
                    metrics['n_samples'] = len(hour_data)
                    hourly_metrics.append(metrics)
            
            temporal_results['hourly'] = pd.DataFrame(hourly_metrics)
        
        # By day of week
        if 'day_of_week' in analysis_df.columns:
            daily_metrics = []
            for day in range(7):
                day_data = analysis_df[analysis_df['day_of_week'] == day]
                if len(day_data) > 0:
                    metrics = self.calculate_regression_metrics(
                        day_data['y_true'].values,
                        day_data['y_pred'].values
                    )
                    metrics['day_of_week'] = day
                    metrics['n_samples'] = len(day_data)
                    daily_metrics.append(metrics)
            
            temporal_results['daily'] = pd.DataFrame(daily_metrics)
        
        # By weekend vs weekday
        if 'is_weekend' in analysis_df.columns:
            weekend_metrics = []
            for is_weekend in [0, 1]:
                subset = analysis_df[analysis_df['is_weekend'] == is_weekend]
                if len(subset) > 0:
                    metrics = self.calculate_regression_metrics(
                        subset['y_true'].values,
                        subset['y_pred'].values
                    )
                    metrics['is_weekend'] = bool(is_weekend)
                    metrics['period'] = 'weekend' if is_weekend else 'weekday'
                    metrics['n_samples'] = len(subset)
                    weekend_metrics.append(metrics)
            
            temporal_results['weekend'] = pd.DataFrame(weekend_metrics)
        
        # By rush hour
        if 'is_rush_hour' in analysis_df.columns:
            rush_metrics = []
            for is_rush in [0, 1]:
                subset = analysis_df[analysis_df['is_rush_hour'] == is_rush]
                if len(subset) > 0:
                    metrics = self.calculate_regression_metrics(
                        subset['y_true'].values,
                        subset['y_pred'].values
                    )
                    metrics['is_rush_hour'] = bool(is_rush)
                    metrics['period'] = 'rush_hour' if is_rush else 'non_rush'
                    metrics['n_samples'] = len(subset)
                    rush_metrics.append(metrics)
            
            temporal_results['rush_hour'] = pd.DataFrame(rush_metrics)
        
        logger.info(f"Completed temporal analysis for {len(temporal_results)} time patterns")
        return temporal_results
    
    def create_evaluation_plots(self, test_df: pd.DataFrame, y_true: np.ndarray,
                              y_pred: np.ndarray, segment_df: pd.DataFrame,
                              temporal_results: Dict[str, pd.DataFrame]) -> None:
        """
        Create evaluation plots and visualizations
        
        Args:
            test_df: Test data
            y_true: True values
            y_pred: Predicted values
            segment_df: Per-segment analysis
            temporal_results: Temporal analysis results
        """
        logger.info("Creating evaluation plots...")
        
        # Set style
        plt.style.use('seaborn-v0_8')
        
        # 1. Prediction vs Actual scatter plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Scatter plot
        axes[0, 0].scatter(y_true, y_pred, alpha=0.6, s=1)
        axes[0, 0].plot([0, 1], [0, 1], 'r--', lw=2)
        axes[0, 0].set_xlabel('True Congestion Score')
        axes[0, 0].set_ylabel('Predicted Congestion Score')
        axes[0, 0].set_title('Predictions vs Actual')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Residuals plot
        residuals = y_true - y_pred
        axes[0, 1].scatter(y_pred, residuals, alpha=0.6, s=1)
        axes[0, 1].axhline(y=0, color='r', linestyle='--')
        axes[0, 1].set_xlabel('Predicted Congestion Score')
        axes[0, 1].set_ylabel('Residuals')
        axes[0, 1].set_title('Residuals Plot')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Error distribution
        axes[1, 0].hist(np.abs(residuals), bins=50, alpha=0.7, edgecolor='black')
        axes[1, 0].set_xlabel('Absolute Error')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Distribution of Absolute Errors')
        axes[1, 0].grid(True, alpha=0.3)
        
        # QQ plot for residuals
        stats.probplot(residuals, dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title('Q-Q Plot of Residuals')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.reports_dir / 'prediction_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Temporal performance plots
        if 'hourly' in temporal_results:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # Hourly MAE
            hourly_df = temporal_results['hourly']
            axes[0, 0].plot(hourly_df['hour'], hourly_df['mae'], marker='o')
            axes[0, 0].set_xlabel('Hour of Day')
            axes[0, 0].set_ylabel('MAE')
            axes[0, 0].set_title('MAE by Hour of Day')
            axes[0, 0].grid(True, alpha=0.3)
            
            # Hourly R²
            axes[0, 1].plot(hourly_df['hour'], hourly_df['r2'], marker='o', color='green')
            axes[0, 1].set_xlabel('Hour of Day')
            axes[0, 1].set_ylabel('R²')
            axes[0, 1].set_title('R² by Hour of Day')
            axes[0, 1].grid(True, alpha=0.3)
            
            # Sample counts by hour
            axes[1, 0].bar(hourly_df['hour'], hourly_df['n_samples'])
            axes[1, 0].set_xlabel('Hour of Day')
            axes[1, 0].set_ylabel('Number of Samples')
            axes[1, 0].set_title('Sample Distribution by Hour')
            axes[1, 0].grid(True, alpha=0.3)
            
            # Performance by day of week if available
            if 'daily' in temporal_results:
                daily_df = temporal_results['daily']
                day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
                axes[1, 1].bar(range(7), daily_df['mae'])
                axes[1, 1].set_xlabel('Day of Week')
                axes[1, 1].set_ylabel('MAE')
                axes[1, 1].set_title('MAE by Day of Week')
                axes[1, 1].set_xticks(range(7))
                axes[1, 1].set_xticklabels(day_names)
                axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(self.reports_dir / 'temporal_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 3. Segment performance distribution
        if not segment_df.empty:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # MAE distribution across segments
            axes[0, 0].hist(segment_df['mae'], bins=30, alpha=0.7, edgecolor='black')
            axes[0, 0].set_xlabel('MAE')
            axes[0, 0].set_ylabel('Number of Segments')
            axes[0, 0].set_title('Distribution of MAE Across Segments')
            axes[0, 0].grid(True, alpha=0.3)
            
            # R² distribution
            axes[0, 1].hist(segment_df['r2'], bins=30, alpha=0.7, edgecolor='black', color='green')
            axes[0, 1].set_xlabel('R²')
            axes[0, 1].set_ylabel('Number of Segments')
            axes[0, 1].set_title('Distribution of R² Across Segments')
            axes[0, 1].grid(True, alpha=0.3)
            
            # Scatter: Average congestion vs MAE
            axes[1, 0].scatter(segment_df['avg_congestion'], segment_df['mae'], alpha=0.6)
            axes[1, 0].set_xlabel('Average Congestion Level')
            axes[1, 0].set_ylabel('MAE')
            axes[1, 0].set_title('Segment Performance vs Congestion Level')
            axes[1, 0].grid(True, alpha=0.3)
            
            # Sample size vs performance
            axes[1, 1].scatter(segment_df['n_observations'], segment_df['mae'], alpha=0.6)
            axes[1, 1].set_xlabel('Number of Observations')
            axes[1, 1].set_ylabel('MAE')
            axes[1, 1].set_title('Performance vs Data Availability')
            axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(self.reports_dir / 'segment_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        logger.info(f"Saved evaluation plots to {self.reports_dir}")
    
    def create_interactive_dashboard(self, test_df: pd.DataFrame, y_true: np.ndarray,
                                   y_pred: np.ndarray, segment_df: pd.DataFrame) -> None:
        """
        Create interactive dashboard with plotly
        
        Args:
            test_df: Test data
            y_true: True values
            y_pred: Predicted values
            segment_df: Per-segment analysis
        """
        logger.info("Creating interactive dashboard...")
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Predictions vs Actual', 'Error Distribution', 
                          'Segment Performance Map', 'Temporal Patterns'],
            specs=[[{"type": "scatter"}, {"type": "histogram"}],
                   [{"type": "scattermapbox"}, {"type": "bar"}]]
        )
        
        # Prediction scatter
        fig.add_trace(
            go.Scatter(x=y_true, y=y_pred, mode='markers', 
                      name='Predictions', opacity=0.6,
                      marker=dict(size=3)),
            row=1, col=1
        )
        
        # Perfect prediction line
        fig.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                      name='Perfect Prediction', 
                      line=dict(color='red', dash='dash')),
            row=1, col=1
        )
        
        # Error histogram
        errors = np.abs(y_true - y_pred)
        fig.add_trace(
            go.Histogram(x=errors, name='Absolute Errors',
                        nbinsx=50),
            row=1, col=2
        )
        
        # Segment map (if location data available)
        if 'lat' in segment_df.columns and 'lon' in segment_df.columns:
            fig.add_trace(
                go.Scattermapbox(
                    lat=segment_df['lat'],
                    lon=segment_df['lon'],
                    mode='markers',
                    marker=dict(
                        size=10,
                        color=segment_df['mae'],
                        colorscale='Viridis',
                        showscale=True,
                        colorbar=dict(title="MAE")
                    ),
                    text=segment_df['segment_id'],
                    name='Segments'
                ),
                row=2, col=1
            )
        
        # Temporal pattern (if available)
        if 'hour' in test_df.columns:
            hourly_mae = test_df.groupby('hour').apply(
                lambda x: mean_absolute_error(
                    x['congestion_score'] if 'congestion_score' in x.columns else y_true[:len(x)],
                    y_pred[:len(x)]
                )
            ).reset_index()
            hourly_mae.columns = ['hour', 'mae']
            
            fig.add_trace(
                go.Bar(x=hourly_mae['hour'], y=hourly_mae['mae'],
                      name='Hourly MAE'),
                row=2, col=2
            )
        
        # Update layout
        fig.update_layout(
            title_text="Traffic Prediction Model Evaluation Dashboard",
            showlegend=True,
            height=800,
            mapbox=dict(
                style="open-street-map",
                center=dict(lat=40.7, lon=-74),
                zoom=10
            )
        )
        
        # Save interactive plot
        fig.write_html(self.reports_dir / 'interactive_dashboard.html')
        logger.info("Saved interactive dashboard")
    
    def generate_evaluation_report(self, overall_metrics: Dict[str, float],
                                 threshold_df: pd.DataFrame,
                                 segment_df: pd.DataFrame,
                                 temporal_results: Dict[str, pd.DataFrame]) -> str:
        """
        Generate comprehensive evaluation report
        
        Args:
            overall_metrics: Overall performance metrics
            threshold_df: Threshold analysis results
            segment_df: Per-segment analysis
            temporal_results: Temporal analysis results
            
        Returns:
            Report text
        """
        logger.info("Generating evaluation report...")
        
        report_lines = [
            "# Traffic Prediction Model Evaluation Report",
            f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Overall Performance Metrics",
            f"- **Mean Absolute Error (MAE):** {overall_metrics.get('mae', 'N/A'):.4f}",
            f"- **Root Mean Square Error (RMSE):** {overall_metrics.get('rmse', 'N/A'):.4f}",
            f"- **R² Score:** {overall_metrics.get('r2', 'N/A'):.4f}",
            f"- **Mean Absolute Percentage Error (MAPE):** {overall_metrics.get('mape', 'N/A'):.2f}%",
            f"- **Number of Test Samples:** {overall_metrics.get('n_samples', 'N/A'):,}",
            "",
            "## Congestion Threshold Analysis",
            ""
        ]
        
        # Threshold analysis
        for _, row in threshold_df.iterrows():
            report_lines.extend([
                f"### Threshold: {row['threshold']:.1f}",
                f"- Precision: {row['precision']:.3f}",
                f"- Recall: {row['recall']:.3f}",
                f"- F1-Score: {row['f1_score']:.3f}",
                f"- Accuracy: {row['accuracy']:.3f}",
                ""
            ])
        
        # Segment analysis summary
        if not segment_df.empty:
            report_lines.extend([
                "## Segment Analysis Summary",
                f"- **Total Segments Analyzed:** {len(segment_df)}",
                f"- **Best Performing Segment MAE:** {segment_df['mae'].min():.4f}",
                f"- **Worst Performing Segment MAE:** {segment_df['mae'].max():.4f}",
                f"- **Average Segment MAE:** {segment_df['mae'].mean():.4f}",
                f"- **Segments with R² > 0.7:** {len(segment_df[segment_df['r2'] > 0.7])}",
                ""
            ])
        
        # Temporal analysis summary
        if temporal_results:
            report_lines.extend([
                "## Temporal Analysis Summary",
                ""
            ])
            
            if 'hourly' in temporal_results:
                hourly_df = temporal_results['hourly']
                best_hour = hourly_df.loc[hourly_df['mae'].idxmin(), 'hour']
                worst_hour = hourly_df.loc[hourly_df['mae'].idxmax(), 'hour']
                
                report_lines.extend([
                    f"- **Best Performance Hour:** {best_hour}:00 (MAE: {hourly_df['mae'].min():.4f})",
                    f"- **Worst Performance Hour:** {worst_hour}:00 (MAE: {hourly_df['mae'].max():.4f})",
                ])
            
            if 'weekend' in temporal_results:
                weekend_df = temporal_results['weekend']
                weekday_mae = weekend_df[weekend_df['period'] == 'weekday']['mae'].iloc[0]
                weekend_mae = weekend_df[weekend_df['period'] == 'weekend']['mae'].iloc[0]
                
                report_lines.extend([
                    f"- **Weekday MAE:** {weekday_mae:.4f}",
                    f"- **Weekend MAE:** {weekend_mae:.4f}",
                ])
        
        report_text = "\n".join(report_lines)
        
        # Save report
        with open(self.reports_dir / 'evaluation_report.md', 'w') as f:
            f.write(report_text)
        
        return report_text
    
    def run_complete_evaluation(self, test_file: str = 'data/processed/test_features.parquet',
                              models_dir: str = 'models') -> Dict[str, Any]:
        """
        Run complete evaluation pipeline
        
        Args:
            test_file: Path to test data
            models_dir: Directory containing trained models
            
        Returns:
            Dictionary with all evaluation results
        """
        logger.info("Starting complete model evaluation...")
        
        try:
            # Load data and predictions
            test_df, predictions = self.load_test_data_and_predictions(test_file, models_dir)
            
            # Get true values
            y_true = test_df['congestion_score'].values if 'congestion_score' in test_df.columns else None
            
            if y_true is None:
                logger.error("No congestion_score column found in test data")
                raise ValueError("Cannot evaluate without true targets")
            
            # Calculate overall metrics
            overall_metrics = self.calculate_regression_metrics(y_true, predictions)
            
            # Threshold analysis
            threshold_df = self.analyze_congestion_thresholds(y_true, predictions)
            
            # Per-segment analysis
            segment_df = self.analyze_per_segment_performance(test_df, y_true, predictions)
            
            # Temporal analysis
            temporal_results = self.analyze_temporal_performance(test_df, y_true, predictions)
            
            # Create visualizations
            self.create_evaluation_plots(test_df, y_true, predictions, segment_df, temporal_results)
            
            # Create interactive dashboard
            self.create_interactive_dashboard(test_df, y_true, predictions, segment_df)
            
            # Generate report
            report_text = self.generate_evaluation_report(
                overall_metrics, threshold_df, segment_df, temporal_results
            )
            
            # Save detailed results
            results = {
                'overall_metrics': overall_metrics,
                'threshold_analysis': threshold_df.to_dict('records'),
                'segment_analysis_summary': {
                    'n_segments': len(segment_df),
                    'best_mae': segment_df['mae'].min() if not segment_df.empty else None,
                    'worst_mae': segment_df['mae'].max() if not segment_df.empty else None,
                    'avg_mae': segment_df['mae'].mean() if not segment_df.empty else None
                },
                'temporal_analysis_summary': {
                    pattern: df.to_dict('records') for pattern, df in temporal_results.items()
                },
                'evaluation_timestamp': datetime.now().isoformat()
            }
            
            # Save as JSON
            import json
            with open(self.reports_dir / 'evaluation_results.json', 'w') as f:
                json.dump(results, f, indent=2, default=str)
            
            # Save detailed CSVs
            threshold_df.to_csv(self.reports_dir / 'threshold_analysis.csv', index=False)
            if not segment_df.empty:
                segment_df.to_csv(self.reports_dir / 'segment_analysis.csv', index=False)
            
            for pattern, df in temporal_results.items():
                df.to_csv(self.reports_dir / f'temporal_analysis_{pattern}.csv', index=False)
            
            logger.info("Complete evaluation finished successfully!")
            logger.info(f"Overall MAE: {overall_metrics.get('mae', 'N/A'):.4f}")
            logger.info(f"Overall R²: {overall_metrics.get('r2', 'N/A'):.4f}")
            logger.info(f"Reports saved to: {self.reports_dir}")
            
            return results
            
        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            raise


def main():
    """Main function for model evaluation"""
    evaluator = TrafficModelEvaluator()
    results = evaluator.run_complete_evaluation()
    
    print("Model Evaluation Completed!")
    print(f"MAE: {results['overall_metrics'].get('mae', 'N/A'):.4f}")
    print(f"RMSE: {results['overall_metrics'].get('rmse', 'N/A'):.4f}")
    print(f"R²: {results['overall_metrics'].get('r2', 'N/A'):.4f}")
    print(f"Reports available in: reports/")


if __name__ == "__main__":
    main()
