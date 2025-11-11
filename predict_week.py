"""
Script for generating weekly predictions and alerts.
Run this to predict fantasy points for upcoming week and compare with market.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from src.data.nfl_data_collector import NFLDataCollector
from src.models.fantasy_predictor import MultiPositionPredictor
from src.data.projection_scraper import MockProjectionProvider
from src.comparison.projection_comparator import ProjectionComparator
from src.data.database import DatabaseManager
from loguru import logger
import pandas as pd
import argparse


def main(season: int, week: int):
    """
    Generate predictions and alerts for a specific week.

    Args:
        season: NFL season year
        week: Week number
    """
    logger.info(f"Generating predictions for Week {week}, {season}...")

    # Initialize components
    collector = NFLDataCollector()
    predictor = MultiPositionPredictor()
    comparator = ProjectionComparator()
    db_manager = DatabaseManager()
    mock_provider = MockProjectionProvider(season, week)

    # Load trained models
    model_path = "data/models"
    if not Path(model_path).exists():
        logger.error(f"Models not found at {model_path}. Please run train_models.py first.")
        return

    logger.info("Loading trained models...")
    predictor.load_all_models(model_path)

    # Generate predictions for each position
    all_predictions = []

    for position in ['QB', 'RB', 'WR', 'TE']:
        try:
            logger.info(f"\nPredicting for {position}...")

            # Get current season data up to current week
            df = collector.get_player_stats_by_position([season], position)

            if df.empty:
                logger.warning(f"No data available for {position}")
                continue

            # Filter to players who have played recently
            recent_players = df[df['week'] >= max(1, week - 4)]['player_display_name'].unique()

            # For demo purposes, use recent stats as features
            # In production, this would use the latest available data
            latest_stats = df[df['player_display_name'].isin(recent_players)].copy()

            if latest_stats.empty:
                continue

            # Make predictions
            predictions = predictor.predict_for_position(position, latest_stats)

            # Create results DataFrame
            results = pd.DataFrame({
                'player_name': latest_stats['player_display_name'].values,
                'position': position,
                'team': latest_stats['recent_team'].values,
                'predicted_points': predictions
            })

            # Get top players only
            results = results.nlargest(20, 'predicted_points')

            all_predictions.append(results)
            logger.info(f"Generated {len(results)} predictions for {position}")

        except Exception as e:
            logger.error(f"Error predicting for {position}: {e}")
            continue

    if not all_predictions:
        logger.error("No predictions generated. Check your data and models.")
        return

    # Combine all predictions
    predictions_df = pd.concat(all_predictions, ignore_index=True)

    # Save predictions to database
    db_manager.save_predictions(predictions_df, season, week)
    logger.info(f"\n✅ Saved {len(predictions_df)} predictions to database")

    # Get external projections (using mock data for demo)
    logger.info("\nFetching external projections...")
    external_df = mock_provider.get_mock_projections(
        'ALL',
        predictions_df['player_name'].tolist()
    )

    # Save external projections
    db_manager.save_external_projections(external_df, season, week)

    # Generate alerts
    logger.info("\nComparing predictions with market...")
    alerts = comparator.compare_all_players(predictions_df, external_df, week, season)

    if alerts:
        # Save alerts
        db_manager.save_alerts(alerts)

        # Display top alerts
        logger.info("\n" + "="*60)
        logger.info("TOP ALERTS")
        logger.info("="*60)

        top_alerts = comparator.get_top_alerts(alerts, n=10)

        for i, alert in enumerate(top_alerts, 1):
            logger.info(f"\n{i}. {alert}")

        # Display summary
        summary = comparator.generate_alert_summary(alerts)
        logger.info("\n" + "="*60)
        logger.info("ALERT SUMMARY")
        logger.info("="*60)
        logger.info(f"Total Alerts: {summary['total_alerts']}")
        logger.info(f"High Confidence: {summary['high_confidence']}")
        logger.info(f"Medium Confidence: {summary['medium_confidence']}")
        logger.info(f"Low Confidence: {summary['low_confidence']}")
        logger.info(f"Average Difference: {summary['avg_difference']:.2f} pts")
        logger.info(f"Higher than Market: {summary['higher_than_market']}")
        logger.info(f"Lower than Market: {summary['lower_than_market']}")
    else:
        logger.info("\nNo significant differences found.")

    logger.info("\n" + "="*60)
    logger.info("PREDICTION COMPLETE!")
    logger.info("="*60)
    logger.info("\nView results in the dashboard:")
    logger.info("  streamlit run src/dashboard/app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate weekly fantasy predictions')
    parser.add_argument('--season', type=int, default=2024, help='NFL season year')
    parser.add_argument('--week', type=int, default=1, help='Week number')

    args = parser.parse_args()
    main(args.season, args.week)
