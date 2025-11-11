"""
Main script for training ML models on historical NFL data.
Run this script to train position-specific fantasy point prediction models.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from src.data.nfl_data_collector import NFLDataCollector
from src.scoring.fantasy_scorer import FantasyScorer
from src.models.fantasy_predictor import MultiPositionPredictor
from src.data.database import DatabaseManager
from loguru import logger
import pandas as pd


def main():
    """Train models for all positions."""

    logger.info("Starting model training pipeline...")

    # Configuration
    TRAINING_YEARS = [2020, 2021, 2022, 2023]
    POSITIONS = ['QB', 'RB', 'WR', 'TE']
    MODEL_TYPE = 'xgboost'

    # Initialize components
    collector = NFLDataCollector()
    scorer = FantasyScorer()
    db_manager = DatabaseManager()

    logger.info(f"Training models for positions: {POSITIONS}")
    logger.info(f"Using data from years: {TRAINING_YEARS}")

    # Collect and prepare training data for each position
    training_data = {}

    for position in POSITIONS:
        logger.info(f"\n{'='*60}")
        logger.info(f"Preparing data for {position}...")
        logger.info(f"{'='*60}")

        try:
            # Get historical stats for this position
            df = collector.get_player_stats_by_position(TRAINING_YEARS, position)

            if df.empty:
                logger.warning(f"No data available for {position}, skipping...")
                continue

            logger.info(f"Retrieved {len(df)} game records for {position}")

            # Calculate fantasy points using our scoring system
            df = scorer.calculate_points_dataframe(df)

            logger.info(f"Calculated fantasy points for {len(df)} records")

            # Prepare features for ML training
            df = collector.prepare_training_data([2020, 2021, 2022, 2023], position)

            # Filter out records with missing fantasy points
            df = df[df['fantasy_points'].notna() & (df['fantasy_points'] > 0)]

            logger.info(f"Final training set: {len(df)} records")

            training_data[position] = df

        except Exception as e:
            logger.error(f"Error preparing data for {position}: {e}")
            continue

    # Train models
    logger.info(f"\n{'='*60}")
    logger.info("Training ML models...")
    logger.info(f"{'='*60}")

    predictor = MultiPositionPredictor(model_type=MODEL_TYPE)

    try:
        metrics = predictor.train_all_positions(training_data)

        # Display training results
        logger.info("\n" + "="*60)
        logger.info("TRAINING RESULTS")
        logger.info("="*60)

        for position, pos_metrics in metrics.items():
            logger.info(f"\n{position}:")
            logger.info(f"  RMSE: {pos_metrics['rmse']:.2f}")
            logger.info(f"  MAE:  {pos_metrics['mae']:.2f}")
            logger.info(f"  R²:   {pos_metrics['r2']:.3f}")

        # Save models
        model_path = "data/models"
        Path(model_path).mkdir(parents=True, exist_ok=True)

        predictor.save_all_models(model_path)
        logger.info(f"\n✅ Models saved to {model_path}/")

        logger.info("\n" + "="*60)
        logger.info("TRAINING COMPLETE!")
        logger.info("="*60)
        logger.info("\nYou can now:")
        logger.info("1. Run predictions: python predict_week.py")
        logger.info("2. Launch dashboard: streamlit run src/dashboard/app.py")

    except Exception as e:
        logger.error(f"Error during training: {e}")
        raise


if __name__ == "__main__":
    main()
