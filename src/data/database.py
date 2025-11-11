"""
Database module for storing and retrieving predictions, projections, and alerts.
Uses SQLAlchemy for database operations with SQLite.
"""

from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
from typing import List, Optional
import pandas as pd
from loguru import logger
from pathlib import Path


Base = declarative_base()


class Prediction(Base):
    """Model for storing our ML predictions."""
    __tablename__ = 'predictions'

    id = Column(Integer, primary_key=True)
    player_name = Column(String, nullable=False, index=True)
    player_id = Column(String, index=True)
    position = Column(String, nullable=False, index=True)
    team = Column(String)
    season = Column(Integer, nullable=False, index=True)
    week = Column(Integer, nullable=False, index=True)
    predicted_points = Column(Float, nullable=False)
    model_version = Column(String)
    created_at = Column(DateTime, default=datetime.now)


class ExternalProjection(Base):
    """Model for storing external site projections."""
    __tablename__ = 'external_projections'

    id = Column(Integer, primary_key=True)
    player_name = Column(String, nullable=False, index=True)
    position = Column(String, nullable=False)
    season = Column(Integer, nullable=False, index=True)
    week = Column(Integer, nullable=False, index=True)
    source = Column(String, nullable=False)
    projected_points = Column(Float, nullable=False)
    scraped_at = Column(DateTime, default=datetime.now)


class Alert(Base):
    """Model for storing projection alerts."""
    __tablename__ = 'alerts'

    id = Column(Integer, primary_key=True)
    player_name = Column(String, nullable=False, index=True)
    position = Column(String, nullable=False)
    season = Column(Integer, nullable=False, index=True)
    week = Column(Integer, nullable=False, index=True)
    our_prediction = Column(Float, nullable=False)
    market_average = Column(Float, nullable=False)
    difference = Column(Float, nullable=False)
    percent_difference = Column(Float)
    confidence = Column(String, nullable=False)
    external_projections = Column(JSON)
    created_at = Column(DateTime, default=datetime.now)


class ActualPerformance(Base):
    """Model for storing actual player performance for validation."""
    __tablename__ = 'actual_performance'

    id = Column(Integer, primary_key=True)
    player_name = Column(String, nullable=False, index=True)
    player_id = Column(String, index=True)
    position = Column(String, nullable=False)
    season = Column(Integer, nullable=False, index=True)
    week = Column(Integer, nullable=False, index=True)
    actual_points = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.now)


class DatabaseManager:
    """Manages database connections and operations."""

    def __init__(self, db_path: str = "data/fantasy_predictions.db"):
        """
        Initialize database manager.

        Args:
            db_path: Path to SQLite database file
        """
        # Ensure data directory exists
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        self.db_path = db_path
        self.engine = create_engine(f'sqlite:///{db_path}')
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
        logger.info(f"Database initialized at {db_path}")

    def save_predictions(self, predictions_df: pd.DataFrame, season: int, week: int, model_version: str = "v1.0"):
        """
        Save predictions to database.

        Args:
            predictions_df: DataFrame with predictions
            season: Season year
            week: Week number
            model_version: Version identifier for the model
        """
        session = self.Session()
        try:
            for _, row in predictions_df.iterrows():
                prediction = Prediction(
                    player_name=row['player_name'],
                    player_id=row.get('player_id', ''),
                    position=row['position'],
                    team=row.get('team', ''),
                    season=season,
                    week=week,
                    predicted_points=row['predicted_points'],
                    model_version=model_version
                )
                session.add(prediction)

            session.commit()
            logger.info(f"Saved {len(predictions_df)} predictions for Week {week}")
        except Exception as e:
            session.rollback()
            logger.error(f"Error saving predictions: {e}")
            raise
        finally:
            session.close()

    def save_external_projections(self, projections_df: pd.DataFrame, season: int, week: int):
        """
        Save external projections to database.

        Args:
            projections_df: DataFrame with external projections
            season: Season year
            week: Week number
        """
        session = self.Session()
        try:
            for _, row in projections_df.iterrows():
                projection = ExternalProjection(
                    player_name=row['player_name'],
                    position=row['position'],
                    season=season,
                    week=week,
                    source=row['source'],
                    projected_points=row['projected_points']
                )
                session.add(projection)

            session.commit()
            logger.info(f"Saved {len(projections_df)} external projections")
        except Exception as e:
            session.rollback()
            logger.error(f"Error saving external projections: {e}")
            raise
        finally:
            session.close()

    def save_alerts(self, alerts: List):
        """
        Save alerts to database.

        Args:
            alerts: List of ProjectionAlert objects
        """
        session = self.Session()
        try:
            for alert in alerts:
                db_alert = Alert(
                    player_name=alert.player_name,
                    position=alert.position,
                    season=alert.season,
                    week=alert.week,
                    our_prediction=alert.our_prediction,
                    market_average=alert.market_average,
                    difference=alert.difference,
                    percent_difference=alert.percent_difference,
                    confidence=alert.confidence,
                    external_projections=alert.external_projections
                )
                session.add(db_alert)

            session.commit()
            logger.info(f"Saved {len(alerts)} alerts")
        except Exception as e:
            session.rollback()
            logger.error(f"Error saving alerts: {e}")
            raise
        finally:
            session.close()

    def get_predictions(self, season: int, week: int, position: Optional[str] = None) -> pd.DataFrame:
        """
        Retrieve predictions from database.

        Args:
            season: Season year
            week: Week number
            position: Optional position filter

        Returns:
            DataFrame with predictions
        """
        session = self.Session()
        try:
            query = session.query(Prediction).filter(
                Prediction.season == season,
                Prediction.week == week
            )

            if position:
                query = query.filter(Prediction.position == position)

            predictions = query.all()

            df = pd.DataFrame([{
                'player_name': p.player_name,
                'position': p.position,
                'team': p.team,
                'predicted_points': p.predicted_points,
                'created_at': p.created_at
            } for p in predictions])

            return df
        finally:
            session.close()

    def get_alerts(self, season: int, week: int, min_confidence: str = 'low') -> pd.DataFrame:
        """
        Retrieve alerts from database.

        Args:
            season: Season year
            week: Week number
            min_confidence: Minimum confidence level

        Returns:
            DataFrame with alerts
        """
        session = self.Session()
        try:
            confidence_order = {'low': 0, 'medium': 1, 'high': 2}
            min_conf = confidence_order[min_confidence]

            alerts = session.query(Alert).filter(
                Alert.season == season,
                Alert.week == week
            ).all()

            # Filter by confidence
            filtered_alerts = [
                a for a in alerts
                if confidence_order[a.confidence] >= min_conf
            ]

            df = pd.DataFrame([{
                'player_name': a.player_name,
                'position': a.position,
                'our_prediction': a.our_prediction,
                'market_average': a.market_average,
                'difference': a.difference,
                'confidence': a.confidence,
                'created_at': a.created_at
            } for a in filtered_alerts])

            return df
        finally:
            session.close()

    def get_historical_accuracy(self, position: Optional[str] = None) -> pd.DataFrame:
        """
        Calculate prediction accuracy by comparing with actual performance.

        Args:
            position: Optional position filter

        Returns:
            DataFrame with accuracy metrics
        """
        session = self.Session()
        try:
            # This would join predictions with actual performance
            # For now, returns a placeholder
            logger.info("Historical accuracy calculation would be implemented here")
            return pd.DataFrame()
        finally:
            session.close()
