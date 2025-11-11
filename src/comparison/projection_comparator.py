"""
Projection comparison engine that identifies significant differences
between our ML predictions and external fantasy site projections.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from loguru import logger
import sys
sys.path.append('/Users/johnhenryoliphant/Documents/GitHub/Vibe-Coding')
from config.scoring_config import ALERT_THRESHOLD


@dataclass
class ProjectionAlert:
    """Represents an alert for a significant projection difference."""
    player_name: str
    position: str
    our_prediction: float
    market_average: float
    difference: float
    percent_difference: float
    confidence: str  # 'high', 'medium', 'low'
    external_projections: Dict[str, float]
    week: int
    season: int

    def __str__(self) -> str:
        """String representation of the alert."""
        direction = "HIGHER" if self.difference > 0 else "LOWER"
        return (
            f"🚨 {self.player_name} ({self.position}) - Week {self.week}\n"
            f"   Our Prediction: {self.our_prediction:.2f} pts\n"
            f"   Market Average: {self.market_average:.2f} pts\n"
            f"   Difference: {self.difference:+.2f} pts ({self.percent_difference:+.1f}%) {direction}\n"
            f"   Confidence: {self.confidence.upper()}"
        )


class ProjectionComparator:
    """Compares our predictions with external projections and generates alerts."""

    def __init__(self, alert_threshold: float = ALERT_THRESHOLD):
        """
        Initialize the comparator.

        Args:
            alert_threshold: Minimum point difference to trigger an alert
        """
        self.alert_threshold = alert_threshold

    def calculate_market_average(
        self,
        external_projections: Dict[str, float]
    ) -> Tuple[float, float]:
        """
        Calculate average and standard deviation of external projections.

        Args:
            external_projections: Dictionary mapping source name to projection

        Returns:
            Tuple of (average, standard_deviation)
        """
        if not external_projections:
            return 0.0, 0.0

        values = list(external_projections.values())
        avg = np.mean(values)
        std = np.std(values) if len(values) > 1 else 0.0

        return avg, std

    def calculate_confidence(
        self,
        difference: float,
        market_std: float
    ) -> str:
        """
        Determine confidence level of the projection difference.

        Args:
            difference: Absolute difference between our prediction and market
            market_std: Standard deviation of market projections

        Returns:
            Confidence level: 'high', 'medium', or 'low'
        """
        abs_diff = abs(difference)

        # If market has low agreement (high std), confidence is lower
        if market_std > 3.0:
            if abs_diff > 7.0:
                return 'high'
            elif abs_diff > 4.0:
                return 'medium'
            else:
                return 'low'
        else:
            # Market has good agreement
            if abs_diff > 5.0:
                return 'high'
            elif abs_diff > 3.0:
                return 'medium'
            else:
                return 'low'

    def compare_single_player(
        self,
        player_name: str,
        position: str,
        our_prediction: float,
        external_projections: Dict[str, float],
        week: int,
        season: int
    ) -> Optional[ProjectionAlert]:
        """
        Compare our prediction with external projections for a single player.

        Args:
            player_name: Player name
            position: Player position
            our_prediction: Our ML model's prediction
            external_projections: Dict of external source projections
            week: Week number
            season: Season year

        Returns:
            ProjectionAlert if difference exceeds threshold, else None
        """
        if not external_projections:
            logger.warning(f"No external projections available for {player_name}")
            return None

        # Calculate market statistics
        market_avg, market_std = self.calculate_market_average(external_projections)

        # Calculate difference
        difference = our_prediction - market_avg
        percent_diff = (difference / market_avg * 100) if market_avg > 0 else 0

        # Check if difference exceeds threshold
        if abs(difference) >= self.alert_threshold:
            confidence = self.calculate_confidence(difference, market_std)

            alert = ProjectionAlert(
                player_name=player_name,
                position=position,
                our_prediction=our_prediction,
                market_average=market_avg,
                difference=difference,
                percent_difference=percent_diff,
                confidence=confidence,
                external_projections=external_projections,
                week=week,
                season=season
            )

            logger.info(f"Alert generated for {player_name}: {difference:+.2f} pts difference")
            return alert

        return None

    def compare_all_players(
        self,
        predictions_df: pd.DataFrame,
        external_df: pd.DataFrame,
        week: int,
        season: int
    ) -> List[ProjectionAlert]:
        """
        Compare predictions for all players and generate alerts.

        Args:
            predictions_df: DataFrame with our predictions (columns: player_name, position, predicted_points)
            external_df: DataFrame with external projections (columns: player_name, source, projected_points)
            week: Week number
            season: Season year

        Returns:
            List of ProjectionAlert objects
        """
        alerts = []

        # Pivot external projections to get one row per player
        if not external_df.empty:
            external_pivot = external_df.pivot_table(
                index='player_name',
                columns='source',
                values='projected_points',
                aggfunc='first'
            )
        else:
            logger.warning("No external projections to compare")
            return alerts

        # Compare each player
        for _, row in predictions_df.iterrows():
            player_name = row['player_name']
            position = row['position']
            our_prediction = row['predicted_points']

            # Get external projections for this player
            if player_name in external_pivot.index:
                external_projs = external_pivot.loc[player_name].dropna().to_dict()

                alert = self.compare_single_player(
                    player_name=player_name,
                    position=position,
                    our_prediction=our_prediction,
                    external_projections=external_projs,
                    week=week,
                    season=season
                )

                if alert:
                    alerts.append(alert)

        logger.info(f"Generated {len(alerts)} alerts out of {len(predictions_df)} players")
        return alerts

    def filter_alerts(
        self,
        alerts: List[ProjectionAlert],
        min_confidence: str = 'low',
        positions: Optional[List[str]] = None,
        min_difference: Optional[float] = None
    ) -> List[ProjectionAlert]:
        """
        Filter alerts based on criteria.

        Args:
            alerts: List of alerts to filter
            min_confidence: Minimum confidence level ('low', 'medium', 'high')
            positions: List of positions to include (None = all)
            min_difference: Minimum absolute difference threshold

        Returns:
            Filtered list of alerts
        """
        confidence_order = {'low': 0, 'medium': 1, 'high': 2}
        min_conf_value = confidence_order[min_confidence]

        filtered = alerts

        # Filter by confidence
        filtered = [
            a for a in filtered
            if confidence_order[a.confidence] >= min_conf_value
        ]

        # Filter by position
        if positions:
            filtered = [a for a in filtered if a.position in positions]

        # Filter by minimum difference
        if min_difference:
            filtered = [a for a in filtered if abs(a.difference) >= min_difference]

        return filtered

    def get_top_alerts(
        self,
        alerts: List[ProjectionAlert],
        n: int = 10,
        sort_by: str = 'difference'
    ) -> List[ProjectionAlert]:
        """
        Get top N alerts sorted by specified criteria.

        Args:
            alerts: List of alerts
            n: Number of alerts to return
            sort_by: Sorting criteria ('difference', 'percent_difference', 'confidence')

        Returns:
            Top N alerts
        """
        if sort_by == 'difference':
            sorted_alerts = sorted(alerts, key=lambda x: abs(x.difference), reverse=True)
        elif sort_by == 'percent_difference':
            sorted_alerts = sorted(alerts, key=lambda x: abs(x.percent_difference), reverse=True)
        elif sort_by == 'confidence':
            confidence_order = {'low': 0, 'medium': 1, 'high': 2}
            sorted_alerts = sorted(
                alerts,
                key=lambda x: (confidence_order[x.confidence], abs(x.difference)),
                reverse=True
            )
        else:
            sorted_alerts = alerts

        return sorted_alerts[:n]

    def generate_alert_summary(self, alerts: List[ProjectionAlert]) -> Dict:
        """
        Generate summary statistics for alerts.

        Args:
            alerts: List of alerts

        Returns:
            Dictionary with summary statistics
        """
        if not alerts:
            return {
                'total_alerts': 0,
                'avg_difference': 0.0,
                'max_difference': 0.0,
                'high_confidence': 0,
                'medium_confidence': 0,
                'low_confidence': 0,
                'positions': {}
            }

        differences = [abs(a.difference) for a in alerts]
        confidence_counts = {
            'high': sum(1 for a in alerts if a.confidence == 'high'),
            'medium': sum(1 for a in alerts if a.confidence == 'medium'),
            'low': sum(1 for a in alerts if a.confidence == 'low')
        }

        positions = {}
        for alert in alerts:
            positions[alert.position] = positions.get(alert.position, 0) + 1

        return {
            'total_alerts': len(alerts),
            'avg_difference': np.mean(differences),
            'max_difference': np.max(differences),
            'high_confidence': confidence_counts['high'],
            'medium_confidence': confidence_counts['medium'],
            'low_confidence': confidence_counts['low'],
            'positions': positions,
            'higher_than_market': sum(1 for a in alerts if a.difference > 0),
            'lower_than_market': sum(1 for a in alerts if a.difference < 0)
        }
