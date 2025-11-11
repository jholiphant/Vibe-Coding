"""
Fantasy points calculator for different positions using Half-PPR scoring.
"""

import pandas as pd
from typing import Dict, Any
import sys
sys.path.append('/Users/johnhenryoliphant/Documents/GitHub/Vibe-Coding')
from config.scoring_config import SCORING_CONFIG


class FantasyScorer:
    """Calculate fantasy points based on player statistics and position."""

    def __init__(self, scoring_config: Dict[str, Dict[str, float]] = None):
        """
        Initialize the fantasy scorer.

        Args:
            scoring_config: Optional custom scoring configuration.
                          Defaults to Half-PPR from config.
        """
        self.scoring_config = scoring_config or SCORING_CONFIG

    def calculate_qb_points(self, stats: Dict[str, Any]) -> float:
        """
        Calculate fantasy points for a QB.

        Args:
            stats: Dictionary with QB statistics

        Returns:
            Total fantasy points
        """
        config = self.scoring_config["QB"]
        points = 0.0

        points += stats.get('passing_yards', 0) * config['passing_yards']
        points += stats.get('passing_tds', 0) * config['passing_td']
        points += stats.get('interceptions', 0) * config['interception']
        points += stats.get('rushing_yards', 0) * config['rushing_yards']
        points += stats.get('rushing_tds', 0) * config['rushing_td']
        points += stats.get('fumbles_lost', 0) * config['fumble_lost']
        points += stats.get('two_point_conversions', 0) * config['two_point_conversion']

        return round(points, 2)

    def calculate_rb_points(self, stats: Dict[str, Any]) -> float:
        """
        Calculate fantasy points for a RB.

        Args:
            stats: Dictionary with RB statistics

        Returns:
            Total fantasy points
        """
        config = self.scoring_config["RB"]
        points = 0.0

        points += stats.get('rushing_yards', 0) * config['rushing_yards']
        points += stats.get('rushing_tds', 0) * config['rushing_td']
        points += stats.get('receptions', 0) * config['reception']
        points += stats.get('receiving_yards', 0) * config['receiving_yards']
        points += stats.get('receiving_tds', 0) * config['receiving_td']
        points += stats.get('fumbles_lost', 0) * config['fumble_lost']
        points += stats.get('two_point_conversions', 0) * config['two_point_conversion']

        return round(points, 2)

    def calculate_wr_points(self, stats: Dict[str, Any]) -> float:
        """
        Calculate fantasy points for a WR.

        Args:
            stats: Dictionary with WR statistics

        Returns:
            Total fantasy points
        """
        config = self.scoring_config["WR"]
        points = 0.0

        points += stats.get('receptions', 0) * config['reception']
        points += stats.get('receiving_yards', 0) * config['receiving_yards']
        points += stats.get('receiving_tds', 0) * config['receiving_td']
        points += stats.get('rushing_yards', 0) * config['rushing_yards']
        points += stats.get('rushing_tds', 0) * config['rushing_td']
        points += stats.get('fumbles_lost', 0) * config['fumble_lost']
        points += stats.get('two_point_conversions', 0) * config['two_point_conversion']

        return round(points, 2)

    def calculate_te_points(self, stats: Dict[str, Any]) -> float:
        """
        Calculate fantasy points for a TE.

        Args:
            stats: Dictionary with TE statistics

        Returns:
            Total fantasy points
        """
        config = self.scoring_config["TE"]
        points = 0.0

        points += stats.get('receptions', 0) * config['reception']
        points += stats.get('receiving_yards', 0) * config['receiving_yards']
        points += stats.get('receiving_tds', 0) * config['receiving_td']
        points += stats.get('rushing_yards', 0) * config['rushing_yards']
        points += stats.get('rushing_tds', 0) * config['rushing_td']
        points += stats.get('fumbles_lost', 0) * config['fumble_lost']
        points += stats.get('two_point_conversions', 0) * config['two_point_conversion']

        return round(points, 2)

    def calculate_k_points(self, stats: Dict[str, Any]) -> float:
        """
        Calculate fantasy points for a K (Kicker).

        Args:
            stats: Dictionary with Kicker statistics

        Returns:
            Total fantasy points
        """
        config = self.scoring_config["K"]
        points = 0.0

        points += stats.get('fg_made_0_39', 0) * config['fg_made_0_39']
        points += stats.get('fg_made_40_49', 0) * config['fg_made_40_49']
        points += stats.get('fg_made_50_plus', 0) * config['fg_made_50_plus']
        points += stats.get('fg_missed', 0) * config['fg_missed']
        points += stats.get('extra_point_made', 0) * config['extra_point_made']
        points += stats.get('extra_point_missed', 0) * config['extra_point_missed']

        return round(points, 2)

    def calculate_points(self, stats: Dict[str, Any], position: str) -> float:
        """
        Calculate fantasy points for any position.

        Args:
            stats: Dictionary with player statistics
            position: Player position (QB, RB, WR, TE, K, DEF)

        Returns:
            Total fantasy points
        """
        position_calculators = {
            'QB': self.calculate_qb_points,
            'RB': self.calculate_rb_points,
            'WR': self.calculate_wr_points,
            'TE': self.calculate_te_points,
            'K': self.calculate_k_points,
        }

        calculator = position_calculators.get(position)
        if calculator:
            return calculator(stats)
        else:
            raise ValueError(f"Unsupported position: {position}")

    def calculate_points_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate fantasy points for all players in a DataFrame.

        Args:
            df: DataFrame with player statistics and 'position' column

        Returns:
            DataFrame with added 'fantasy_points' column
        """
        df = df.copy()

        def calc_row_points(row):
            try:
                return self.calculate_points(row.to_dict(), row['position'])
            except (ValueError, KeyError):
                return 0.0

        df['fantasy_points'] = df.apply(calc_row_points, axis=1)
        return df
