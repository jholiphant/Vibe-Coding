"""
NFL data collection module using nfl_data_py library.
Fetches player stats, game data, and other relevant information.
"""

import nfl_data_py as nfl
import pandas as pd
from typing import List, Optional
from loguru import logger


class NFLDataCollector:
    """Collects NFL player statistics and game data."""

    def __init__(self):
        """Initialize the data collector."""
        self.current_season = 2024

    def get_weekly_stats(self, years: List[int], stat_type: str = "weekly") -> pd.DataFrame:
        """
        Fetch weekly player statistics.

        Args:
            years: List of years to fetch data for
            stat_type: Type of stats ("weekly", "seasonal")

        Returns:
            DataFrame with player statistics
        """
        try:
            logger.info(f"Fetching {stat_type} stats for years: {years}")
            df = nfl.import_weekly_data(years=years)
            return df
        except Exception as e:
            logger.error(f"Error fetching weekly stats: {e}")
            raise

    def get_seasonal_stats(self, years: List[int]) -> pd.DataFrame:
        """
        Fetch seasonal player statistics.

        Args:
            years: List of years to fetch data for

        Returns:
            DataFrame with seasonal player statistics
        """
        try:
            logger.info(f"Fetching seasonal stats for years: {years}")
            df = nfl.import_seasonal_data(years=years)
            return df
        except Exception as e:
            logger.error(f"Error fetching seasonal stats: {e}")
            raise

    def get_roster_data(self, years: List[int]) -> pd.DataFrame:
        """
        Fetch roster data including player positions and team info.

        Args:
            years: List of years to fetch data for

        Returns:
            DataFrame with roster information
        """
        try:
            logger.info(f"Fetching roster data for years: {years}")
            df = nfl.import_seasonal_rosters(years=years)
            return df
        except Exception as e:
            logger.error(f"Error fetching roster data: {e}")
            raise

    def get_schedule(self, years: List[int]) -> pd.DataFrame:
        """
        Fetch NFL schedule data including matchups.

        Args:
            years: List of years to fetch data for

        Returns:
            DataFrame with schedule information
        """
        try:
            logger.info(f"Fetching schedule for years: {years}")
            df = nfl.import_schedules(years=years)
            return df
        except Exception as e:
            logger.error(f"Error fetching schedule: {e}")
            raise

    def get_player_stats_by_position(
        self,
        years: List[int],
        position: str
    ) -> pd.DataFrame:
        """
        Get player statistics filtered by position.

        Args:
            years: List of years to fetch data for
            position: Player position (QB, RB, WR, TE, K)

        Returns:
            DataFrame with position-specific player statistics
        """
        try:
            df = self.get_weekly_stats(years)
            position_df = df[df['position'] == position].copy()
            logger.info(f"Fetched {len(position_df)} records for position {position}")
            return position_df
        except Exception as e:
            logger.error(f"Error fetching stats for position {position}: {e}")
            raise

    def get_current_week_matchups(self, season: int, week: int) -> pd.DataFrame:
        """
        Get matchups for a specific week.

        Args:
            season: NFL season year
            week: Week number

        Returns:
            DataFrame with matchup information
        """
        try:
            schedule = self.get_schedule([season])
            week_schedule = schedule[schedule['week'] == week].copy()
            logger.info(f"Fetched {len(week_schedule)} matchups for Week {week}")
            return week_schedule
        except Exception as e:
            logger.error(f"Error fetching matchups for Week {week}: {e}")
            raise

    def prepare_training_data(
        self,
        years: List[int],
        position: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Prepare comprehensive training data with features for ML model.

        Args:
            years: List of years to fetch data for
            position: Optional position filter

        Returns:
            DataFrame ready for ML model training
        """
        try:
            logger.info("Preparing training data...")

            # Get weekly stats
            df = self.get_weekly_stats(years)

            if position:
                df = df[df['position'] == position].copy()

            # Add rolling averages for key stats
            df = df.sort_values(['player_id', 'season', 'week'])

            # Calculate rolling averages (last 3 games)
            rolling_cols = [
                'completions', 'attempts', 'passing_yards', 'passing_tds',
                'interceptions', 'carries', 'rushing_yards', 'rushing_tds',
                'receptions', 'targets', 'receiving_yards', 'receiving_tds'
            ]

            for col in rolling_cols:
                if col in df.columns:
                    df[f'{col}_avg_3'] = df.groupby('player_id')[col].transform(
                        lambda x: x.rolling(window=3, min_periods=1).mean()
                    )

            logger.info(f"Training data prepared: {len(df)} records")
            return df

        except Exception as e:
            logger.error(f"Error preparing training data: {e}")
            raise
