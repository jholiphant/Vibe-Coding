"""
Machine Learning model for predicting NFL fantasy points.
Uses ensemble methods (XGBoost, LightGBM) for position-specific predictions.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any, Optional
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import pickle
from pathlib import Path
from loguru import logger


class FantasyPointPredictor:
    """ML model for predicting fantasy points by position."""

    def __init__(self, position: str, model_type: str = "xgboost"):
        """
        Initialize the predictor.

        Args:
            position: Player position (QB, RB, WR, TE)
            model_type: Type of model ("xgboost", "lightgbm", "ensemble")
        """
        self.position = position
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.is_trained = False

    def get_feature_columns(self, position: str) -> list:
        """
        Get relevant feature columns for each position.

        Args:
            position: Player position

        Returns:
            List of feature column names
        """
        base_features = [
            'season', 'week', 'game_location'  # home/away
        ]

        position_features = {
            'QB': [
                'completions', 'attempts', 'passing_yards', 'passing_tds',
                'interceptions', 'sacks', 'rushing_attempts', 'rushing_yards',
                'rushing_tds', 'completions_avg_3', 'attempts_avg_3',
                'passing_yards_avg_3', 'passing_tds_avg_3', 'interceptions_avg_3'
            ],
            'RB': [
                'carries', 'rushing_yards', 'rushing_tds', 'targets',
                'receptions', 'receiving_yards', 'receiving_tds',
                'carries_avg_3', 'rushing_yards_avg_3', 'rushing_tds_avg_3',
                'targets_avg_3', 'receptions_avg_3', 'receiving_yards_avg_3'
            ],
            'WR': [
                'targets', 'receptions', 'receiving_yards', 'receiving_tds',
                'targets_avg_3', 'receptions_avg_3', 'receiving_yards_avg_3',
                'receiving_tds_avg_3'
            ],
            'TE': [
                'targets', 'receptions', 'receiving_yards', 'receiving_tds',
                'targets_avg_3', 'receptions_avg_3', 'receiving_yards_avg_3',
                'receiving_tds_avg_3'
            ]
        }

        return base_features + position_features.get(position, [])

    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features and target variable from raw data.

        Args:
            df: DataFrame with player statistics

        Returns:
            Tuple of (features DataFrame, target Series)
        """
        df = df.copy()

        # Get position-specific features
        self.feature_columns = self.get_feature_columns(self.position)

        # Filter to include only existing columns
        available_features = [col for col in self.feature_columns if col in df.columns]

        # Handle categorical variables
        if 'game_location' in df.columns:
            df['game_location'] = df['game_location'].map({'Home': 1, 'Away': 0}).fillna(0)

        # Fill NaN values
        X = df[available_features].fillna(0)
        y = df['fantasy_points']

        self.feature_columns = available_features
        return X, y

    def train(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Dict[str, float]:
        """
        Train the fantasy points prediction model.

        Args:
            df: Training data with features and fantasy_points target
            test_size: Proportion of data to use for testing
            random_state: Random seed for reproducibility

        Returns:
            Dictionary with training metrics
        """
        logger.info(f"Training {self.model_type} model for position {self.position}")

        # Prepare features
        X, y = self.prepare_features(df)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Train model based on type
        if self.model_type == "xgboost":
            self.model = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state,
                objective='reg:squarederror'
            )
            self.model.fit(
                X_train_scaled, y_train,
                eval_set=[(X_test_scaled, y_test)],
                verbose=False
            )

        elif self.model_type == "lightgbm":
            self.model = lgb.LGBMRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state
            )
            self.model.fit(
                X_train_scaled, y_train,
                eval_set=[(X_test_scaled, y_test)],
                callbacks=[lgb.log_evaluation(0)]
            )

        # Make predictions
        y_pred = self.model.predict(X_test_scaled)

        # Calculate metrics
        metrics = {
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred)
        }

        logger.info(f"Model trained - RMSE: {metrics['rmse']:.2f}, MAE: {metrics['mae']:.2f}, R²: {metrics['r2']:.3f}")

        self.is_trained = True
        return metrics

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict fantasy points for given player data.

        Args:
            df: DataFrame with player features

        Returns:
            Array of predicted fantasy points
        """
        if not self.is_trained or self.model is None:
            raise ValueError("Model must be trained before making predictions")

        # Prepare features
        X = df[self.feature_columns].fillna(0)
        X_scaled = self.scaler.transform(X)

        # Make predictions
        predictions = self.model.predict(X_scaled)
        return predictions

    def predict_single(self, player_data: Dict[str, Any]) -> float:
        """
        Predict fantasy points for a single player.

        Args:
            player_data: Dictionary with player features

        Returns:
            Predicted fantasy points
        """
        df = pd.DataFrame([player_data])
        prediction = self.predict(df)[0]
        return round(prediction, 2)

    def get_feature_importance(self, top_n: int = 10) -> pd.DataFrame:
        """
        Get feature importance from the trained model.

        Args:
            top_n: Number of top features to return

        Returns:
            DataFrame with feature importances
        """
        if not self.is_trained or self.model is None:
            raise ValueError("Model must be trained first")

        if hasattr(self.model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)

            return importance_df.head(top_n)
        else:
            raise ValueError("Model does not support feature importance")

    def save_model(self, path: str):
        """
        Save the trained model to disk.

        Args:
            path: File path to save the model
        """
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")

        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'position': self.position,
            'model_type': self.model_type
        }

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)

        logger.info(f"Model saved to {path}")

    def load_model(self, path: str):
        """
        Load a trained model from disk.

        Args:
            path: File path to load the model from
        """
        with open(path, 'rb') as f:
            model_data = pickle.load(f)

        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        self.position = model_data['position']
        self.model_type = model_data['model_type']
        self.is_trained = True

        logger.info(f"Model loaded from {path}")


class MultiPositionPredictor:
    """Manages multiple position-specific predictors."""

    def __init__(self, model_type: str = "xgboost"):
        """
        Initialize multi-position predictor.

        Args:
            model_type: Type of model to use for all positions
        """
        self.model_type = model_type
        self.predictors: Dict[str, FantasyPointPredictor] = {}
        self.positions = ['QB', 'RB', 'WR', 'TE']

    def train_all_positions(self, training_data: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, float]]:
        """
        Train models for all positions.

        Args:
            training_data: Dictionary mapping position to training DataFrame

        Returns:
            Dictionary of metrics for each position
        """
        all_metrics = {}

        for position in self.positions:
            if position in training_data:
                logger.info(f"Training model for {position}")
                predictor = FantasyPointPredictor(position, self.model_type)
                metrics = predictor.train(training_data[position])
                self.predictors[position] = predictor
                all_metrics[position] = metrics

        return all_metrics

    def predict_for_position(self, position: str, df: pd.DataFrame) -> np.ndarray:
        """
        Predict fantasy points for a specific position.

        Args:
            position: Player position
            df: DataFrame with player features

        Returns:
            Array of predictions
        """
        if position not in self.predictors:
            raise ValueError(f"No trained model for position {position}")

        return self.predictors[position].predict(df)

    def save_all_models(self, base_path: str):
        """
        Save all trained models.

        Args:
            base_path: Base directory path for saving models
        """
        for position, predictor in self.predictors.items():
            path = f"{base_path}/{position}_model.pkl"
            predictor.save_model(path)

    def load_all_models(self, base_path: str):
        """
        Load all position models.

        Args:
            base_path: Base directory path containing saved models
        """
        for position in self.positions:
            path = f"{base_path}/{position}_model.pkl"
            if Path(path).exists():
                predictor = FantasyPointPredictor(position, self.model_type)
                predictor.load_model(path)
                self.predictors[position] = predictor
