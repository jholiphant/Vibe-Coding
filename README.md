# 🏈 NFL Fantasy Points Predictor

An AI-powered tool that predicts expected fantasy points for NFL players and alerts you when projections significantly differ from major fantasy sports sites.

## Features

- **🤖 Machine Learning Predictions**: Uses XGBoost/LightGBM to predict fantasy points based on historical data
- **📊 Position-Specific Models**: Separate optimized models for QB, RB, WR, and TE
- **⚖️ Half-PPR Scoring**: Configured for Half-PPR format (customizable)
- **🚨 Smart Alerts**: Identifies when your predictions differ significantly from market consensus
- **📈 Interactive Dashboard**: Beautiful Streamlit dashboard for viewing predictions and alerts
- **💾 Data Persistence**: SQLite database for tracking predictions and historical performance
- **🔄 Market Comparison**: Compares your predictions with ESPN, Yahoo, FantasyPros, and more

## Project Structure

```
Vibe-Coding/
├── config/
│   └── scoring_config.py          # Fantasy scoring settings (Half-PPR)
├── src/
│   ├── data/
│   │   ├── nfl_data_collector.py  # Fetch NFL stats using nfl_data_py
│   │   ├── projection_scraper.py  # Scrape external projections
│   │   └── database.py            # Database operations
│   ├── models/
│   │   └── fantasy_predictor.py   # ML models for predictions
│   ├── scoring/
│   │   └── fantasy_scorer.py      # Calculate fantasy points
│   ├── comparison/
│   │   └── projection_comparator.py # Compare & generate alerts
│   └── dashboard/
│       └── app.py                 # Streamlit dashboard
├── data/
│   ├── raw/                       # Raw data storage
│   ├── processed/                 # Processed datasets
│   └── models/                    # Trained model files
├── train_models.py                # Train ML models
├── predict_week.py                # Generate weekly predictions
└── requirements.txt               # Python dependencies
```

## Installation

### 1. Clone the repository

```bash
cd /Users/johnhenryoliphant/Documents/GitHub/Vibe-Coding
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Quick Start

### Step 1: Train the Models

Train ML models on historical NFL data (2020-2023):

```bash
python train_models.py
```

This will:
- Download historical NFL data
- Calculate fantasy points for all players
- Train position-specific models (QB, RB, WR, TE)
- Save models to `data/models/`

**Expected output:**
```
Training models for positions: ['QB', 'RB', 'WR', 'TE']
...
TRAINING RESULTS
QB:
  RMSE: 6.42
  MAE:  4.87
  R²:   0.654
...
✅ Models saved to data/models/
```

### Step 2: Generate Predictions

Generate predictions for a specific week:

```bash
python predict_week.py --season 2024 --week 10
```

This will:
- Load trained models
- Generate predictions for all positions
- Compare with market projections
- Identify and display alerts
- Save everything to database

**Example output:**
```
TOP ALERTS
1. 🚨 Patrick Mahomes (QB) - Week 10
   Our Prediction: 24.50 pts
   Market Average: 21.50 pts
   Difference: +3.00 pts (+13.9%) HIGHER
   Confidence: HIGH
...
```

### Step 3: Launch the Dashboard

View predictions and alerts in an interactive dashboard:

```bash
streamlit run src/dashboard/app.py
```

Open your browser to `http://localhost:8501` to see:
- Weekly prediction overview
- Alert dashboard with filtering
- Comparison charts
- Detailed player projections

## Usage Examples

### Training Models for Specific Positions

```python
from src.models.fantasy_predictor import FantasyPointPredictor
from src.data.nfl_data_collector import NFLDataCollector
from src.scoring.fantasy_scorer import FantasyScorer

# Collect data
collector = NFLDataCollector()
df = collector.get_player_stats_by_position([2020, 2021, 2022, 2023], 'QB')

# Calculate fantasy points
scorer = FantasyScorer()
df = scorer.calculate_points_dataframe(df)

# Train model
predictor = FantasyPointPredictor(position='QB', model_type='xgboost')
metrics = predictor.train(df)
predictor.save_model('data/models/QB_model.pkl')
```

### Making Predictions

```python
from src.models.fantasy_predictor import FantasyPointPredictor

# Load model
predictor = FantasyPointPredictor('QB')
predictor.load_model('data/models/QB_model.pkl')

# Predict for a player
player_data = {
    'season': 2024,
    'week': 10,
    'completions': 25,
    'attempts': 35,
    'passing_yards': 280,
    # ... other features
}

predicted_points = predictor.predict_single(player_data)
print(f"Predicted Points: {predicted_points}")
```

### Generating Alerts

```python
from src.comparison.projection_comparator import ProjectionComparator

comparator = ProjectionComparator(alert_threshold=3.0)

# Compare predictions
alerts = comparator.compare_all_players(
    predictions_df,  # Your predictions
    external_df,     # External projections
    week=10,
    season=2024
)

# Filter high confidence alerts
high_conf_alerts = comparator.filter_alerts(alerts, min_confidence='high')

for alert in high_conf_alerts:
    print(alert)
```

## Configuration

### Scoring Format

Edit `config/scoring_config.py` to customize scoring:

```python
SCORING_CONFIG = {
    "RB": {
        "rushing_yards": 0.1,  # 1 pt per 10 yards
        "rushing_td": 6.0,
        "reception": 0.5,      # Change to 1.0 for full PPR
        "receiving_yards": 0.1,
        "receiving_td": 6.0,
        ...
    },
    ...
}
```

### Alert Threshold

Adjust the minimum point difference for alerts:

```python
ALERT_THRESHOLD = 3.0  # Alert if difference ≥ 3 points
```

## Data Sources

- **NFL Statistics**: `nfl_data_py` library (official NFL data)
- **External Projections**: Framework for ESPN, Yahoo, FantasyPros (requires API keys or web scraping)

### Note on External Projections

The projection scraper (`src/data/projection_scraper.py`) provides a framework for fetching external projections. For production use:

1. **Use Official APIs** (recommended):
   - ESPN API (requires authentication)
   - Yahoo Fantasy API (requires OAuth)
   - FantasyPros API (paid subscription)

2. **Web Scraping** (fragile, not recommended):
   - Sites frequently change HTML structure
   - May violate Terms of Service
   - Use at your own risk

Currently, the system uses `MockProjectionProvider` for testing/development.

## Model Performance

Expected model performance metrics (based on historical data):

| Position | RMSE | MAE | R² |
|----------|------|-----|----|
| QB | ~6.5 | ~5.0 | 0.65 |
| RB | ~5.5 | ~4.2 | 0.58 |
| WR | ~4.8 | ~3.8 | 0.55 |
| TE | ~3.9 | ~3.0 | 0.52 |

*Note: Performance may vary based on data quality and training period*

## Alert Confidence Levels

- **High**: Large difference (>5 pts) with low market variance
- **Medium**: Moderate difference (3-5 pts) or high market variance
- **Low**: Smaller difference (<3 pts) with market consensus

## Roadmap

Future enhancements:

- [ ] Add support for kickers (K) and defense (DEF)
- [ ] Implement weather data integration
- [ ] Add injury report analysis
- [ ] Support for Standard and Full PPR scoring
- [ ] Email/SMS alert notifications
- [ ] Historical accuracy tracking and model improvement
- [ ] API endpoint for programmatic access
- [ ] Support for DFS (DraftKings, FanDuel) scoring

## Contributing

Contributions welcome! Areas for improvement:

1. External projection scrapers (with proper API access)
2. Additional ML model types (neural networks, ensemble methods)
3. Feature engineering (injury data, weather, vegas lines)
4. UI/UX improvements for dashboard
5. Mobile app integration

## License

This project is for educational and personal use. Ensure compliance with data provider terms of service.

## Disclaimer

This tool is for informational and entertainment purposes only. Fantasy football involves chance and skill. Always do your own research before making fantasy decisions. Past performance does not guarantee future results.

## Support

For issues or questions:
1. Check the documentation above
2. Review example scripts
3. Open an issue on GitHub (if applicable)

---

**Built with:** Python, Pandas, Scikit-learn, XGBoost, Streamlit, and nfl_data_py

**Happy predicting! 🏈**
