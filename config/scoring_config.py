"""
Fantasy football scoring configuration for Half-PPR format.
"""

# Half-PPR Scoring Settings
SCORING_CONFIG = {
    "QB": {
        "passing_yards": 0.04,  # 1 point per 25 yards
        "passing_td": 4.0,
        "interception": -2.0,
        "rushing_yards": 0.1,  # 1 point per 10 yards
        "rushing_td": 6.0,
        "fumble_lost": -2.0,
        "two_point_conversion": 2.0,
    },
    "RB": {
        "rushing_yards": 0.1,  # 1 point per 10 yards
        "rushing_td": 6.0,
        "reception": 0.5,  # Half-PPR
        "receiving_yards": 0.1,  # 1 point per 10 yards
        "receiving_td": 6.0,
        "fumble_lost": -2.0,
        "two_point_conversion": 2.0,
    },
    "WR": {
        "reception": 0.5,  # Half-PPR
        "receiving_yards": 0.1,  # 1 point per 10 yards
        "receiving_td": 6.0,
        "rushing_yards": 0.1,
        "rushing_td": 6.0,
        "fumble_lost": -2.0,
        "two_point_conversion": 2.0,
    },
    "TE": {
        "reception": 0.5,  # Half-PPR
        "receiving_yards": 0.1,  # 1 point per 10 yards
        "receiving_td": 6.0,
        "rushing_yards": 0.1,
        "rushing_td": 6.0,
        "fumble_lost": -2.0,
        "two_point_conversion": 2.0,
    },
    "K": {
        "fg_made_0_39": 3.0,
        "fg_made_40_49": 4.0,
        "fg_made_50_plus": 5.0,
        "fg_missed": -1.0,
        "extra_point_made": 1.0,
        "extra_point_missed": -1.0,
    },
    "DEF": {
        "sack": 1.0,
        "interception": 2.0,
        "fumble_recovery": 2.0,
        "touchdown": 6.0,
        "safety": 2.0,
        "blocked_kick": 2.0,
        "points_allowed_0": 10.0,
        "points_allowed_1_6": 7.0,
        "points_allowed_7_13": 4.0,
        "points_allowed_14_20": 1.0,
        "points_allowed_21_27": 0.0,
        "points_allowed_28_34": -1.0,
        "points_allowed_35_plus": -4.0,
    }
}

# Threshold for significant projection difference (in fantasy points)
ALERT_THRESHOLD = 3.0

# Sites to compare projections against
COMPARISON_SITES = [
    "ESPN",
    "Yahoo",
    "FantasyPros",
    "NFL.com"
]
