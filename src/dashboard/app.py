"""
Streamlit dashboard for NFL fantasy point predictions and alerts.
Displays predictions, alerts, and comparison with market projections.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import sys
sys.path.append('/Users/johnhenryoliphant/Documents/GitHub/Vibe-Coding')

from src.models.fantasy_predictor import MultiPositionPredictor
from src.comparison.projection_comparator import ProjectionComparator
from src.data.projection_scraper import MockProjectionProvider


# Page configuration
st.set_page_config(
    page_title="Fantasy Points Predictor",
    page_icon="🏈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .big-font {
        font-size:20px !important;
        font-weight: bold;
    }
    .alert-high {
        background-color: #ff4b4b;
        padding: 10px;
        border-radius: 5px;
        color: white;
    }
    .alert-medium {
        background-color: #ffa500;
        padding: 10px;
        border-radius: 5px;
        color: white;
    }
    .alert-low {
        background-color: #4CAF50;
        padding: 10px;
        border-radius: 5px;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)


def load_sample_data():
    """Load sample data for demonstration."""
    # Sample predictions
    predictions = pd.DataFrame({
        'player_name': ['Patrick Mahomes', 'Christian McCaffrey', 'Tyreek Hill', 'Travis Kelce'],
        'position': ['QB', 'RB', 'WR', 'TE'],
        'team': ['KC', 'SF', 'MIA', 'KC'],
        'predicted_points': [24.5, 18.3, 15.7, 12.4]
    })

    # Sample external projections
    external = pd.DataFrame({
        'player_name': ['Patrick Mahomes', 'Patrick Mahomes', 'Patrick Mahomes',
                       'Christian McCaffrey', 'Christian McCaffrey', 'Christian McCaffrey',
                       'Tyreek Hill', 'Tyreek Hill', 'Tyreek Hill',
                       'Travis Kelce', 'Travis Kelce', 'Travis Kelce'],
        'source': ['ESPN', 'Yahoo', 'FantasyPros'] * 4,
        'projected_points': [22.0, 21.5, 23.0, 16.0, 17.5, 16.8, 14.2, 13.8, 14.5, 11.0, 10.5, 11.2]
    })

    return predictions, external


def main():
    """Main dashboard application."""

    st.title("🏈 NFL Fantasy Points Predictor")
    st.markdown("AI-powered fantasy point predictions with market comparison alerts")

    # Sidebar
    with st.sidebar:
        st.header("Settings")

        season = st.number_input("Season", min_value=2020, max_value=2024, value=2024)
        week = st.number_input("Week", min_value=1, max_value=18, value=1)

        st.markdown("---")

        st.header("Filters")
        positions = st.multiselect(
            "Positions",
            options=['QB', 'RB', 'WR', 'TE'],
            default=['QB', 'RB', 'WR', 'TE']
        )

        alert_threshold = st.slider(
            "Alert Threshold (points)",
            min_value=1.0,
            max_value=10.0,
            value=3.0,
            step=0.5
        )

        min_confidence = st.select_slider(
            "Minimum Confidence",
            options=['low', 'medium', 'high'],
            value='low'
        )

        st.markdown("---")

        if st.button("🔄 Refresh Data"):
            st.rerun()

    # Main content
    tabs = st.tabs(["📊 Dashboard", "🚨 Alerts", "📈 Predictions", "ℹ️ About"])

    # Load data (in production, this would load from database or API)
    predictions_df, external_df = load_sample_data()

    # Filter by position
    predictions_df = predictions_df[predictions_df['position'].isin(positions)]

    # Generate alerts
    comparator = ProjectionComparator(alert_threshold=alert_threshold)
    alerts = comparator.compare_all_players(predictions_df, external_df, week, season)
    filtered_alerts = comparator.filter_alerts(alerts, min_confidence=min_confidence)

    # Tab 1: Dashboard
    with tabs[0]:
        st.header(f"Week {week}, {season} Overview")

        # Metrics
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Predictions", len(predictions_df))

        with col2:
            st.metric("Active Alerts", len(filtered_alerts))

        with col3:
            high_conf = sum(1 for a in filtered_alerts if a.confidence == 'high')
            st.metric("High Confidence Alerts", high_conf)

        with col4:
            if filtered_alerts:
                avg_diff = sum(abs(a.difference) for a in filtered_alerts) / len(filtered_alerts)
                st.metric("Avg Alert Difference", f"{avg_diff:.1f} pts")
            else:
                st.metric("Avg Alert Difference", "N/A")

        st.markdown("---")

        # Charts
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Predictions by Position")
            if not predictions_df.empty:
                fig = px.bar(
                    predictions_df.groupby('position')['predicted_points'].mean().reset_index(),
                    x='position',
                    y='predicted_points',
                    title='Average Predicted Points by Position',
                    color='position'
                )
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Alerts by Confidence")
            if filtered_alerts:
                confidence_counts = {
                    'High': sum(1 for a in filtered_alerts if a.confidence == 'high'),
                    'Medium': sum(1 for a in filtered_alerts if a.confidence == 'medium'),
                    'Low': sum(1 for a in filtered_alerts if a.confidence == 'low')
                }
                fig = px.pie(
                    values=list(confidence_counts.values()),
                    names=list(confidence_counts.keys()),
                    title='Alert Distribution by Confidence'
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No alerts to display")

    # Tab 2: Alerts
    with tabs[1]:
        st.header("🚨 Projection Alerts")

        if filtered_alerts:
            # Sort alerts
            sort_by = st.selectbox(
                "Sort by",
                options=['Difference', 'Confidence', 'Position'],
                index=0
            )

            if sort_by == 'Difference':
                sorted_alerts = sorted(filtered_alerts, key=lambda x: abs(x.difference), reverse=True)
            elif sort_by == 'Confidence':
                conf_order = {'high': 2, 'medium': 1, 'low': 0}
                sorted_alerts = sorted(filtered_alerts, key=lambda x: conf_order[x.confidence], reverse=True)
            else:
                sorted_alerts = sorted(filtered_alerts, key=lambda x: x.position)

            # Display alerts
            for alert in sorted_alerts:
                confidence_class = f"alert-{alert.confidence}"

                with st.expander(f"{alert.player_name} ({alert.position}) - {alert.difference:+.2f} pts"):
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric("Our Prediction", f"{alert.our_prediction:.2f} pts")

                    with col2:
                        st.metric("Market Average", f"{alert.market_average:.2f} pts")

                    with col3:
                        st.metric(
                            "Difference",
                            f"{alert.difference:+.2f} pts",
                            delta=f"{alert.percent_difference:+.1f}%"
                        )

                    st.markdown(f"**Confidence:** {alert.confidence.upper()}")

                    # External projections
                    st.markdown("**External Projections:**")
                    ext_df = pd.DataFrame([
                        {'Source': source, 'Projection': points}
                        for source, points in alert.external_projections.items()
                    ])
                    st.dataframe(ext_df, hide_index=True)
        else:
            st.info("No alerts match your current filters.")

    # Tab 3: Predictions
    with tabs[2]:
        st.header("📈 All Predictions")

        if not predictions_df.empty:
            # Add comparison with market
            predictions_display = predictions_df.copy()

            # Calculate market average for each player
            market_avgs = external_df.groupby('player_name')['projected_points'].mean()
            predictions_display['market_avg'] = predictions_display['player_name'].map(market_avgs)
            predictions_display['difference'] = predictions_display['predicted_points'] - predictions_display['market_avg']

            # Style the dataframe
            st.dataframe(
                predictions_display,
                column_config={
                    "player_name": "Player",
                    "position": "Pos",
                    "team": "Team",
                    "predicted_points": st.column_config.NumberColumn(
                        "Our Prediction",
                        format="%.2f pts"
                    ),
                    "market_avg": st.column_config.NumberColumn(
                        "Market Avg",
                        format="%.2f pts"
                    ),
                    "difference": st.column_config.NumberColumn(
                        "Difference",
                        format="%+.2f pts"
                    )
                },
                hide_index=True,
                use_container_width=True
            )

            # Download button
            csv = predictions_display.to_csv(index=False)
            st.download_button(
                label="📥 Download Predictions CSV",
                data=csv,
                file_name=f"predictions_week{week}_{season}.csv",
                mime="text/csv"
            )
        else:
            st.info("No predictions available for selected positions.")

    # Tab 4: About
    with tabs[3]:
        st.header("About This Tool")

        st.markdown("""
        ### How It Works

        This tool uses machine learning to predict NFL fantasy points and compares them with
        projections from major fantasy sports sites.

        **Features:**
        - 🤖 ML-powered predictions using XGBoost/LightGBM
        - 📊 Position-specific models (QB, RB, WR, TE)
        - ⚖️ Half-PPR scoring format
        - 🚨 Automated alerts for significant differences
        - 📈 Historical data analysis

        **Alert System:**
        - **High Confidence**: Large difference with market consensus
        - **Medium Confidence**: Moderate difference with some market variance
        - **Low Confidence**: Smaller difference or high market disagreement

        **Data Sources:**
        - NFL official statistics (via nfl_data_py)
        - External projection aggregation
        - Historical performance data

        ### Configuration

        - **Scoring Format**: Half-PPR (0.5 points per reception)
        - **Alert Threshold**: {alert_threshold} points
        - **Current Season**: {season}
        - **Current Week**: {week}

        ### Tips

        1. Focus on **high confidence** alerts for the best opportunities
        2. Consider **position scarcity** when evaluating alerts
        3. Use historical performance trends alongside predictions
        4. Monitor alerts throughout the week as projections update
        """.format(alert_threshold=alert_threshold, season=season, week=week))


if __name__ == "__main__":
    main()
