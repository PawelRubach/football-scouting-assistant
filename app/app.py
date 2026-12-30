import streamlit as st
import pandas as pd
import sys
import plotly.graph_objects as go

from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.similarity import (
    load_player_data,
    filter_players,
    build_similarity_matrix,
    find_similar_players,
    FEATURE_GROUPS
)

# Page configuration
st.set_page_config(
    page_title="Offensive Player Similarity Engine",
    page_icon="⚽",
    layout="wide"
)

# Application title
st.title("⚽ Offensive Player Similarity Engine")

st.caption(
    "A statistical scouting tool for identifying similar offensive players "
    "across Poland, Czechia and Denmark."
)

@st.cache_data
def load_data():
    players = load_player_data()
    players = filter_players(players)

    return players


@st.cache_data
def calculate_similarity(players):
    return build_similarity_matrix(players)


# Load player data
players_df = load_data()

# Calculate similarity matrix
similarity_matrix = calculate_similarity(players_df)

st.success(f"Successfully loaded {len(players_df)} forwards.")


st.subheader("Player Selection")

# Resetujemy indeks, aby każdemu zawodnikowi przypisać
# unikalną pozycję zgodną z kolejnością w macierzy podobieństwa.
player_options = players_df.reset_index(drop=True).copy()


# Tworzenie etykiet wyświetlanych w wyszukiwarce
def format_player_option(player_idx):
    player = player_options.iloc[player_idx]

    nationality = str(player["nationality"]) if pd.notna(player["nationality"]) else "Unknown"

    return (
        f"{player['full_name']} | "
        f"{player['Current Club']} | "
        f"{nationality}"
    )


search_mode = st.radio(
    "Choose search method:",
    ["Search by player name", "Search by league and club"],
    horizontal=True
)

if search_mode == "Search by player name":

    selected_player_idx = st.selectbox(
        "Search player:",
        options=list(range(len(player_options))),
        format_func=format_player_option,
        key="player_search_by_name"
    )

elif search_mode == "Search by league and club":

    col1, col2 = st.columns(2)

    with col1:
        selected_league = st.selectbox(
            "Select league:",
            options=sorted(player_options["league_name"].unique())
        )

    league_players = player_options[
        player_options["league_name"] == selected_league
    ]

    with col2:
        selected_club = st.selectbox(
            "Select club:",
            options=sorted(league_players["Current Club"].dropna().unique())
        )

    club_players = league_players[
        league_players["Current Club"] == selected_club
    ]

    selected_player_idx = st.selectbox(
        "Select player:",
        options=club_players.index.tolist(),
        format_func=format_player_option,
        key="player_search_by_club"
    )

# Wybrany zawodnik
selected_player_row = player_options.iloc[selected_player_idx]
selected_player = selected_player_row["full_name"]

st.divider()

st.subheader("Selected Player Profile")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Player",
        selected_player_row["full_name"]
    )

with col2:
    st.metric(
        "Club",
        selected_player_row["Current Club"]
    )

with col3:
    st.metric(
        "League",
        selected_player_row["league_name"]
    )

st.divider()

st.subheader("Similar Players")

similar_players = find_similar_players(
    player_idx=selected_player_idx,
    players_df=players_df.reset_index(drop=True),
    similarity_matrix=similarity_matrix,
    top_n=5
)

similar_players = similar_players.rename(columns={
    "full_name": "Player Name",
    "league_name": "League",
    "Current Club": "Club",
    "similarity": "Similarity Score"
})

st.dataframe(
    similar_players,
    width="stretch",
    hide_index=True
)

st.divider()

st.subheader("Compare Players")

comparison_player_idx = st.selectbox(
    "Select a player to compare:",
    options=similar_players.index.tolist(),
    format_func=lambda idx: similar_players.loc[idx, "Player Name"]
)
comparison_player_data = player_options.iloc[comparison_player_idx]

# Pobieramy indeksy obu zawodników
selected_player_data = player_options.iloc[selected_player_idx]

comparison_player_data = player_options.iloc[comparison_player_idx]


st.divider()
st.subheader("Player Comparison")

# --------------------------------------------------
# PLAYER HEADERS
# --------------------------------------------------

col1, col2 = st.columns(2)

with col1:
    st.caption("SELECTED PLAYER")
    st.markdown(f"### {selected_player_data['full_name']}")
    st.write(
        f"{selected_player_data['Current Club']} · "
        f"{selected_player_data['league_name']}"
    )

with col2:
    st.caption("SIMILAR PLAYER")
    st.markdown(f"### {comparison_player_data['full_name']}")
    st.write(
        f"{comparison_player_data['Current Club']} · "
        f"{comparison_player_data['league_name']}"
    )

# --------------------------------------------------
# RADAR CHART - GROUP LEVEL PERCENTILES
# --------------------------------------------------

st.markdown("### Statistical Profile")


# --------------------------------------------------
# RADAR CHART - Z-SCORE PROFILE
# --------------------------------------------------

all_features = [
    feature
    for features in FEATURE_GROUPS.values()
    for feature in features
]

# Calculate the mean and standard deviation for each feature
feature_means = player_options[all_features].mean()
feature_stds = player_options[all_features].std(ddof=0)

# Calculate Z-scores
z_scores = (
    (player_options[all_features] - feature_means)
    / feature_stds.replace(0, float("nan"))
)

# Handle features with zero standard deviation
z_scores = z_scores.fillna(0)

# Reverse the direction of negative performance indicators
# Fewer dispossessions = better result
z_scores["dispossesed_per_90_overall"] *= -1

# Calculate average Z-score for each feature group
group_scores = {}

for group_name, features in FEATURE_GROUPS.items():
    group_scores[group_name] = z_scores[features].mean(axis=1)


radar_labels = [
    "Finishing",
    "Passing",
    "Mobility & Activity",
    "Physicality & Duels",
    "Defending"
]

radar_keys = [
    "finishing",
    "passing",
    "mobility_activity",
    "physicality_duels",
    "defending"
]

player_a_scores = [
    group_scores[key].iloc[selected_player_idx]
    for key in radar_keys
]

player_b_scores = [
    group_scores[key].iloc[comparison_player_idx]
    for key in radar_keys
]

# Close the radar polygons
radar_labels_closed = radar_labels + [radar_labels[0]]
player_a_scores_closed = player_a_scores + [player_a_scores[0]]
player_b_scores_closed = player_b_scores + [player_b_scores[0]]

fig_radar = go.Figure()

fig_radar.add_trace(go.Scatterpolar(
    r=player_a_scores_closed,
    theta=radar_labels_closed,
    fill="toself",
    name=selected_player_data["full_name"]
))

fig_radar.add_trace(go.Scatterpolar(
    r=player_b_scores_closed,
    theta=radar_labels_closed,
    fill="toself",
    name=comparison_player_data["full_name"]
))

fig_radar.update_layout(
    polar=dict(
        radialaxis=dict(
            visible=True,
            range=[-2, 2],
            tickvals=[-2, -1, 0, 1, 2],
            ticktext=["-2", "-1", "0", "+1", "+2"],
            showline=True,
            showgrid=True
        )
    ),
    height=550,
    showlegend=True,
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=-0.15,
        xanchor="center",
        x=0.5
    ),
    margin=dict(t=40, b=70, l=50, r=50)
)

st.plotly_chart(
    fig_radar,
    width="stretch",
    config={"displayModeBar": False}
)

st.caption(
    "Values represent average Z-scores across features in each group, "
    "calculated against the reference population of 109 forwards. "
    "Zero represents the population average. Positive values indicate "
    "above-average performance. Dispossessions are reverse-scored."
)

# --------------------------------------------------
# DETAILED GROUPED BAR CHARTS
# --------------------------------------------------

st.divider()
st.markdown("### Detailed Statistical Comparison")

comparison_groups = {
    "Finishing": {
        "Goals per 90": "goals_per_90_overall",
        "Shots per 90": "shots_per_90_overall",
        "Non-Penalty xG per 90": "npxg_per_90_overall",
        "Shots on Target per 90": "shots_on_target_per_90_overall",
    },
    "Passing": {
        "Assists per 90": "assists_per_90_overall",
        "Key Passes per 90": "key_passes_per_90_overall",
        "Expected Assists per 90": "xa_per_90_overall",
    },
    "Mobility & Activity": {
        "Successful Dribbles per 90": "dribbles_successful_per_90_overall",
    },
    "Physicality & Duels": {
        "Duels Won per 90": "duels_won_per_90_overall",
        "Duels Won %": "duels_won_percentage_overall",
    },
    "Defending": {
        "Tackles per 90": "tackles_per_90_overall",
        "Interceptions per 90": "interceptions_per_90_overall",
        "Blocks per 90": "blocks_per_90_overall",
    }
}

for group_name, stats in comparison_groups.items():

    st.markdown(f"#### {group_name}")

    stat_names = list(stats.keys())
    stat_columns = list(stats.values())

    player_a_values = [
        selected_player_data[column]
        for column in stat_columns
    ]

    player_b_values = [
        comparison_player_data[column]
        for column in stat_columns
    ]

    fig_bar = go.Figure()

    fig_bar.add_trace(go.Bar(
        name=selected_player_data["full_name"],
        x=stat_names,
        y=player_a_values,
        text=[f"{value:.2f}" for value in player_a_values],
        textposition="outside"
    ))

    fig_bar.add_trace(go.Bar(
        name=comparison_player_data["full_name"],
        x=stat_names,
        y=player_b_values,
        text=[f"{value:.2f}" for value in player_b_values],
        textposition="outside"
    ))

    fig_bar.update_layout(
        barmode="group",
        height=400,
        yaxis_title="Value",
        xaxis_title="",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        ),
        margin=dict(t=65, b=60),
    )

    st.plotly_chart(
        fig_bar,
        width="stretch",
        config={"displayModeBar": False}
    )
