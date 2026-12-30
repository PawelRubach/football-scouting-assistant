import numpy as np
import pandas as pd

from sklearn.preprocessing import RobustScaler
from sklearn.metrics.pairwise import cosine_similarity

# Data sources
DATA_URLS = {
    "Poland": (
        "https://raw.githubusercontent.com/juanitoopro/TFG-Juan-Andres-Pro/"
        "main/poland-ekstraklasa-players-2023-to-2024-stats.csv"
    ),
    "Czechia": (
        "https://raw.githubusercontent.com/juanitoopro/TFG-Juan-Andres-Pro/"
        "main/czech-republic-first-league-players-2023-to-2024-stats.csv"
    ),
    "Denmark": (
        "https://raw.githubusercontent.com/juanitoopro/TFG-Juan-Andres-Pro/"
        "main/denmark-superliga-players-2023-to-2024-stats.csv"
    )
}

# Data filtering
MIN_MINUTES = 900
TARGET_POSITION = "Forward"

# Downloads 3 dataframes and combines it into 1
def load_player_data():

    league_datasets = []

    for league, url in DATA_URLS.items():
        df = pd.read_csv(url).copy()
        df = df.assign(league_name=league)

        league_datasets.append(df)

    players_df = pd.concat(
        league_datasets,
        ignore_index=True
    )

    return players_df

# Filters players - min 900 minutes played and position classified as forward
def filter_players(players_df):

    filtered_df = players_df[
        (players_df["minutes_played_overall"] >= MIN_MINUTES) &
        (players_df["position"] == TARGET_POSITION)
    ].copy()

    return filtered_df


# Feature groups
FEATURE_GROUPS = {
    "finishing": [
        "goals_per_90_overall",
        "shots_per_90_overall",
        "npxg_per_90_overall",
        "shots_on_target_per_90_overall",
        "shot_accuraccy_percentage_overall"
    ],

    "passing": [
        "assists_per_90_overall",
        "key_passes_per_90_overall",
        "passes_completed_per_90_overall",
        "passes_per_90_overall",
        "crosses_per_90_overall",
        "xa_per_90_overall"
    ],

    "mobility_activity": [
        "fouls_drawn_per_90_overall",
        "dribbles_successful_percentage_overall",
        "dribbles_successful_per_90_overall",
        "dribbles_per_90_overall",
        "dispossesed_per_90_overall"
    ],

    "physicality_duels": [
        "duels_per_90_overall",
        "duels_won_per_90_overall",
        "duels_won_percentage_overall"
    ],

    "defending": [
        "tackles_per_90_overall",
        "interceptions_per_90_overall",
        "blocks_per_90_overall"
    ]
}


# Final group weights
GROUP_WEIGHTS = {
    "finishing": 0.375,
    "passing": 0.1875,
    "mobility_activity": 0.1875,
    "physicality_duels": 0.1875,
    "defending": 0.0625
}


# Flatten feature groups
FEATURES = [
    feature
    for group_features in FEATURE_GROUPS.values()
    for feature in group_features
]

#Check whether all required features are present and contain no missing values.
def validate_features(players_df):

    missing_features = set(FEATURES) - set(players_df.columns)

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    missing_values = players_df[FEATURES].isnull().sum()

    columns_with_missing = missing_values[
        missing_values > 0
    ]

    if not columns_with_missing.empty:
        raise ValueError(
            f"Missing values detected:\n{columns_with_missing}"
        )

    return True

#Calculate individual feature weights based on group weights and number of features per group.
def calculate_feature_weights():

    feature_weights = {}

    for group, group_features in FEATURE_GROUPS.items():

        group_weight = GROUP_WEIGHTS[group]

        weight_per_feature = (
            group_weight / len(group_features)
        )

        for feature in group_features:
            feature_weights[feature] = np.sqrt(
                weight_per_feature
            )

    return feature_weights

# Scale player statistics, apply feature weights and calculate cosine similarity.
def build_similarity_matrix(players_df):

    validate_features(players_df)

    scaler = RobustScaler()

    scaled_features = scaler.fit_transform(
        players_df[FEATURES]
    )

    scaled_players = pd.DataFrame(
        scaled_features,
        columns=FEATURES,
        index=players_df.index
    )

    feature_weights = calculate_feature_weights()

    weighted_features = (
        scaled_players
        * pd.Series(feature_weights)
    )

    similarity_matrix = cosine_similarity(
        weighted_features
    )

    return similarity_matrix

#Find the most similar players based on cosine similarity.
'''
def find_similar_players(player_name, players_df, similarity_matrix, top_n=5):


    matching_players = players_df[
        players_df["full_name"] == player_name
    ]

    if matching_players.empty:
        raise ValueError(
            f"Player '{player_name}' was not found."
        )

    if len(matching_players) > 1:
        raise ValueError(
            f"Multiple players found with name '{player_name}'."
        )

    player_idx = players_df.index.get_loc(
        matching_players.index[0]
    )

    similarity_scores = similarity_matrix[player_idx]

    top_indices = np.argsort(similarity_scores)[::-1]

    top_indices = [
        idx for idx in top_indices
        if idx != player_idx
    ][:top_n]

    results = players_df.iloc[top_indices][
        ["full_name", "league_name", "Current Club"]
    ].copy()

    results["similarity"] = similarity_scores[top_indices]

    return results.reset_index(drop=True)
'''
def find_similar_players(player_idx, players_df, similarity_matrix, top_n=5):

    if player_idx < 0 or player_idx >= len(players_df):
        raise ValueError("Invalid player index.")

    # Pobieramy podobieństwa do wybranego zawodnika
    player_similarities = similarity_matrix[player_idx]

    # Tworzymy tabelę wyników
    results = players_df.copy()
    results["similarity"] = player_similarities

    # Wykluczamy wybranego zawodnika
    results = results.drop(results.index[player_idx])

    # Sortujemy od najbardziej podobnych
    results = results.sort_values(
        by="similarity",
        ascending=False
    )

    # Zwracamy TOP N
    return results[
        ["full_name", "league_name", "Current Club", "similarity"]
    ].head(top_n)