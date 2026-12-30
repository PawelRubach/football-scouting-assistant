# Offensive Player Similarity Engine

A football analytics application designed to identify forwards with similar statistical profiles across multiple European leagues.

Using player performance data from the 2023/24 season, the application calculates statistical similarity based on five key performance dimensions: finishing, passing, mobility and activity, physicality and duels, and defending.

Users can select a forward, discover the five most statistically similar players, and compare their performance profiles through interactive visualizations.

---

## Project Overview

Identifying players with similar playing profiles across different leagues can be challenging when relying only on traditional statistics or subjective assessments.

The Offensive Player Similarity Engine addresses this problem by comparing forwards based on a selected set of performance metrics. It identifies players with similar statistical characteristics, regardless of the league in which they compete.

The project combines data processing, feature engineering, statistical scaling, similarity calculations, and interactive data visualization in a single application.

## Features

- **Player Search** – Search for forwards by player name or browse players by league and club.
- **Similar Player Identification** – Find the five players with the most similar statistical profiles to the selected forward.
- **Player Profile** – View basic information about the selected player, including their club and league.
- **Player Comparison** – Compare two players using an interactive radar chart.
- **Performance Breakdown** – Explore detailed comparisons across five performance dimensions using grouped bar charts.

## Dataset

The project uses publicly available football statistics from the 2023/24 season.

The dataset covers three European domestic leagues:

| League | Country |
|---|---|
| Ekstraklasa | Poland |
| First League | Czech Republic |
| Superliga | Denmark |

### Data Sources

- [Poland – Ekstraklasa 2023/24](https://raw.githubusercontent.com/juanitoopro/TFG-Juan-Andres-Pro/main/poland-ekstraklasa-players-2023-to-2024-stats.csv)
- [Czech Republic – First League 2023/24](https://raw.githubusercontent.com/juanitoopro/TFG-Juan-Andres-Pro/main/czech-republic-first-league-players-2023-to-2024-stats.csv)
- [Denmark – Superliga 2023/24](https://raw.githubusercontent.com/juanitoopro/TFG-Juan-Andres-Pro/main/denmark-superliga-players-2023-to-2024-stats.csv)

### Data Filtering

To ensure a minimum level of playing time and focus the analysis on attacking players, the dataset was filtered using the following criteria:

- Position: Forward
- Minimum playing time: 900 minutes

After filtering, the final dataset contains **109 forwards**:

| League | Number of Players |
|---|---:|
| Poland | 37 |
| Czech Republic | 42 |
| Denmark | 30 |
| **Total** | **109** |

## Methodology

The similarity engine compares players using 22 performance features grouped into five dimensions.

### Performance Dimensions

| Dimension | Example Metrics |
|---|---|
| Finishing | Goals per 90, shots per 90, non-penalty expected goals per 90, shot accuracy |
| Passing | Assists per 90, key passes per 90, completed passes per 90, expected assists per 90 |
| Mobility & Activity | Successful dribbles, dribble success rate, fouls drawn, dispossessions |
| Physicality & Duels | Duels per 90, duels won per 90, duel success rate |
| Defending | Tackles, interceptions, blocks per 90 |

All 22 features are calculated using per-90 metrics or relevant percentage statistics.

### Feature Weighting

The five dimensions do not contribute equally to the final similarity score.

The model assigns greater importance to finishing, while passing, mobility and activity, and physicality and duels have equal weights. Defending receives a smaller weight.

| Performance Dimension | Weight |
|---|---:|
| Finishing | 37.5% |
| Passing | 18.75% |
| Mobility & Activity | 18.75% |
| Physicality & Duels | 18.75% |
| Defending | 6.25% |
| **Total** | **100%** |

The weight assigned to each dimension is distributed equally among its features.

Feature weights are applied using their square roots before calculating cosine similarity. This ensures that the intended group-level weights are reflected in the similarity calculation.

### Scaling and Similarity Calculation

The similarity engine follows these steps:

1. **Feature Selection** – Select 22 performance features representing five dimensions of forward performance.
2. **Scaling** – Apply `RobustScaler` to reduce the influence of extreme values and account for differences in feature scales.
3. **Feature Weighting** – Apply the predefined weights to the selected features.
4. **Similarity Calculation** – Calculate pairwise cosine similarity between all players.
5. **Ranking** – Sort players by similarity score and return the five closest statistical profiles.

Cosine similarity measures the similarity between player feature vectors. Higher scores indicate more similar statistical profiles within the model.

**Important:** Similarity scores are not percentages or probabilities. They should be interpreted as relative measures of similarity within the current model.

## Player Comparison

The application provides two complementary visualizations.

### Radar Chart

The radar chart compares two players across the five performance dimensions.

Each dimension represents the average Z-score of its underlying features, calculated relative to the full dataset of 109 forwards.

A Z-score of:

- `0` represents the dataset average.
- `+1` represents one standard deviation above the average.
- `-1` represents one standard deviation below the average.

The radar chart uses a displayed range of -2 to +2. Values outside this range are not visible on the chart.

### Grouped Bar Charts

Five grouped bar charts provide a more detailed comparison of the selected players using the original metric values.

The charts cover:

- Finishing
- Passing
- Mobility & Activity
- Physicality & Duels
- Defending

Unlike the radar chart, these visualizations display the original statistical values rather than standardized scores.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data loading, cleaning and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Feature scaling and cosine similarity |
| Streamlit | Interactive web application |
| Plotly | Interactive data visualizations |
| Jupyter Notebook | Exploratory Data Analysis and experimentation |

## Project Structure

```text
football-scouting-assistant/
│
├── app/
│   └── app.py
│
├── data/
│   └── raw/
│       ├── poland-ekstraklasa-players-2023-to-2024-stats.csv
│       ├── czech-republic-first-league-players-2023-to-2024-stats.csv
│       └── denmark-superliga-players-2023-to-2024-stats.csv
│
├── notebooks/
│   └── 01_data_exploration.ipynb
│
├── src/
│   ├── __init__.py
│   └── similarity.py
│
├── requirements.txt
└── README.md
```

## Installation and Usage

### 1. Clone the Repository

```bash
git clone <repository-url>
cd football-scouting-assistant
```

### 2. Install Dependencies

It is recommended to use a virtual environment.

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

### 3. Run the Application

```bash
streamlit run app/app.py
```

The application will open in your default web browser.

## Limitations

The results should be interpreted with several limitations in mind:

- **Limited League Coverage** – The current dataset includes only three leagues.
- **Single Season** – The model uses data from the 2023/24 season and does not account for changes in player performance over time.
- **Position-Based Filtering** – The analysis focuses exclusively on players classified as forwards in the source dataset.
- **Playing Time Threshold** – Players with fewer than 900 minutes are excluded.
- **Statistical Similarity** – Similarity is based on the selected statistical features and does not account for tactical roles, team context, physical attributes, or qualitative scouting observations.
- **Model-Dependent Results** – Similarity rankings depend on the selected features, scaling method, and weighting scheme.

The application identifies statistical similarities, not necessarily identical playing styles or overall player quality.

## Future Improvements

Potential directions for further development include:

- Expanding the dataset to additional leagues and seasons.
- Adding more player performance metrics.
- Introducing filters for age, league, and playing time.
- Exploring alternative feature weighting strategies.
- Evaluating the stability of similarity rankings across different model configurations.

---

## Author

Created as a personal football analytics portfolio project, combining Python, data analysis, statistical similarity methods, and interactive visualization.