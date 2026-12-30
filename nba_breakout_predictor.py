# NBA breakout predictor
# Predicts which players are most likely to break out next season using 11 seasons of NBA stats.
# Needs: pandas, nba_api, scikit-learn

import pandas as pd
from nba_api.stats.endpoints import leaguedashplayerstats
from nba_api.stats.endpoints import playerestimatedmetrics
import time
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Step 1: Pulling per game stats and usage for each season
all_seasons = []
for i in range(11):
    start_year = 2015 + i
    end_year = str(start_year + 1)[-2:]
    stats = leaguedashplayerstats.LeagueDashPlayerStats(season = f"{start_year}-{end_year}", per_mode_detailed = 'PerGame').league_dash_player_stats.get_data_frame()
    stats['Season'] = f"{start_year}-{end_year}"
    all_seasons.append(stats)
    time.sleep(1)

df_stats = pd.concat(all_seasons)

usage_seasons = []
for i in range(11):
    start_year = 2015 + i
    end_year = str(start_year + 1)[-2:]
    usage_stats = playerestimatedmetrics.PlayerEstimatedMetrics(season=f"{start_year}-{end_year}").get_data_frames()[0]
    usage_stats['Season'] = f"{start_year}-{end_year}"
    usage_seasons.append(usage_stats)
    time.sleep(1)

df_usage = pd.concat(usage_seasons)

df_all_stats = pd.merge(df_stats, df_usage, on=['PLAYER_ID', 'Season'])
df_all_stats = df_all_stats[['PLAYER_ID', 'PLAYER_NAME_x', 'PTS', 'REB', 'AST', 'E_USG_PCT', 'MIN_x', 'GP_x', 'AGE', 'Season']]

# Step 2: Labeling breakout seasons
df_all_stats['PRA'] = df_all_stats['PTS'] + df_all_stats['REB'] + df_all_stats['AST']
df_all_stats = df_all_stats.sort_values(['PLAYER_ID', 'Season']).reset_index(drop=True)

df_all_stats['NEXT_SSN_PRA'] = df_all_stats.groupby('PLAYER_ID')['PRA'].shift(-1)
df_all_stats['NEXT_SSN_USG'] = df_all_stats.groupby('PLAYER_ID')['E_USG_PCT'].shift(-1)
df_all_stats['NEXT_SSN_MIN'] = df_all_stats.groupby('PLAYER_ID')['MIN_x'].shift(-1)
df_all_stats['NEXT_SSN_GP'] = df_all_stats.groupby('PLAYER_ID')['GP_x'].shift(-1)
df_all_stats = df_all_stats.drop(columns = ['PTS', 'REB', 'AST'])

pra_increase = df_all_stats['NEXT_SSN_PRA'] >= df_all_stats['PRA'] + 8
min_condition = (df_all_stats['MIN_x'] >= 15) & (df_all_stats['NEXT_SSN_MIN'] >= 15)
usg_rate_increase = df_all_stats['NEXT_SSN_USG'] >= df_all_stats['E_USG_PCT']
games_played_condition = (df_all_stats['NEXT_SSN_GP'] >= 30) & (df_all_stats['GP_x'] >= 30)
df_all_stats['Breakout_next'] = (pra_increase) & (min_condition) & (usg_rate_increase) & (games_played_condition)

# Step 3: Adding age and year over year changes in minutes and usage
df_all_stats['PREVIOUS_MIN'] = df_all_stats.groupby('PLAYER_ID')['MIN_x'].shift(1)
df_all_stats['MIN_CHANGE'] = df_all_stats['MIN_x'] - df_all_stats['PREVIOUS_MIN']
df_all_stats['PREVIOUS_USG'] = df_all_stats.groupby('PLAYER_ID')['E_USG_PCT'].shift(1)
df_all_stats['USG_CHANGE'] = df_all_stats['E_USG_PCT'] - df_all_stats['PREVIOUS_USG']

# Step 4: Training the model (train on 2016-17 to 2021-22, test on 2022-23 and 2023-24)
df_training = df_all_stats.dropna(subset=['PREVIOUS_MIN', 'PREVIOUS_USG','NEXT_SSN_PRA'])
X = df_training[['PRA', 'MIN_x', 'E_USG_PCT', 'GP_x', 'AGE', 'MIN_CHANGE', 'USG_CHANGE']]
y = df_training['Breakout_next']
train_mask = df_training['Season'].isin(['2016-17', '2017-18', '2018-19', '2019-20', '2020-21', '2021-22'])
X_train = X.loc[train_mask]
y_train = y.loc[train_mask]
test_mask = df_training['Season'].isin(['2022-23', '2023-24'])
X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

model = LogisticRegression(class_weight='balanced')
model.fit(X_train, y_train)

probabilities = model.predict_proba(X_test)[:, 1]

results = X_test.copy()
results['Breakout_Probability'] = probabilities
results['Actual_Breakout'] = y_test
results = results.sort_values('Breakout_Probability', ascending=False)
results = results.merge(df_all_stats[['PLAYER_NAME_x', 'Season']], left_index=True, right_index=True)

# Step 5: Scoring current players for 2026-27
current_df = df_all_stats[df_all_stats['Season'] == '2025-26'].dropna(subset=['PREVIOUS_MIN', 'PREVIOUS_USG']).copy()
X_current = current_df[['PRA', 'MIN_x', 'E_USG_PCT', 'GP_x', 'AGE', 'MIN_CHANGE', 'USG_CHANGE']]
current_df['Breakout_Probability_2026_27'] = model.predict_proba(X_current)[:, 1]

# Step 6: Top 20 breakout candidates
final_rankings = current_df.sort_values('Breakout_Probability_2026_27', ascending=False)
print(final_rankings[['PLAYER_NAME_x', 'AGE', 'MIN_x', 'E_USG_PCT', 'Breakout_Probability_2026_27']].head(20))