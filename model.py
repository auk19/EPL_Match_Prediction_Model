import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


df = pd.read_csv("matches.csv")
df["date"] = pd.to_datetime(df["date"])

# split data into historical and future games

last_played_date = df[df["h_goals"].notnull()]["date"].max()

historical_data = df[df["date"] <= last_played_date].copy()

future_data = df[df["date"] > last_played_date].copy()


# create baseline model based on historical data

## target variable (Win, Draw, Lose)
historical_data["result"] = historical_data.apply(
    lambda x: 1
    if x["h_goals"] > x["a_goals"]
    else 0
    if x["h_goals"] == x["a_goals"]
    else -1,
    axis=1,
)


## create baseline model based on odds
historical_data["odds_pred"] = np.select(
    [
        historical_data["h_w"] > historical_data[["h_d", "h_l"]].max(axis=1),
        historical_data["h_d"] > historical_data[["h_w", "h_l"]].max(axis=1),
    ],
    [1, 0],
    default=-1,
)
odds_accuracy = (historical_data["odds_pred"] == historical_data["result"]).mean()
print(f"Odds accuracy: {odds_accuracy}")

## non-linear data
rf = RandomForestClassifier(n_estimators=100, min_samples_split=8, random_state=8)


## drop stats that are not needed
## drop shot conversion to avoid data leakage
## incorporate rolling shot conversion
drop_stats = [
    "h_goals",
    "a_goals",
    "h_w",
    "h_d",
    "h_l",
    "h_shot_conversion",
    "a_shot_conversion",
]

stats = historical_data.columns.tolist()

## include all stats as predictors
predictors = [
    stat
    for stat in stats
    if (stat.startswith("h_") or stat.startswith("a_")) and stat not in drop_stats
]


## make predictions
def make_predictions(predictors, df):
    ## split data into train and test sets

    ## train set: 80% of data
    ## test set: 20% of data
    train = df[df["date"] < df["date"].quantile(0.8)]
    test = df[df["date"] >= df["date"].quantile(0.8)]

    ## train model
    rf.fit(train[predictors], train["result"])

    ## predict results
    pred = rf.predict(test[predictors])
    acc = accuracy_score(test["result"], pred)
    print(f"Accuracy: {acc}")

    ## show importance of each stat
    feature_importances = pd.DataFrame(
        {"feature": predictors, "importance": rf.feature_importances_}
    ).sort_values(by="importance", ascending=False)

    print(f"""Feature Importance:
          {feature_importances}""")

    ## visualize feature importance
    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=feature_importances, y="feature", x="importance", palette="viridis"
    )
    plt.title("Most Impactful Stats")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.show()

    return feature_importances


make_predictions(predictors, historical_data)


# feature engineering
# new model based on stats and new features


## new features
for str in ["h_", "a_"]:
    ## chance quality
    historical_data[f"{str}chance_quality"] = historical_data[
        f"{str}xg"
    ] / historical_data[f"{str}shot"].replace(0, 1)

    ## goals/shots
    historical_data[f"{str}shot_conversion"] = historical_data[
        f"{str}goals"
    ] / historical_data[f"{str}shot"].replace(0, 1)

    ## shots/attack
    historical_data[f"{str}shot_per_attack"] = historical_data[
        f"{str}shot"
    ] / historical_data[f"{str}deep"].replace(0, 1)

    ## defensive efficiency
    historical_data[f"{str}defence_efficiency"] = 1 / historical_data[
        f"{str}ppda"
    ].replace(0, 1)

## get new predictors
new_stats = historical_data.columns.tolist()

new_predictors = [
    stat
    for stat in new_stats
    if (stat.startswith("h_") or stat.startswith("a_")) and stat not in drop_stats
]

make_predictions(new_predictors, historical_data)

## get rolling averages for each stat


rolling_window = 3
min_games = 2

cols = [
    "h_xg",
    "a_xg",
    "h_shot",
    "a_shot",
    "h_shotOnTarget",
    "a_shotOnTarget",
    "h_deep",
    "a_deep",
    "h_ppda",
    "a_ppda",
    "h_shot_conversion",
    "a_shot_conversion",
    "h_chance_quality",
    "a_chance_quality",
    "h_defence_efficiency",
    "a_defence_efficiency",
    "h_shot_per_attack",
    "a_shot_per_attack",
]


## update dataframe with null rolling averages
rolling_cols = [f"{col}_rolling" for col in cols]
for col in rolling_cols:
    if col not in historical_data:
        historical_data[col] = np.nan

all_teams = df["team_h"].unique()


## get rolling averages for each stat for all teams
for team in all_teams:
    ## create df for home stats
    h_df = historical_data[historical_data["team_h"] == team].copy()
    ## get home stats
    for col in cols:
        if col.startswith("h_"):
            h_df[f"{col}_rolling"] = h_df.groupby("team_h")[col].transform(
                lambda x: x.rolling(
                    rolling_window, min_periods=min_games, closed="left"
                ).mean()
            )

    ## create df for away stats
    a_df = historical_data[historical_data["team_a"] == team].copy()
    ## away stats
    for col in cols:
        if col.startswith("a_"):
            a_df[f"{col}_rolling"] = a_df.groupby("team_a")[col].transform(
                lambda x: x.rolling(
                    rolling_window, min_periods=min_games, closed="left"
                ).mean()
            )
    # combine home and away stats
    team_combined = pd.concat([h_df, a_df]).sort_values(by="date")
    # update dataframe with rolling averages
    historical_data.update(team_combined[[f"{col}_rolling" for col in cols]])

historical_data.dropna(subset=[f"{col}_rolling" for col in cols], inplace=True)


newer_stats = historical_data.columns.tolist()

newer_predictors = [
    stat
    for stat in newer_stats
    if (stat.startswith("h_") or stat.startswith("a_")) and stat not in drop_stats
]

top_10 = make_predictions(newer_predictors, historical_data)


# newest_predictors = [stat for stat in newer_predictors if stat not in some_pred]

newest_predictors = top_10["feature"][0:10].tolist()

make_predictions(newest_predictors, historical_data)
