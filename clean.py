import pandas as pd
import numpy as np
import understatapi

client = understatapi.UnderstatClient()

df = pd.read_csv("stats.csv")
fixtures = pd.read_csv("fixtures.csv")

# clean and add data

## get ids for each team
team_ids = df[["team_h", "h"]].set_index("team_h")["h"].to_dict()

## update ids with newly promoted teams
team = client.league(league="EPL").get_team_data(season="2024")
for key, value in team.items():
    team_ids.update({value["title"]: value["id"]})

## standardize team names
team_name_mapping = {
    "Manchester Utd": "Manchester United",
    "Newcastle Utd": "Newcastle United",
    "Leicester City": "Leicester",
    "Wolves": "Wolverhampton Wanderers",
    "Ipswich Town": "Ipswich",
    "Nottingham Forest": "Nottingham Forest",
    "Everton": "Everton",
    "Arsenal": "Arsenal",
    "West Ham": "West Ham",
    "Brentford": "Brentford",
    "Chelsea": "Chelsea",
    "Brighton": "Brighton",
    "Tottenham": "Tottenham",
    "Fulham": "Fulham",
    "Crystal Palace": "Crystal Palace",
    "Manchester City": "Manchester City",
    "Southampton": "Southampton",
    "Aston Villa": "Aston Villa",
    "Bournemouth": "Bournemouth",
    "Liverpool": "Liverpool",
}

## map teams
fixtures["home"] = fixtures["home"].map(team_name_mapping).fillna(fixtures["home"])
fixtures["away"] = fixtures["away"].map(team_name_mapping).fillna(fixtures["away"])

## insert fixture data into df
fixtures_df = pd.DataFrame(
    {
        "h": fixtures["home"].map(team_ids),
        "a": fixtures["away"].map(team_ids),
        "date": fixtures["date"],
        "season": "2024",
        "h_goals": np.nan,
        "a_goals": np.nan,
        "team_h": fixtures["home"],
        "team_a": fixtures["away"],
        "h_xg": np.nan,
        "a_xg": np.nan,
        "h_w": np.nan,
        "h_d": np.nan,
        "h_l": np.nan,
        "h_shot": np.nan,
        "a_shot": np.nan,
        "h_shotOnTarget": np.nan,
        "a_shotOnTarget": np.nan,
        "h_deep": np.nan,
        "a_deep": np.nan,
        "a_ppda": np.nan,
        "h_ppda": np.nan,
    }
)

## get dates of fixtures
fixtures_df["date"] = pd.to_datetime(fixtures_df["date"])
latest_date = pd.to_datetime(df["date"]).max()

## add new fixtures to df
new_fixtures = fixtures_df.loc[fixtures_df["date"] > latest_date].copy()

## append fixture data to df
matches = pd.concat([df, new_fixtures], ignore_index=True)

matches.to_csv("matches.csv", index=False)
