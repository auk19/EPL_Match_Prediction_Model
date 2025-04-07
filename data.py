import pandas as pd
import understatapi

client = understatapi.UnderstatClient()

ids = []
match_stats = []

# get data for each match


## get match ids for each season (2019-2025), including current season for fixtures that have been played
for season in range(2019, 2025):
    league_data = client.league(league="EPL").get_match_data(season=str(season))
    for match in league_data:
        ids.append(match["id"])


## get match stats for each match
for id in ids:
    try:
        match_info = client.match(match=id).get_match_info()
        match_stats.append(match_info)
        print(f"Successfully retrieved data for match ID {id}")
    except Exception as e:
        print(f"Error retrieving data for match ID {id}: {e}")


df = pd.DataFrame(match_stats)


df.drop(
    columns=["id", "fid", "league_id", "league"],
    inplace=True,
)

# get new season fixtures and add to df
df.to_csv("stats.csv", index=False)
