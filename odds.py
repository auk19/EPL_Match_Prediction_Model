"""Download Bet365 pre-match and closing odds from football-data.co.uk into odds.csv."""

import pandas as pd

URL = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"
SEASONS = range(2019, 2025)
COLUMNS = ["B365H", "B365D", "B365A", "B365CH", "B365CD", "B365CA"]

# football-data.co.uk name -> Understat name, where they differ
TEAM_NAMES = {
    "Man City": "Manchester City",
    "Man United": "Manchester United",
    "Newcastle": "Newcastle United",
    "Nott'm Forest": "Nottingham Forest",
    "West Brom": "West Bromwich Albion",
    "Wolves": "Wolverhampton Wanderers",
}


def main():
    frames = []
    for season in SEASONS:
        code = f"{season % 100:02d}{(season + 1) % 100:02d}"
        df = pd.read_csv(URL.format(code=code), encoding="utf-8-sig")
        df = df[["HomeTeam", "AwayTeam", "FTHG", "FTAG", *COLUMNS]]
        df = df.dropna(subset=["HomeTeam"]).copy()
        df["season"] = season
        frames.append(df)
    odds = pd.concat(frames, ignore_index=True)
    odds["team_h"] = odds["HomeTeam"].replace(TEAM_NAMES)
    odds["team_a"] = odds["AwayTeam"].replace(TEAM_NAMES)
    keep = ["season", "team_h", "team_a", "FTHG", "FTAG", *COLUMNS]
    odds[keep].to_csv("odds.csv", index=False)
    print(f"Saved odds for {len(odds)} matches")


if __name__ == "__main__":
    main()
