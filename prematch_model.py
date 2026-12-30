"""Predict EPL results using only what was known before kickoff.

model.py is given shots and expected goals from the match it predicts, and its
"odds" (h_w, h_d, h_l) are Understat's estimate made after the match. Here every
feature comes from earlier matches, and the comparison is with real Bet365 odds.

Seasons are split by time:
  train     2019/20 to 2022/23
  validate  2023/24, the only season used to choose a model
  test      2024/25, scored once with the chosen model

Run odds.py first if odds.csv is missing.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# scikit-learn 1.10+ warns that C will become alpha; C works on older versions too
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

VALIDATION_SEASON = 2023
TEST_SEASON = 2024
CLASSES = [-1, 0, 1]  # away win, draw, home win

STATS = ["goals", "xg", "shot", "shotOnTarget", "deep", "ppda"]
START_ELO, PROMOTED_ELO = 1500.0, 1400.0
ELO_K, HOME_ADVANTAGE = 20.0, 60.0
SHORT_SPAN, LONG_SPAN = 5, 20
MAX_REST_DAYS = 14


def load_matches(path="matches.csv"):
    df = pd.read_csv(path, parse_dates=["date"]).dropna(subset=["h_goals"])
    # Understat's after-the-match probabilities must never reach the model
    df = df.drop(columns=["h_w", "h_d", "h_l"])
    df["result"] = np.sign(df["h_goals"] - df["a_goals"]).astype(int)
    return df.sort_values("date", kind="stable").reset_index(drop=True)


class Team:
    """Running form for one team, updated only after each match is played."""

    def __init__(self, elo):
        self.elo = elo
        self.form = {}
        self.last_played = None

    def update_form(self, stats):
        for name, value in stats.items():
            for span in (SHORT_SPAN, LONG_SPAN):
                key = f"{name}_{span}"
                weight = 2 / (span + 1)
                old = self.form.get(key, value)
                self.form[key] = old + weight * (value - old)


def build_features(matches):
    teams, rows = {}, []
    first_season = matches["season"].min()
    for m in matches.itertuples():
        start = START_ELO if m.season == first_season else PROMOTED_ELO
        home = teams.setdefault(m.team_h, Team(start))
        away = teams.setdefault(m.team_a, Team(start))

        # 1. Record what was known before kickoff
        row = {"elo_diff": home.elo - away.elo}
        for side, team in (("h", home), ("a", away)):
            rest = (m.date - team.last_played).days if team.last_played else MAX_REST_DAYS
            row[f"{side}_rest"] = min(rest, MAX_REST_DAYS)
            row.update({f"{side}_{key}": value for key, value in team.form.items()})
        rows.append(row)

        # 2. Only then learn from the result
        expected = 1 / (1 + 10 ** ((away.elo - home.elo - HOME_ADVANTAGE) / 400))
        margin = np.log1p(abs(m.h_goals - m.a_goals)) if m.result else 1.0
        change = ELO_K * margin * ((m.result + 1) / 2 - expected)
        home.elo += change
        away.elo -= change
        h = {s: getattr(m, f"h_{s}") for s in STATS}
        a = {s: getattr(m, f"a_{s}") for s in STATS}
        for team, own, other in ((home, h, a), (away, a, h)):
            stats = {f"{s}_for": own[s] for s in STATS}
            stats |= {f"{s}_against": other[s] for s in STATS}
            points = {1: 3, 0: 1, -1: 0}[m.result if team is home else -m.result]
            team.update_form({**stats, "points": points})
            team.last_played = m.date
    return pd.DataFrame(rows, index=matches.index)


def candidates():
    models = {
        f"logistic C={c}": make_pipeline(
            StandardScaler(), LogisticRegression(C=c, max_iter=5000)
        )
        for c in (0.001, 0.003, 0.01, 0.1)
    }
    for leaf in (10, 25, 50):
        models[f"random forest leaf={leaf}"] = RandomForestClassifier(
            n_estimators=500, min_samples_leaf=leaf, random_state=8, n_jobs=-1
        )
    return models


def odds_to_probabilities(odds, columns):
    """Away, draw, home probabilities with the bookmaker's margin removed."""
    inverse = 1 / odds[columns].to_numpy()
    return (inverse / inverse.sum(axis=1, keepdims=True))[:, ::-1]


def report(name, y, probabilities):
    picks = np.array(CLASSES)[probabilities.argmax(axis=1)]
    print(
        f"{name:<28} accuracy {accuracy_score(y, picks):.1%}   "
        f"log loss {log_loss(y, probabilities, labels=CLASSES):.3f}"
    )
    return picks == np.asarray(y)


def main():
    matches = load_matches()
    x = build_features(matches)
    y = matches["result"]
    season = matches["season"]

    train = season < VALIDATION_SEASON
    validate = season == VALIDATION_SEASON
    test = season == TEST_SEASON

    # A team's first ever match has no form yet: use the training average
    x = x.fillna(x[train].mean())

    print(f"Choosing a model on {VALIDATION_SEASON}/{VALIDATION_SEASON % 100 + 1}")
    losses = {}
    for name, model in candidates().items():
        model.fit(x[train], y[train])
        probabilities = model.predict_proba(x[validate])
        report(name, y[validate], probabilities)
        losses[name] = log_loss(y[validate], probabilities, labels=CLASSES)
    best = min(losses, key=losses.get)

    odds = matches[test].merge(
        pd.read_csv("odds.csv"), on=["season", "team_h", "team_a"], validate="1:1"
    )
    assert len(odds) == test.sum(), "some test matches have no odds"
    assert (odds["h_goals"] == odds["FTHG"]).all(), "odds matched to the wrong game"
    assert (odds["a_goals"] == odds["FTAG"]).all(), "odds matched to the wrong game"

    print(f"\n{test.sum()} unseen matches from {TEST_SEASON}/{TEST_SEASON % 100 + 1}")
    model = candidates()[best].fit(x[~test], y[~test])
    ours = report(best, y[test], model.predict_proba(x[test]))
    bookmaker = report(
        "Bet365 pre-match odds",
        y[test],
        odds_to_probabilities(odds, ["B365H", "B365D", "B365A"]),
    )
    report(
        "Bet365 closing odds",
        y[test],
        odds_to_probabilities(odds, ["B365CH", "B365CD", "B365CA"]),
    )
    print(f"{'Always pick home win':<28} accuracy {(y[test] == 1).mean():.1%}")

    rng = np.random.default_rng(8)
    gap = ours.astype(float) - bookmaker
    samples = rng.choice(gap, size=(10_000, len(gap))).mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    print(f"Model minus Bet365 pre-match: {gap.mean():+.1%} (95% range {low:+.1%} to {high:+.1%})")


if __name__ == "__main__":
    main()
