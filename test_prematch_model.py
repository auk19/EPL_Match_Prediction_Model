"""Checks that no feature can see the match it is predicting, or any later one."""

import pandas as pd

from prematch_model import STATS, build_features, load_matches


def test_features_ignore_this_match_and_later_ones():
    matches = load_matches()
    before = build_features(matches)
    for cut in (0, 500, 1500, len(matches) - 1):
        changed = matches.copy()
        for side in ("h", "a"):
            for stat in STATS:
                changed.loc[cut:, f"{side}_{stat}"] = 99.0
        changed.loc[cut:, "result"] = 0
        after = build_features(changed)
        pd.testing.assert_frame_equal(before.loc[:cut], after.loc[:cut], check_like=True)


def test_after_match_probabilities_are_dropped():
    assert not {"h_w", "h_d", "h_l"} & set(load_matches().columns)
