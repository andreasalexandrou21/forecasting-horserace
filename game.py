"""Beat the Model: game engine for the dashboard's Play tab.

The player sees the yield up to a hidden cutoff, draws the next 12 months, and scores
points for beating each model's forecast path. Model paths come from horserace.py so
the game races the same models as the dashboard.
"""

import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from horserace import (
    BOX_JENKINS_SPEC,
    FRED_PATH,
    MIN_EST,
    expanding_ols_forecast,
    fit_arima,
    load_data,
    mae,
    ols_direct_forecast,
)

STEPS = 12  # months the player draws
ROUNDS = 5
HORSE_POINTS = {"Naive": 100}  # for beating each model; precompute adds the rest
SKILL_MAX = 200  # bonus at zero error, falling to 0 at the best model's error
STREAK_AFTER = 2  # rounds in a row beating every model before the multiplier kicks in
STREAK_MULT = 1.5
HINTS = {"arima": 75, "ols": 75, "year": 50}  # cost of each paid hint
GREAT_ROUND = 350  # round points for the emoji burst; a casual player gets there 1 time in 8
# End-of-game emojis and message: the first row whose minimum score is reached.
VERDICTS = [
    (1500, "🏆💰", "Well done, Warren Buffett. The models want your autograph."),
    (1000, "🚀💸", "Hedge fund material. Keep this up and ARIMA is out of a job."),
    (600, "📈👏", "Solid analyst work. You did better than most flat lines."),
    (300, "😐🎲", "About what a flat line scores. The random walk sends its regards."),
    (-np.inf, "📉🤡", "Have you considered a marketing major?"),
]

CACHE = Path(__file__).parent / ".cache"


def game_pool(y):
    """Cutoffs (index of the last month the player sees) with at least MIN_EST months
    of history and STEPS months of actual data after them to score against."""
    return list(range(MIN_EST - 1, len(y) - STEPS))


def model_paths(y, cutoff, spec=None):
    """12-month paths each model forecasts from data up to and including `cutoff`.
    ARIMA: same fit as horserace.expanding_arima_forecast, one fit, all 12 steps.
    OLS: direct k-step, one fit per k on rows up to the cutoff."""
    spec = spec or BOX_JENKINS_SPEC
    z = 100 * np.log(y) if spec.get("log") else y
    train = z.iloc[: cutoff + 1]
    exog = future = None
    if spec.get("dummy") and train.index[-1] >= pd.Timestamp(spec["dummy"]):
        exog = (train.index == spec["dummy"]).astype(float)
        future = np.zeros(STEPS)
    fc = fit_arima(train, spec["order"], spec["trend"], exog).forecast(
        steps=STEPS, exog=future
    )
    arima = np.exp(fc.to_numpy() / 100) if spec.get("log") else fc.to_numpy()
    origin = y.index[cutoff].to_period("M")
    ols = [ols_direct_forecast(origin, k) for k in range(1, STEPS + 1)]
    return {
        "Naive": np.full(STEPS, float(y.iloc[cutoff])),
        "ARIMA": arima,
        "OLS": np.array(ols),
    }


def precompute(y):
    """{cutoff: model paths} for the whole pool, cached on disk while the data and
    the model code are unchanged. A cutoff whose fit fails is dropped from the pool.
    Also sets HORSE_POINTS from the mean path MAE ratio, so Naive pays 100."""
    root = Path(__file__).parent
    key = hashlib.md5(
        pd.util.hash_pandas_object(y).values.tobytes()
        + (root / "horserace.py").read_bytes()
        + (root / "src" / "ols" / "ols_horserace.py").read_bytes()
        + FRED_PATH.read_bytes()
        + Path(__file__).read_bytes()
    ).hexdigest()[:12]
    path = CACHE / f"game_paths_{key}.pkl"
    if path.exists():
        paths = pickle.loads(path.read_bytes())
        HORSE_POINTS.update(horse_points(y, paths))
        return paths
    paths = {}
    for c in game_pool(y):
        try:
            paths[c] = model_paths(y, c)
        except Exception as e:  # noqa: BLE001  any fit failure just drops the cutoff
            print(f"game: dropped cutoff {y.index[c]:%Y-%m}: {e}")
    CACHE.mkdir(exist_ok=True)
    path.write_bytes(pickle.dumps(paths))
    HORSE_POINTS.update(horse_points(y, paths))
    return paths


def horse_points(y, paths):
    """100 / (mean path MAE / naive's), rounded to 5: a model harder to beat pays more."""
    err = {
        m: np.mean(
            [
                mae(p[m] - y.iloc[c + 1 : c + 1 + STEPS].to_numpy())
                for c, p in paths.items()
            ]
        )
        for m in next(iter(paths.values()))
    }
    return {m: int(5 * round(20 * err["Naive"] / e)) for m, e in err.items()}


def score_round(user, actual, models, hints=(), streak=0):
    """Points for one round. `streak` = rounds in a row before this one in which the
    player beat every model. Returns the breakdown and the new streak."""
    user_mae = mae(np.asarray(user) - np.asarray(actual))
    model_mae = {m: mae(np.asarray(p) - np.asarray(actual)) for m, p in models.items()}
    beaten = {m: user_mae < e for m, e in model_mae.items()}
    wins = sum(HORSE_POINTS.get(m, 100) for m, b in beaten.items() if b)
    best = min(model_mae.values())
    skill = round(SKILL_MAX * max(0.0, 1 - user_mae / best)) if best > 0 else 0
    sweep = all(beaten.values())
    mult = STREAK_MULT if sweep and streak >= STREAK_AFTER else 1.0
    hint_cost = sum(HINTS[h] for h in hints)
    return {
        "user_mae": user_mae,
        "model_mae": model_mae,
        "beaten": beaten,
        "wins": wins,
        "skill": skill,
        "multiplier": mult,
        "hint_cost": hint_cost,
        "total": round((wins + skill) * mult) - hint_cost,
        "streak": streak + 1 if sweep else 0,
    }


def verdict(score):
    return next((emojis, text) for low, emojis, text in VERDICTS if score >= low)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    y, _ = load_data()
    pool = game_pool(y)
    assert pool[0] + 1 == MIN_EST and pool[-1] + STEPS == len(y) - 1

    c = pool[len(pool) // 2]
    p = model_paths(y, c)
    assert np.all(p["Naive"] == y.iloc[c]) and len(p["ARIMA"]) == STEPS
    # ARIMA(0,1,0) without drift forecasts a flat path at the last value: the naive path.
    for log in (False, True):
        rw = model_paths(y, c, {"order": (0, 1, 0), "trend": "n", "log": log})
        assert np.allclose(rw["ARIMA"], p["Naive"])

    assert len(p["OLS"]) == STEPS
    # The OLS path's first step is the dashboard's h=1 OLS forecast for that month.
    month = y.index[c + 1]
    fc, _ = expanding_ols_forecast(y, len(y) - (c + 1), 1)
    assert np.isclose(p["OLS"][0], fc[month])

    HORSE_POINTS.update(
        {"Naive": 100, "ARIMA": 150}
    )  # fixed values for the score tests
    actual = np.zeros(STEPS)
    models = {"Naive": np.full(STEPS, 1.0), "ARIMA": np.full(STEPS, 0.5)}
    # Error 0.25 beats both (MAE 1.0 and 0.5): 100 + 150 + round(200 * 0.5).
    s = score_round(np.full(STEPS, 0.25), actual, models)
    assert (s["wins"], s["skill"], s["total"], s["streak"]) == (250, 100, 350, 1)
    # Error 0.75 beats naive only: no skill bonus, streak broken.
    s = score_round(np.full(STEPS, 0.75), actual, models, streak=4)
    assert (s["total"], s["streak"], s["multiplier"]) == (100, 0, 1.0)
    # Hints subtract after the multiplier.
    s = score_round(np.full(STEPS, 0.25), actual, models, hints=["arima", "year"])
    assert s["total"] == 350 - 125
    # The multiplier applies on the third consecutive sweep, not the second.
    assert score_round(np.full(STEPS, 0.25), actual, models, streak=1)["total"] == 350
    s = score_round(np.full(STEPS, 0.25), actual, models, streak=2)
    assert (s["multiplier"], s["total"], s["streak"]) == (1.5, 525, 3)

    # Each message starts exactly at its minimum; hints can push a score below zero.
    texts = [(e, t) for _, e, t in VERDICTS]
    assert [verdict(s) for s in (1500, 1000, 600, 300, 299)] == texts
    assert [verdict(s) for s in (1499, 999, 599, 299, -200)] == [*texts[1:], texts[-1]]

    paths = precompute(y)
    assert len(paths) >= len(pool) - 5 and HORSE_POINTS["Naive"] == 100
    assert horse_points(y, {c: {"Naive": np.zeros(STEPS), "X": np.zeros(STEPS)}}) == {
        "Naive": 100,
        "X": 100,
    }
    print(f"points {HORSE_POINTS}")
    print(f"game self-check passed ({len(paths)} of {len(pool)} cutoffs playable)")
