"""M5 flare forecasts: climatology, persistence, logistic regression and LightGBM, isotonic-calibrated.

Models are fitted on train only. Probabilities for train rows are out-of-fold, and the isotonic map is fitted on them,
so val and test see a map that never saw them. Thresholds come from train; hysteresis is tuned on val.
Test metrics are written only with --score-test, once: the script refuses to overwrite them.
"""

import argparse
import itertools
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from alerts import hysteresis
from data_io.goes import class_to_flux
from features import build_features
from models.labels import make_labels
from models.metrics import best_threshold, skill

STRIDE = 5  # training rows every 5 min; neighbouring minutes are nearly identical
FOLDS = 4
ON_LEVELS = (0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
# LightGBM settings picked on val from three candidates (300 trees/15 leaves overfit the train period)
MODELS = {
    "logistic": lambda: make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=500)
    ),
    "lightgbm": lambda: lgb.LGBMClassifier(
        n_estimators=150,
        learning_rate=0.03,
        num_leaves=7,
        min_child_samples=500,
        reg_lambda=10,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=0,
        verbose=-1,
    ),
}


def split_labels(index: pd.DatetimeIndex) -> np.ndarray:
    out = np.full(len(index), "", dtype=object)
    for name in ("train", "val", "test"):
        lo, hi = (t.tz_localize(None) for t in config.split_window(name))
        out[(index >= lo) & (index < hi)] = name
    return out


def out_of_fold(
    make, X: pd.DataFrame, y: np.ndarray, train: np.ndarray, sample: np.ndarray, gap: pd.Timedelta
) -> np.ndarray:
    """Predict every train row from a model that saw no train data within `gap` of its block."""
    rows = np.flatnonzero(train)
    edges = np.array_split(X.index[rows], FOLDS)
    pred = np.full(len(X), np.nan)
    for block in edges:
        held = (X.index >= block[0]) & (X.index <= block[-1]) & train
        far = ((X.index < block[0] - gap) | (X.index > block[-1] + gap)) & sample
        model = make().fit(X[far], y[far])
        pred[held] = model.predict_proba(X[held])[:, 1]
    return pred


def forecast_one(X, y, usable, persistence, split, gap) -> dict:
    """All models for one (class, horizon). Returns probabilities per model plus the train-chosen thresholds."""
    train = (split == "train") & usable
    sample = np.zeros(len(X), bool)
    sample[np.flatnonzero(train)[::STRIDE]] = True
    climatology = float(y[train].mean())
    probs, thresholds = {"climatology": np.full(len(X), climatology), "persistence": persistence.astype(float)}, {}
    for name, make in MODELS.items():
        oof = out_of_fold(make, X, y, train, sample, gap)
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof[train], y[train])
        raw = make().fit(X[sample], y[sample]).predict_proba(X)[:, 1]
        probs[name] = np.where(train, iso.predict(np.nan_to_num(oof)), iso.predict(raw))
        thresholds[name] = best_threshold(y[train], probs[name][train])
    thresholds.update(climatology=1.1, persistence=0.5)
    return {"probs": probs, "thresholds": thresholds, "climatology": climatology}


def evaluate(result, y, usable, split, which) -> list[dict]:
    rows = []
    mask = (split == which) & usable
    for name, prob in result["probs"].items():
        rows.append(
            {
                "model": name,
                **skill(y[mask], prob[mask] >= result["thresholds"][name], prob[mask], result["climatology"]),
            }
        )
    return rows


def diagnostics_plot(items, path) -> None:
    """Reliability diagram and TSS-vs-threshold curve of the calibrated LightGBM on val (30 min)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    thresholds = np.linspace(0.01, 0.99, 99)
    for label, (y, prob) in items.items():
        bins = pd.qcut(prob, 10, duplicates="drop")
        table = pd.DataFrame({"p": prob, "y": y}).groupby(bins, observed=True).mean()
        axes[0].plot(table.p, table.y, "o-", label=label)
        axes[1].plot(thresholds, [skill(y, prob >= g)["tss"] for g in thresholds], label=label)
    axes[0].plot([0, 1], [0, 1], "k:", lw=1)
    axes[0].set(xlabel="forecast probability (decile mean)", ylabel="observed frequency", title="Reliability, val")
    axes[1].set(xlabel="threshold", ylabel="TSS", title="TSS vs threshold, val")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def alert_series(index, prob, usable, which):
    """Probability on the split's full minute grid (NaN where there is no forecast) and positions of usable rows."""
    lo, hi = (t.tz_localize(None) for t in config.split_window(which))
    grid = pd.date_range(lo, hi, freq="1min", inclusive="left")
    full = pd.Series(prob, index).reindex(grid).to_numpy()
    return full, grid.get_indexer(index[usable])


def tune_hysteresis(full, keep, y) -> pd.DataFrame:
    rows = []
    for on, ratio, k in itertools.product(ON_LEVELS, (0.5, 0.75, 1.0), (1, 3, 5)):
        rows.append(
            {"on": round(on, 2), "off_ratio": ratio, "k": k, **skill(y, hysteresis(full, on, on * ratio, k)[keep])}
        )
    return pd.DataFrame(rows).sort_values("tss", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-test", action="store_true", help="score the test split (writes once)")
    args = parser.parse_args()
    model_cfg = config.load("model")
    out = config.ROOT / "reports/forecast"
    test_file = out / "test_metrics.csv"
    if args.score_test and test_file.exists():
        raise SystemExit(f"{test_file} exists: the test split is scored once")
    out.mkdir(parents=True, exist_ok=True)

    joint = pd.read_parquet(config.path("processed") / "joint_1min.parquet")
    X = build_features(joint)
    flares = pd.read_parquet(config.path("interim") / "goes_flares.parquet")
    flares = flares[flares.satellite == "g18"]
    own = pd.read_parquet(config.path("catalogue") / "sxr_events.parquet")
    own = own.assign(
        start=own.start.dt.tz_localize(None),
        end=own.end.dt.tz_localize(None),
        peak_flux=class_to_flux(own.goes_class_est),
    )
    split = split_labels(X.index)
    covered = X.log_rate.notna().to_numpy()
    gap = pd.Timedelta(hours=model_cfg["split_gap_h"])
    metrics, tuning, params, curves = [], [], {}, {}
    for horizon in model_cfg["labels"]["horizons_min"]:
        predictions = pd.DataFrame(index=X.index)
        for letter in model_cfg["labels"]["target_classes"]:
            y, usable, persistence = make_labels(X.index, flares, horizon, letter)
            usable &= covered
            result = forecast_one(X, y, usable, persistence, split, gap)
            for which in ("train", "val", *(["test"] if args.score_test else [])):
                for row in evaluate(result, y, usable, split, which):
                    metrics.append({"split": which, "class": f"{letter}+", "horizon_min": horizon, **row})
            predictions[f"p_{letter}"] = result["probs"]["lightgbm"]
            # S3: the same forecasts scored against our own SXR catalogue instead of GOES
            y_own, usable_own, _ = make_labels(X.index, own, horizon, letter)
            rows = (split == "val") & usable_own & covered
            prob = predictions[f"p_{letter}"].to_numpy()[rows]
            metrics.append(
                {
                    "split": "val",
                    "class": f"{letter}+",
                    "horizon_min": horizon,
                    "model": "lightgbm [SXR labels]",
                    **skill(y_own[rows], prob >= result["thresholds"]["lightgbm"], prob, result["climatology"]),
                }
            )
            name = f"{letter}+_{horizon}min"
            if horizon == 30:
                mask = (split == "val") & usable
                curves[f"{letter}+ 30 min"] = (y[mask], result["probs"]["lightgbm"][mask])
            for which in ("val", *(["test"] if args.score_test else [])):
                rows = split == which
                full, keep = alert_series(X.index[rows], predictions[f"p_{letter}"][rows], usable[rows], which)
                if which == "val":
                    ranked = tune_hysteresis(full, keep, y[rows][usable[rows]])
                    best = ranked.iloc[0]
                    params[name] = {"on": best.on, "off": round(best.on * best.off_ratio, 3), "k": int(best.k)}
                    tuning.append(ranked.head(5).assign(**{"class": f"{letter}+", "horizon_min": horizon}))
                state = hysteresis(full, **params[name])[keep]
                metrics.append(
                    {
                        "split": which,
                        "class": f"{letter}+",
                        "horizon_min": horizon,
                        "model": "lightgbm+hysteresis",
                        **skill(y[rows][usable[rows]], state),
                    }
                )
        predictions["split"] = split
        predictions = predictions[covered & (split != "")]
        predictions.to_parquet(config.path("processed") / f"predictions_{horizon}min.parquet")
        print(f"horizon {horizon} min done", flush=True)
    figures = config.path("reports") / "forecast/figures"
    figures.mkdir(parents=True, exist_ok=True)
    diagnostics_plot(curves, figures / "val_reliability_tss.png")
    table = pd.DataFrame(metrics)
    table[table.split != "test"].to_csv(out / "metrics.csv", index=False)
    pd.concat(tuning).to_csv(out / "hysteresis_val_top5.csv", index=False)
    (out / "hysteresis.json").write_text(json.dumps(params, indent=2) + "\n")
    if args.score_test:
        table[table.split == "test"].to_csv(test_file, index=False)
    shown = table[(table.split == "val") & (table.horizon_min == 30)]
    print(shown.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
