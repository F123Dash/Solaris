"""Optional TCN forecast on the last 63 minutes of features; same labels, splits and metrics as forecast.py.

Needs PyTorch, which is not in pyproject.toml:
    .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu"""

import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression
from torch import nn

import config
from features import build_features
from models.labels import make_labels
from models.metrics import best_threshold, skill

forecast = config.script("forecast.py")

WINDOW = 63  # minutes of history = receptive field of the dilations below, 1 + 2 * (1 + 2 + 4 + 8 + 16)
DILATIONS = (1, 2, 4, 8, 16)
EPOCHS, BATCH, STRIDE = 4, 512, 5


class TCN(nn.Module):
    def __init__(self, n_in: int, channels: int = 32):
        super().__init__()
        layers, width = [], n_in
        for d in DILATIONS:  # left padding only, so the output at t sees inputs <= t
            layers += [nn.ConstantPad1d((2 * d, 0), 0.0), nn.Conv1d(width, channels, 3, dilation=d), nn.ReLU()]
            width = channels
        self.body, self.head = nn.Sequential(*layers), nn.Linear(channels, 1)

    def forward(self, x):  # x: (batch, features, time)
        return self.head(self.body(x)[:, :, -1]).squeeze(-1)


def windows(table: torch.Tensor, rows: np.ndarray) -> torch.Tensor:
    """(len(rows), features, WINDOW) history ending at each row."""
    offsets = torch.arange(-WINDOW + 1, 1)
    return table[torch.as_tensor(rows)[:, None] + offsets].transpose(1, 2)


def fit(table, rows, y) -> TCN:
    torch.manual_seed(0)
    model = TCN(table.shape[1])
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss = nn.BCEWithLogitsLoss()
    target = torch.as_tensor(y[rows], dtype=torch.float32)
    rng = np.random.default_rng(0)
    model.train()
    for _ in range(EPOCHS):
        order = rng.permutation(len(rows))
        for start in range(0, len(rows), BATCH):
            pick = order[start : start + BATCH]
            optimiser.zero_grad()
            loss(model(windows(table, rows[pick])), target[pick]).backward()
            optimiser.step()
    return model.eval()


@torch.no_grad()
def predict(model, table, rows) -> np.ndarray:
    out = [torch.sigmoid(model(windows(table, rows[i : i + 4096]))) for i in range(0, len(rows), 4096)]
    return torch.cat(out).numpy() if out else np.array([])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-test", action="store_true", help="also score the test split (writes once)")
    args = parser.parse_args()
    out = config.ROOT / "reports/forecast/tcn_metrics.csv"
    if args.score_test and out.exists() and (pd.read_csv(out).split == "test").any():
        raise SystemExit(f"{out} already holds test scores: the test split is scored once")
    model_cfg = config.load("model")
    X = build_features(pd.read_parquet(config.path("processed") / "joint_1min.parquet"))
    flares = pd.read_parquet(config.path("interim") / "goes_flares.parquet")
    flares = flares[flares.satellite == "g18"]
    split = forecast.split_labels(X.index)
    covered = X.log_rate.notna().to_numpy()
    covered[: WINDOW - 1] = False  # no full history at the very start
    train_rows = np.flatnonzero(split == "train")
    mean, std = X.iloc[train_rows].mean(), X.iloc[train_rows].std().replace(0, 1)
    table = torch.as_tensor(((X - mean) / std).fillna(0).to_numpy(np.float32))
    cut = X.index[train_rows[int(0.8 * len(train_rows))]]
    gap = pd.Timedelta(hours=model_cfg["split_gap_h"])
    scored = ("val", "test") if args.score_test else ("val",)
    rows_out = []
    for horizon in model_cfg["labels"]["horizons_min"]:
        for letter in model_cfg["labels"]["target_classes"]:
            y, usable, _ = make_labels(X.index, flares, horizon, letter)
            usable &= covered
            train = (split == "train") & usable
            fit_rows = np.flatnonzero(train & (X.index < cut - gap))[::STRIDE]
            calib_rows = np.flatnonzero(train & (X.index >= cut))
            model = fit(table, fit_rows, y)
            iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
            calib = iso.fit_transform(predict(model, table, calib_rows), y[calib_rows])
            threshold = best_threshold(y[calib_rows], calib)
            climatology = float(y[train].mean())
            for which in scored:
                rows = np.flatnonzero((split == which) & usable)
                prob = iso.predict(predict(model, table, rows))
                result = skill(y[rows], prob >= threshold, prob, climatology)
                rows_out.append(
                    {"split": which, "class": f"{letter}+", "horizon_min": horizon, "model": "tcn", **result}
                )
            print(pd.DataFrame(rows_out[-len(scored) :]).round(3).to_string(index=False), flush=True)
    table = pd.DataFrame(rows_out)
    if not args.score_test and out.exists():  # keep the published test rows: the test split is scored once
        table = pd.concat([table, (old := pd.read_csv(out))[old.split == "test"]])
    table.to_csv(out, index=False)


if __name__ == "__main__":
    main()
