from pathlib import Path

import numpy as np
import pandas as pd

from qkd import data, statistics
from qkd.gate import THRESHOLD_KM
from qkd.protocols import PROTOCOLS

ROOT = Path(__file__).resolve().parent.parent
NETWORKS = 5
FAILURE = 0.95
TOLERATED_LOSS = 0.05
FAMILIES = {"NN": "MLP", "HGB": "HistGB", "RF": "RandomForest", "KNN": "KNN"}


def read(name, kind):
    return pd.read_csv(ROOT / "results" / f"{name}_{kind}.csv.gz")


def read_points(name, kind):
    return data.load(ROOT / "data" / f"{name}_{kind}.csv.gz")


def family_ratio(table, family):
    column = FAMILIES[family]
    columns = [column] if column in table else [f"{column}_s{seed}" for seed in range(NETWORKS)]
    return table[columns].to_numpy(float).mean(axis=1)


def regime_rows(table, regime):
    return table[table["regime"] == regime].reset_index(drop=True)


def outside_training_box(name, curves, regime):
    train = read_points(name, "train")
    scored = data.regimes(PROTOCOLS[name], train, read_points(name, curves))[regime]
    return data.outside_box(data.inputs_of(data.subset(train, scored["train"])), data.inputs_of(scored["test"]))


class Answers:
    def __init__(self, table, variant="MLP"):
        self.ratio = table[[f"{variant}_s{seed}" for seed in range(NETWORKS)]].to_numpy(float).ravel()
        self.loss = 1.0 - self.ratio
        self.failed = self.ratio < FAILURE
        self.no_key = self.ratio <= 0.0
        self.network = np.tile(np.arange(NETWORKS), len(table))
        self.curve = self.spread(table["curve"])
        self.last = self.spread(table["share_of_cutoff"]) >= 0.9999
        self.disagreement = self.spread(table[f"dis_{variant.lower()}"])
        if "cutoff_hat" in table:
            self.distance = self.spread(table["cutoff_hat"] - table["L_km"])
        else:
            self.distance = self.spread(table["cutoff_hat_used"] - table["L_used"])

    @staticmethod
    def spread(values):
        return np.repeat(np.asarray(values), NETWORKS)

    def limits(self, calibration, cross_fitted=False):
        single, binned, disagreement = (np.empty(len(self.ratio)) for _ in range(3))
        fold = statistics.folds(self.curve) if cross_fitted else np.zeros(len(self.curve), int)
        for network in range(NETWORKS):
            for part in np.unique(fold):
                rows = (self.network == network) & (fold == part)
                known = calibration.network == network
                if cross_fitted:
                    known = known & (fold != part)
                single[rows] = statistics.single_bound(calibration.loss[known], int(rows.sum()))
                binned[rows] = statistics.binned_bound(calibration.loss[known], calibration.distance[known],
                                                       self.distance[rows])
                disagreement[rows] = np.percentile(calibration.disagreement[known], 95)
        return single, binned, disagreement


class Strategies:
    def __init__(self, name, curves, regime="base", variant="MLP"):
        self.answers = regime_rows(read(name, f"{curves}_answers"), regime)
        table = regime_rows(read(name, f"{curves}_searches"), regime)
        table = table[table["variant"] == variant].sort_values(["seed", "idx"])
        shape = (table["seed"].nunique(), len(self.answers))
        self.alone = table["ratio_pred"].to_numpy(float).reshape(shape)
        self.short = table["ratio_r55"].to_numpy(float).reshape(shape)
        converged = table["ratio_rfull"].to_numpy(float).reshape(shape)
        self.converged = np.where(np.isnan(converged), self.alone, converged)
        distance = (self.answers["cutoff_hat"] - self.answers["L_km"]).to_numpy(float)
        self.sent = ((distance <= THRESHOLD_KM[name][variant]) | (self.alone <= 0.0)
                     | outside_training_box(name, curves, regime))

    def ratios(self):
        return {"Network alone": self.alone,
                "Gate, short search": np.where(self.sent, self.short, self.alone),
                "Always short search": self.short,
                "Gate, converged search": np.where(self.sent, self.converged, self.alone),
                "Always converged search": np.where(self.sent, self.converged, 1.0)}


def loss_shares(name):
    strategies = Strategies(name, "fresh")
    answers = Answers(strategies.answers)
    gate = strategies.ratios()["Gate, converged search"].T.ravel()
    points = read_points(name, "fresh")
    remaining = Answers.spread(points["cutoff_km"] - points["L_km"])
    groups = {"last point": answers.last}
    edges = [0.0, 0.5, 1.0, 2.0, 5.0, np.inf]
    for a, b in zip(edges[:-1], edges[1:]):
        label = f"above {a:g}" if b == np.inf else f"{a:g} to {b:g}"
        groups[label] = (remaining > a) & (remaining <= b) & ~answers.last
    total = answers.loss.sum()
    return pd.DataFrame([dict(protocol=name, distance_to_cutoff_km=label,
                              loss_share_network_alone_pct=100 * answers.loss[rows].sum() / total,
                              loss_share_with_gate_pct=100 * (1.0 - gate[rows]).sum() / total,
                              share_of_all_points_pct=100 * rows.mean()) for label, rows in groups.items()])


def coverage_beyond_range(name):
    table = read(name, "test_answers")
    rows = []
    for regime, label in (("extrap_Y0", "dark counts"), ("extrap_N", "pulses")):
        scored = regime_rows(table, regime)
        inside = Answers(scored[scored["beyond"] <= 0])
        for bin_name, middle, mask in data.bins(regime, scored["beyond"].to_numpy()):
            answers = inside if bin_name == "in range" else Answers(scored[mask])
            _, bound, _ = answers.limits(inside, cross_fitted=bin_name == "in range")
            mean, low, high = statistics.bootstrap_mean(answers.loss <= bound + 1e-12, answers.curve)
            rows.append(dict(protocol=name, input=label, bin_decades=bin_name, plotted_at=middle,
                             coverage=mean, coverage_lo=low, coverage_hi=high))
    return pd.DataFrame(rows)
