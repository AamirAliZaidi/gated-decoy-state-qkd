import gzip

import numpy as np

LOG_Y0_LIMIT = -6.25
LOG_N_LIMIT = 12.5
BIN_EDGES = {"extrap_L": [0.0, 0.1, 0.2, 0.4, 0.8, 100.0],
             "extrap_Y0": [0.0, 0.25, 0.5, 0.75, 1.0, 1.5],
             "extrap_N": [0.0, 0.5, 1.0, 2.0]}
BANDS = [(0.0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.0001)]


def load(path):
    with gzip.open(path, "rt") as f:
        header = f.readline().strip().split(",")
        values = np.loadtxt(f, delimiter=",", ndmin=2)
    return {name: values[:, i].copy() for i, name in enumerate(header)}


def write_table(path, blocks):
    with gzip.open(path, "wt", newline="\n") as f:
        f.write(",".join(blocks[0]) + "\n")
        for block in blocks:
            columns = [["" if v is None else format(v, spec) for v in values] for values, spec in block.values()]
            f.writelines(",".join(row) + "\n" for row in zip(*columns))


def subset(points, rows):
    return {name: values[rows] for name, values in points.items()}


def first_curves(points, count):
    return subset(points, np.isin(points["curve"], np.unique(points["curve"])[:count]))


def inputs(Y0, ed, N, L):
    return np.column_stack([np.log10(Y0), ed, np.log10(N), L])


def inputs_of(points):
    return inputs(points["Y0"], points["ed"], points["N"], points["L_km"])


def settings_of(protocol, points):
    return np.column_stack([points[name] for name in protocol.settings])


def position(points):
    return points["L_km"] / points["cutoff_km"]


def outside_box(training_inputs, new_inputs):
    low, high = training_inputs.min(0), training_inputs.max(0)
    return np.any((new_inputs < low) | (new_inputs > high), axis=1)


def ratio(protocol, settings, points):
    settings = np.clip(settings, protocol.low, protocol.high)
    return protocol.rates(settings, points["L_km"], points["Y0"], points["ed"], points["N"]) / points["R"]


def regimes(protocol, train, test):
    n = len(train["R"])
    order = np.random.default_rng(12345).permutation(n)
    split = int(0.8 * n)
    log_y0, log_n = np.log10(train["Y0"]), np.log10(train["N"])
    limit = protocol.training_limit_km
    curves = np.unique(train["curve"])
    shuffled = np.random.default_rng(2027).permutation(curves)
    fitted = np.isin(train["curve"], shuffled[:int(0.8 * len(curves))])
    held_out = np.flatnonzero(~fitted)
    none = np.zeros(len(test["R"]))
    return {
        "base": dict(train=np.arange(n), test=test, beyond=none),
        "random": dict(train=np.sort(order[:split]), test=subset(train, np.sort(order[split:])),
                       beyond=np.zeros(n - split)),
        "extrap_L": dict(train=np.flatnonzero(train["L_km"] <= limit), test=test,
                         beyond=np.maximum(test["L_km"] - limit, 0.0) / limit),
        "extrap_Y0": dict(train=np.flatnonzero(log_y0 <= LOG_Y0_LIMIT), test=test,
                          beyond=np.maximum(np.log10(test["Y0"]) - LOG_Y0_LIMIT, 0.0)),
        "extrap_N": dict(train=np.flatnonzero(log_n <= LOG_N_LIMIT), test=test,
                         beyond=np.maximum(np.log10(test["N"]) - LOG_N_LIMIT, 0.0)),
        "valid": dict(train=np.flatnonzero(fitted), test=subset(train, held_out), beyond=np.zeros(len(held_out))),
    }


def bins(regime, beyond):
    edges = BIN_EDGES[regime]
    masks = [("in range", 0.0, beyond <= 0)]
    for a, b in zip(edges[:-1], edges[1:]):
        name = f"{a:g}-{b:g}" if b < 50 else f">{a:g}"
        masks.append((name, (a + b) / 2, (beyond > a) & (beyond <= b)))
    return masks


def wrong_input_conditions(protocol):
    small, middle, large = protocol.distance_errors_km
    return ([(f"Y0_{v:g}dec", "Y0", v) for v in (0.1, 0.2, 0.3)]
            + [(f"ed_{100 * v:.0f}pct", "ed", v) for v in (0.1, 0.2, 0.4)]
            + [(f"L_{v:g}km", "L", v) for v in (small, middle, large)]
            + [("all_mix", "all", middle)])


def wrong_inputs(points, kind, level, seed):
    z_y0, z_ed, z_l = np.random.default_rng(seed).standard_normal((3, len(points["R"])))
    Y0, ed, L = points["Y0"].copy(), points["ed"].copy(), points["L_km"].copy()
    if kind in ("Y0", "all"):
        Y0 = Y0 * 10.0 ** ((0.2 if kind == "all" else level) * z_y0)
    if kind in ("ed", "all"):
        ed = np.clip(ed * (1.0 + (0.2 if kind == "all" else level) * z_ed), 1e-3, 0.2)
    if kind in ("L", "all"):
        L = np.maximum(L + level * z_l, 0.0)
    return Y0, ed, L


def sample_by_band(points, total):
    share = position(points)
    rng = np.random.default_rng(777)
    per_band = max(1, total // len(BANDS))
    chosen = []
    for a, b in BANDS:
        candidates = np.flatnonzero((share >= a) & (share < b))
        chosen.append(np.sort(rng.choice(candidates, min(per_band, len(candidates)), replace=False)))
    return np.concatenate(chosen)


def disagreement(predictions, scale):
    if len(predictions) < 2:
        return np.full(len(predictions[0]), np.nan)
    return (np.stack(predictions) / scale).std(axis=0).mean(axis=1)
