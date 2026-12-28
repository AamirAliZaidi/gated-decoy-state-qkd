import argparse
import math
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from qkd import data, parallel, predictors
from qkd.gate import OFFSET_KM, SHORT_SEARCH, THRESHOLD_KM, CutoffPolynomial, cutoff_inputs, search
from qkd.protocols import PROTOCOLS

ROOT = Path(__file__).resolve().parent
VARIANTS = ("MLP", "CUT")
NEAR_CUTOFF_KM = 5.0


class Networks:
    def __init__(self, protocol, training_points, config):
        self.protocol, self.seeds = protocol, range(config["seeds"])
        self.cutoff = CutoffPolynomial(training_points)
        Y = data.settings_of(protocol, training_points)
        self.scale = Y.std(0)
        self.members = {}
        for variant in VARIANTS:
            X = self.inputs(variant, *(training_points[k] for k in ("Y0", "ed", "N", "L_km")), self.cutoff.training_cutoffs)
            for seed in self.seeds:
                self.members[variant, seed] = predictors.Predictor("MLP", seed, config, X, Y)

    def inputs(self, variant, Y0, ed, N, L, cutoff=None):
        X = data.inputs(Y0, ed, N, L)
        if variant == "MLP":
            return X
        return np.hstack([X, cutoff_inputs(L, self.cutoff(Y0, ed, N) if cutoff is None else cutoff)])

    def answers(self, Y0, ed, N, L):
        return {(variant, seed): member(self.inputs(variant, Y0, ed, N, L))
                for (variant, seed), member in self.members.items()}

    def score_columns(self, settings, points):
        columns = {f"{variant}_s{seed}": (data.ratio(self.protocol, settings[variant, seed], points), ".5f")
                   for variant in VARIANTS for seed in self.seeds}
        for variant in VARIANTS:
            spread = data.disagreement([settings[variant, seed] for seed in self.seeds], self.scale)
            columns[f"dis_{variant.lower()}"] = (spread, ".4f")
        return columns


def answer_block(regime, networks, settings, points, beyond):
    raw = networks.cutoff.raw(points["Y0"], points["ed"], points["N"])
    return {
        "regime": ([regime] * len(raw), "s"),
        "idx": (range(len(raw)), "d"),
        "curve": (points["curve"].astype(int), "d"),
        "L_km": (points["L_km"], ".4f"),
        "share_of_cutoff": (data.position(points), ".4f"),
        "beyond": (beyond, ".4f"),
        "cutoff_hat": (networks.cutoff.clip(raw), ".3f"),
        "cutoff_raw": (raw, ".3f"),
        **networks.score_columns(settings, points)}


def wrong_input_blocks(networks, sample, conditions):
    conditions = {"clean": (sample["Y0"], sample["ed"], sample["L_km"]), **conditions}
    blocks = []
    for name, (Y0, ed, L) in conditions.items():
        settings = networks.answers(Y0, ed, sample["N"], L)
        blocks.append({
            "condition": ([name] * len(L), "s"),
            "curve": (sample["curve"].astype(int), "d"),
            "L_km": (sample["L_km"], ".4f"),
            "share_of_cutoff": (data.position(sample), ".4f"),
            "Y0_used": (Y0, ".6g"),
            "ed_used": (ed, ".5f"),
            "L_used": (L, ".4f"),
            "cutoff_hat_used": (networks.cutoff(Y0, ed, sample["N"]), ".3f"),
            **networks.score_columns(settings, sample)})
    return blocks


def search_block(task):
    name, rows = task
    protocol = PROTOCOLS[name]
    results = []
    for settings, L, Y0, ed, N, best, row, converge in rows:
        _, rate, evaluations, scratch = search(protocol, settings, L, Y0, ed, N, SHORT_SEARCH, row)
        short = (rate / best, evaluations, int(scratch))
        if converge and not scratch:
            _, rate, evaluations, scratch = search(protocol, settings, L, Y0, ed, N, None, row)
        converged = (rate / best, evaluations, int(scratch)) if converge else (None, None, None)
        results.append(short + converged)
    return results


def search_blocks(protocol, cases, workers):
    tasks, sizes = [], []
    for settings, points, converge in cases.values():
        start = np.clip(settings, protocol.low, protocol.high)
        rows = [(start[j], *(float(points[k][j]) for k in ("L_km", "Y0", "ed", "N", "R")), j, bool(converge[j]))
                for j in range(len(start))]
        tasks += [(protocol.name, rows[i:i + 120]) for i in range(0, len(rows), 120)]
        sizes.append(len(rows))
    results = [row for block in parallel.run(search_block, tasks, workers, "search blocks", 50) for row in block]
    blocks, first = [], 0
    for (case, (settings, points, _)), size in zip(cases.items(), sizes):
        regime, variant, seed = case
        columns = list(zip(*results[first:first + size]))
        blocks.append({
            "regime": ([regime] * size, "s"),
            "variant": ([variant] * size, "s"),
            "seed": ([seed] * size, "d"),
            "idx": (range(size), "d"),
            "ratio_pred": (data.ratio(protocol, settings, points), ".4f"),
            "ratio_r55": (columns[0], ".4f"),
            "nfev_r55": (columns[1], "d"),
            "scratch_r55": (columns[2], "d"),
            "ratio_rfull": (columns[3], ".4f"),
            "nfev_rfull": (columns[4], "d"),
            "scratch_rfull": (columns[5], "d")})
        first += size
    return blocks


def points_to_converge(protocol, networks, settings, points, threshold, every_point):
    near = networks.cutoff(points["Y0"], points["ed"], points["N"]) - points["L_km"] <= NEAR_CUTOFF_KM
    ratio = data.ratio(protocol, settings, points)
    return near | (ratio <= 0.0) | (ratio < threshold) | every_point


def time_queries(protocol, networks, train, test, count):
    clock = time.perf_counter
    threshold = THRESHOLD_KM[protocol.name]["MLP"]
    sample = data.sample_by_band(test, count)
    order = np.random.default_rng(5).permutation(len(sample))
    share = data.position(test)
    band = np.searchsorted([0.5, 0.8, 0.95], share, side="right")
    X = data.inputs_of(train)
    low, high = X.min(0), X.max(0)
    reference = int(sample[np.argmax(band[sample] == 1)])
    reference_settings = np.array([test[name][reference] for name in protocol.settings])
    reference_point = tuple(float(test[k][reference]) for k in ("L_km", "Y0", "ed", "N"))

    def reference_us():
        best = math.inf
        for _ in range(5):
            started = clock()
            for _ in range(60):
                protocol.rate(reference_settings, *reference_point)
            best = min(best, (clock() - started) / 60)
        return 1e6 * best

    def one_query(i, reference_time):
        L, Y0, ed, N, best = (float(test[k][i]) for k in ("L_km", "Y0", "ed", "N", "R"))
        row = dict(idx=i, band=int(band[i]), curve=int(test["curve"][i]), L_km=L, share_of_cutoff=float(share[i]),
                   bench_us=reference_time)
        started = clock()
        cutoff = networks.cutoff.one(Y0, ed, N)
        row["t_poly_us"] = 1e6 * (clock() - started)
        row["cutoff_hat"] = cutoff
        started = clock()
        x = np.array([math.log10(Y0), ed, math.log10(N), L])
        checks = (cutoff - L <= threshold, np.any((x < low) | (x > high)))
        row["t_logic_us"] = 1e6 * (clock() - started)
        row["outside"] = int(checks[1])
        started = clock()
        settings, rate, evaluations = protocol.search.search_from_scratch(L, Y0, ed, N, seed=i)
        seconds = clock() - started
        row.update(scratch_ratio=(rate if settings is not None else 0.0) / best, scratch_nfev=evaluations,
                   t_scratch_ms=1e3 * seconds)
        for variant in VARIANTS:
            started = clock()
            x = np.array([math.log10(Y0), ed, math.log10(N), L])
            if variant == "CUT":
                x = np.concatenate([x, [L / cutoff, math.log10(max(cutoff - L, 0.0) + OFFSET_KM)]])
            answer = np.minimum(np.maximum(networks.members[variant, 0].one(x), protocol.low), protocol.high)
            row[f"{variant}_t_fwd_us"] = 1e6 * (clock() - started)
            started = clock()
            rate = protocol.rate(answer, L, Y0, ed, N)
            row[f"{variant}_t_check_us"] = 1e6 * (clock() - started)
            row[f"{variant}_ratio_pred"] = rate / best
            for label, limit in (("r55", SHORT_SEARCH), ("rfull", None)):
                started = clock()
                _, rate, evaluations, scratch = search(protocol, answer, L, Y0, ed, N, limit, i)
                seconds = clock() - started
                row.update({f"{variant}_ratio_{label}": rate / best, f"{variant}_nfev_{label}": evaluations,
                            f"{variant}_scratch_{label}": int(scratch), f"{variant}_t_{label}_ms": 1e3 * seconds})
        return row

    rows = []
    with threadpool_limits(1):
        reference_time = reference_us()
        for i in sample[order][:3]:
            one_query(int(i), reference_time)
        for k, i in enumerate(sample[order]):
            if k % 25 == 0 and k > 0:
                reference_time = reference_us()
            rows.append(one_query(int(i), reference_time))
        final_time = reference_us()
    for row in rows:
        row["bench_end_us"] = final_time
    return {name: ([row[name] for row in rows], "d" if isinstance(value, int) else ".6g") for name, value in rows[0].items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=PROTOCOLS, required=True)
    parser.add_argument("--curves", choices=["test", "fresh"], required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=parallel.default_workers())
    args = parser.parse_args()

    protocol = PROTOCOLS[args.protocol]
    config = predictors.QUICK if args.quick else predictors.FULL
    out = args.out or ROOT / ("quick" if args.quick else "results")
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"{protocol.name}_{args.curves}"
    train = data.load(ROOT / "data" / f"{protocol.name}_train.csv.gz")
    test = data.load(ROOT / "data" / f"{protocol.name}_test.csv.gz")
    scored = data.load(ROOT / "data" / f"{protocol.name}_{args.curves}.csv.gz")
    if args.quick:
        train, test, scored = data.first_curves(train, 150), data.first_curves(test, 24), data.first_curves(scored, 24)
    thresholds = dict(base=0.9, shift=0.5) if args.quick else dict(base=0.999, shift=0.99)

    regimes = data.regimes(protocol, train, scored)
    blocks, cases = [], {}
    for regime in ["base"] if args.curves == "fresh" else ["base", "extrap_Y0", "extrap_N", "valid"]:
        points = regimes[regime]["test"]
        networks = Networks(protocol, data.subset(train, regimes[regime]["train"]), config)
        settings = networks.answers(*(points[k] for k in ("Y0", "ed", "N", "L_km")))
        blocks.append(answer_block(regime, networks, settings, points, regimes[regime]["beyond"]))
        print(f"{protocol.title} {regime}: networks trained", flush=True)
        if regime == "base":
            base = networks
        if regime != "valid":
            for variant, seed in sorted(networks.members):
                if regime == "base" or seed == 0:
                    threshold = thresholds["base" if regime == "base" else "shift"]
                    converge = points_to_converge(protocol, networks, settings[variant, seed], points, threshold,
                                                  regime == "base" and seed == 0)
                    cases[regime, variant, seed] = (settings[variant, seed], points, converge)
    data.write_table(out / f"{prefix}_answers.csv.gz", blocks)

    if args.curves == "fresh":
        settings = base.answers(*(test[k] for k in ("Y0", "ed", "N", "L_km")))
        block = answer_block("retest", base, settings, test, np.zeros(len(test["R"])))
        data.write_table(out / f"{prefix}_calibration.csv.gz", [block])
    else:
        sample = data.subset(test, data.sample_by_band(test, config["wrong_input_points"]))
        conditions = {name: data.wrong_inputs(sample, kind, level, 1000 + i)
                      for i, (name, kind, level) in enumerate(data.wrong_input_conditions(protocol))}
        data.write_table(out / f"{prefix}_wrong_inputs.csv.gz", wrong_input_blocks(base, sample, conditions))

    cases = dict(sorted(cases.items(), key=lambda item: (item[0][0] != "base", item[0])))
    data.write_table(out / f"{prefix}_searches.csv.gz", search_blocks(protocol, cases, args.workers))

    if args.curves == "test":
        timing = time_queries(protocol, base, train, test, 24 if args.quick else protocol.timing_points)
        data.write_table(out / f"{prefix}_timing.csv.gz", [timing])


if __name__ == "__main__":
    main()
