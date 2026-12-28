import numpy as np
import pandas as pd

from qkd import data, statistics
from qkd.gate import THRESHOLD_KM
from qkd.protocols import PROTOCOLS
from qkd.results import (FAILURE, FAMILIES, ROOT, TOLERATED_LOSS, Answers, Strategies, family_ratio,
                         outside_training_box, read, regime_rows)

NAMES = list(PROTOCOLS)
THRESHOLD_GRID = [0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 7.5, 10, 15, 20, 30, 50, 75, 100]
TABLE_1_BINS = [("Distance, 20 to 40%", "extrap_L", "0.2-0.4"), ("Distance, 40 to 80%", "extrap_L", "0.4-0.8"),
                ("Dark counts, 1 to 1.5 dec.", "extrap_Y0", "1-1.5"), ("Pulses, 1 to 2 dec.", "extrap_N", "1-2")]


def lead(table, curves):
    means = {family: family_ratio(table, family).mean() for family in FAMILIES}
    first, second = sorted(means, key=means.get, reverse=True)[:2]
    difference = family_ratio(table, first) - family_ratio(table, second)
    _, low, _ = statistics.bootstrap_mean(difference, table["curve"], all_curves=curves, resamples=4000)
    return means, first if low > 0 else ""


def shift_tables(name):
    points, wrong = read(name, "shift_points"), read(name, "shift_wrong_inputs")
    curves = points.loc[points["regime"] == "base", "curve"].unique()
    beyond = {}
    for regime in data.BIN_EDGES:
        rows = regime_rows(points, regime)
        for label, _, mask in data.bins(regime, rows["beyond"].to_numpy()):
            beyond[regime, label] = lead(rows[mask], curves)
    conditions = {condition: rows for condition, rows in wrong.groupby("condition", sort=False)}
    wrong_leads = {condition: lead(rows, curves) for condition, rows in conditions.items()}
    unseen = lead(regime_rows(points, "base"), curves)
    return unseen, beyond, wrong_leads, conditions, curves


def table_1():
    columns = []
    for name in NAMES:
        unseen, beyond, wrong, conditions, _ = shift_tables(name)
        small, _, large = (f"L_{v:g}km" for v in PROTOCOLS[name].distance_errors_km)
        rows = {"Unseen curves": (unseen, None)}
        rows.update({label: (beyond[regime, part], None) for label, regime, part in TABLE_1_BINS})
        for label, condition in (("No error (same points)", "clean"), ("Dark counts, 0.1 dec.", "Y0_0.1dec"),
                                 ("Misalignment, 40%", "ed_40pct"), ("Distance, small error", small),
                                 ("Distance, large error", large), ("All three", "all_mix")):
            rows[label] = (wrong[condition], conditions[condition]["search_ratio"].mean())
        table = {}
        for label, ((means, best), search) in rows.items():
            table[label] = {family: f"{100 * value:.1f}{'*' if family == best else ''}" for family, value in means.items()}
            table[label]["Search"] = "" if search is None else f"{100 * search:.1f}"
        columns.append(pd.DataFrame(table).T)
    return pd.concat(columns, axis=1, keys=[PROTOCOLS[name].title for name in NAMES])


def table_2():
    columns = []
    for name in NAMES:
        answers = Answers(read(name, "fresh_answers"))
        single, binned, disagreement = answers.limits(Answers(read(name, "fresh_calibration")))
        signals = {
            "Distance to the cutoff": (answers.distance <= THRESHOLD_KM[name]["MLP"], -answers.distance, None),
            "Seed disagreement": (answers.disagreement > disagreement, answers.disagreement, None),
            "Formula check": (answers.no_key, answers.no_key, None),
            "Bound, all points": (single > TOLERATED_LOSS, None, single),
            "Bound, binned": (binned > TOLERATED_LOSS, binned, binned)}
        rows = {}
        for label, (flag, score, bound) in signals.items():
            covered = None if bound is None else answers.loss <= bound + 1e-12
            rows[label] = {
                "Flag": f"{100 * flag.mean():.1f}", "Caught": f"{100 * flag[answers.failed].mean():.1f}",
                "AUC": "" if score is None else f"{statistics.auc(score, answers.failed):.3f}",
                "Coverage, all": "" if bound is None else f"{100 * covered.mean():.1f}",
                "Coverage, last": "" if bound is None else f"{100 * covered[answers.last].mean():.1f}"}
        columns.append(pd.DataFrame(rows).T)
    return pd.concat(columns, axis=1, keys=[PROTOCOLS[name].title for name in NAMES])


def timing(name):
    times = read(name, "test_timing")
    share = regime_rows(read(name, "test_answers"), "base")["share_of_cutoff"].to_numpy()
    weights = np.bincount(np.searchsorted([0.5, 0.8, 0.95], share, side="right"), minlength=4)

    def mean(values):
        band_means = [np.asarray(values, float)[times["band"] == band].mean() for band in range(4)]
        return float(np.average(band_means, weights=weights))

    network = times["MLP_t_fwd_us"] / 1e3
    checks = (times["MLP_t_check_us"] + times["t_logic_us"] + times["t_poly_us"]) / 1e3
    sent = ((times["cutoff_hat"] - times["L_km"] <= THRESHOLD_KM[name]["MLP"]) | (times["MLP_ratio_pred"] <= 0)
            | (times["outside"] > 0))
    milliseconds = {
        "Network alone": mean(network),
        "Gate, short search": mean(network + checks + sent * times["MLP_t_r55_ms"]),
        "Always short search": mean(network + times["MLP_t_r55_ms"]),
        "Gate, converged search": mean(network + checks + sent * times["MLP_t_rfull_ms"]),
        "Always converged search": mean(network + times["MLP_t_rfull_ms"]),
        "Search from scratch": mean(times["t_scratch_ms"])}
    scratch = times["scratch_ratio"]
    return milliseconds, 100 * mean(scratch), 100 * mean(scratch < FAILURE)


def table_3():
    columns = []
    for name in NAMES:
        strategies = Strategies(name, "fresh")
        milliseconds, scratch_ratio, scratch_failures = timing(name)
        sent = 100 * strategies.sent.mean()
        rows = {}
        for label, ratio in strategies.ratios().items():
            share = 0 if label == "Network alone" else sent if label.startswith("Gate") else 100
            rows[label] = {"Ratio": f"{100 * ratio.mean():.2f}", "Fail": f"{100 * (ratio < FAILURE).mean():.2f}",
                           "Sent": f"{share:.1f}".removesuffix(".0"), "Time (ms)": f"{milliseconds[label]:.2g}"}
        rows["Search from scratch"] = {"Ratio": f"{scratch_ratio:.1f}", "Fail": f"{scratch_failures:.1f}", "Sent": "100",
                                       "Time (ms)": f"{milliseconds['Search from scratch']:.3g}"}
        columns.append(pd.DataFrame(rows).T)
    return pd.concat(columns, axis=1, keys=[PROTOCOLS[name].title for name in NAMES])


def threshold_from_training_curves(name):
    table = regime_rows(read(name, "test_answers"), "valid")
    answers = Answers(table)
    caught = answers.no_key | Answers.spread(outside_training_box(name, "test", "valid"))
    farthest = answers.distance[answers.failed & ~caught].max()
    overestimate = (table["cutoff_hat"] - table.groupby("curve")["L_km"].transform("max")).max()
    return next(value for value in THRESHOLD_GRID if value >= max(farthest, overestimate) - 1e-12)


def text_numbers(name):
    out = {}
    table = read(name, "fresh_answers")
    answers = Answers(table)
    mean, low, high = statistics.bootstrap_mean(answers.ratio, answers.curve)
    networks = [100 * answers.ratio[answers.last & (answers.network == k)].mean() for k in range(5)]
    out["Mean ratio on fresh curves (%)"] = f"{100 * mean:.2f} [{100 * low:.2f}, {100 * high:.2f}]"
    out["Last points: share of all points (%)"] = f"{100 * answers.last.mean():.1f}"
    out["Last points: share of the loss (%)"] = f"{100 * answers.loss[answers.last].sum() / answers.loss.sum():.0f}"
    out["Last points: mean ratio (%)"] = f"{100 * answers.ratio[answers.last].mean():.1f}"
    out["Last points: worst and best network (%)"] = f"{min(networks):.0f}, {max(networks):.0f}"

    _, beyond, wrong, conditions, curves = shift_tables(name)
    steps = {key: value for key, value in beyond.items() if key[1] != "in range"}
    led = sum(best == "NN" for _, best in steps.values())
    out["Steps beyond the range where the network clearly leads"] = f"{led} of {len(steps)}"
    out["Network over 80% beyond the distance limit (%)"] = f"{100 * beyond['extrap_L', '>0.8'][0]['NN']:.1f}"
    trees = network = 0
    for condition, rows in conditions.items():
        if condition != "clean":
            tree = max(("HGB", "RF"), key=wrong[condition][0].get)
            difference = family_ratio(rows, tree) - family_ratio(rows, "NN")
            _, low, high = statistics.bootstrap_mean(difference, rows["curve"], all_curves=curves, resamples=4000)
            trees, network = trees + (low > 0), network + (high < 0)
    out["Wrong inputs: clear wins of the trees and of the network"] = f"{trees}, {network}"
    lost = max(1 - rows["search_found_key"].mean() for rows in conditions.values())
    out["Wrong inputs: search finds no key at up to (%)"] = f"{100 * lost:.0f}"

    last_distance = table.groupby("curve")["L_km"].transform("max")
    error = (table["cutoff_hat"] - last_distance)[~table["curve"].duplicated()]
    failures = table[[f"MLP_s{k}" for k in range(5)]].lt(FAILURE).any(axis=1)
    out["Cutoff polynomial: error on fresh curves (km)"] = f"{np.sqrt((error ** 2).mean()):.2f}"
    out["Largest overestimate of the cutoff (km)"] = f"{error.max():.2f}"
    out["Farthest failure from the cutoff, D (km)"] = f"{(last_distance - table['L_km'])[failures].max():.3f}"
    out["Threshold from the training curves, d0 (km)"] = f"{threshold_from_training_curves(name):g}"

    test = read(name, "test_answers")
    caught = []
    rows = regime_rows(test, "extrap_Y0")
    for low, high in ((0.5, 0.75), (0.75, 1.0), (1.0, 1.5)):
        far = Answers(rows[(rows["beyond"] > low) & (rows["beyond"] <= high)])
        caught.append(100 * (far.distance <= THRESHOLD_KM[name]["MLP"])[far.failed].mean())
    out["Distance rule from 0.5 decades of dark counts on: caught (%)"] = f"{min(caught):.0f} to {max(caught):.0f}"
    strategies = Strategies(name, "test", "extrap_Y0")
    farthest = (strategies.answers["beyond"] > 1.0).to_numpy()
    alone, gate = (100 * strategies.ratios()[label][0, farthest].mean() for label in ("Network alone", "Gate, converged search"))
    out["Farthest dark-count bin: network, gate (%)"] = f"{alone:.0f}, {gate:.0f}"
    caught = {}
    for condition, rows in read(name, "test_wrong_inputs").groupby("condition", sort=False):
        scored = Answers(rows)
        caught[condition] = 100 * (scored.distance <= THRESHOLD_KM[name]["MLP"])[scored.failed].mean()
    single = [value for condition, value in caught.items() if condition not in ("clean", "all_mix")]
    out["Distance rule with one wrong input: caught (%)"] = f"{min(single):.0f} to {max(single):.0f}"
    out["Distance rule with three wrong inputs: caught (%)"] = f"{caught['all_mix']:.0f}"

    strategies = Strategies(name, "fresh")
    sent = strategies.sent.T.ravel()
    ratios = {label: ratio.T.ravel() for label, ratio in strategies.ratios().items()}
    repaired, searched = ratios["Gate, converged search"], ratios["Always converged search"]
    left = repaired < FAILURE
    failed_curves = len(np.unique(answers.curve[answers.failed]))
    milliseconds, _, _ = timing(name)
    out["Failures of the five networks"] = f"{answers.failed.sum()}"
    out["Failures flagged by the gate"] = f"{(answers.failed & sent).sum()}"
    out["Failures left after the search"] = f"{left.sum()}"
    out["Left at the last point, left without a key"] = f"{(left & answers.last).sum()}, {(left & (repaired <= 0)).sum()}"
    out["Curves with a failure"] = f"{failed_curves}"
    out["Curves missed at most, 95% confidence (%)"] = f"{100 * (1 - 0.05 ** (1 / failed_curves)):.1f}"
    out["Searching all points adds at most (points)"] = f"{100 * (searched.mean() - repaired.mean()):.2f}"
    factor = milliseconds["Always converged search"] / milliseconds["Gate, converged search"]
    out["Time factor of searching all points"] = f"{factor:.0f}"
    aware = Answers(table, "CUT")
    out["Cutoff-aware network: ratio at the last point (%)"] = f"{100 * aware.ratio[aware.last].mean():.1f}"
    largest = max(strategies.converged.max(), strategies.short.max())
    out["Largest gain over the stored optimum (%)"] = f"{100 * (largest - 1):.1f}"
    return out


def main():
    folder = ROOT / "results" / "tables"
    folder.mkdir(exist_ok=True)
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 80)
    numbers = pd.DataFrame({PROTOCOLS[name].title: text_numbers(name) for name in NAMES})
    for label, table in (("table_1", table_1()), ("table_2", table_2()), ("table_3", table_3()), ("text_numbers", numbers)):
        print(f"\n{label}\n{table.to_string()}")
        if isinstance(table.columns, pd.MultiIndex):
            table.columns = [" ".join(column) for column in table.columns]
        table.to_csv(folder / f"{label}.csv", index_label="row")


if __name__ == "__main__":
    main()
