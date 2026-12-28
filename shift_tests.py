import argparse
from pathlib import Path

import numpy as np

from qkd import data, parallel, predictors
from qkd.protocols import PROTOCOLS

ROOT = Path(__file__).resolve().parent
REGIMES = ["base", "random", "extrap_L", "extrap_Y0", "extrap_N"]


def search_with_wrong_inputs(protocol, optimum, true_point, wrong_point):
    settings, rate, _ = protocol.search.local_search(optimum, *wrong_point)
    if rate > 0.0:
        return settings
    (L, Y0, ed, N), (wrong_L, wrong_Y0, wrong_ed, _) = true_point, wrong_point
    steps = int(min(60, max(3, np.ceil(abs(wrong_L - L) / 0.5))))
    settings = np.asarray(optimum, float)
    for t in np.linspace(0.0, 1.0, steps + 1)[1:]:
        point = (L + t * (wrong_L - L), 10.0 ** (np.log10(Y0) + t * (np.log10(wrong_Y0) - np.log10(Y0))),
                 ed + t * (wrong_ed - ed), N)
        settings, rate, _ = protocol.search.local_search(settings, *point)
        if rate <= 0.0:
            return None
    return settings


def search_block(task):
    name, rows = task
    protocol = PROTOCOLS[name]
    results = []
    for optimum, true_point, wrong_point, best in rows:
        settings = search_with_wrong_inputs(protocol, optimum, true_point, wrong_point)
        results.append((0.0, 0) if settings is None else (protocol.rate(settings, *true_point) / best, 1))
    return results


def search_all(protocol, points, conditions, workers):
    optima = data.settings_of(protocol, points)
    tasks = []
    for Y0, ed, L in conditions.values():
        rows = [(optima[j], tuple(float(points[k][j]) for k in ("L_km", "Y0", "ed", "N")),
                 (float(L[j]), float(Y0[j]), float(ed[j]), float(points["N"][j])), float(points["R"][j]))
                for j in range(len(optima))]
        tasks += [(protocol.name, rows[i:i + 60]) for i in range(0, len(rows), 60)]
    found = [pair for block in parallel.run(search_block, tasks, workers, "search blocks", 50) for pair in block]
    found = np.array(found).reshape(len(conditions), len(optima), 2)
    return {condition: (found[i, :, 0], found[i, :, 1].astype(int)) for i, condition in enumerate(conditions)}


def family_columns(ratios, config):
    columns = {}
    for family in predictors.FAMILIES:
        for seed in predictors.seeds_of(family, config):
            name = family if family in predictors.SINGLE_RUN else f"{family}_s{seed}"
            columns[name] = (ratios[family, seed], ".5f")
    return columns


def disagreement_columns(settings, scale, config):
    networks = [settings["MLP", seed] for seed in predictors.seeds_of("MLP", config)]
    families = [np.mean([settings[family, seed] for seed in predictors.seeds_of(family, config)], axis=0)
                for family in predictors.FAMILIES]
    return {"dis_mlp": (data.disagreement(networks, scale), ".4f"),
            "dis_families": (data.disagreement(families, scale), ".4f")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=PROTOCOLS, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=parallel.default_workers())
    args = parser.parse_args()

    protocol = PROTOCOLS[args.protocol]
    config = predictors.QUICK if args.quick else predictors.FULL
    out = args.out or ROOT / ("quick" if args.quick else "results")
    out.mkdir(parents=True, exist_ok=True)
    train = data.load(ROOT / "data" / f"{protocol.name}_train.csv.gz")
    test = data.load(ROOT / "data" / f"{protocol.name}_test.csv.gz")
    if args.quick:
        train, test = data.first_curves(train, 150), data.first_curves(test, 40)

    rows = data.sample_by_band(test, config["wrong_input_points"])
    sample = data.subset(test, rows)
    conditions = {name: data.wrong_inputs(sample, kind, level, 1000 + i)
                  for i, (name, kind, level) in enumerate(data.wrong_input_conditions(protocol))}

    regimes = data.regimes(protocol, train, test)
    point_blocks, clean, wrong = [], {}, {name: {} for name in conditions}
    for regime in REGIMES:
        points, target = data.subset(train, regimes[regime]["train"]), regimes[regime]["test"]
        X, Y = data.inputs_of(points), data.settings_of(protocol, points)
        settings, ratios = {}, {}
        for family in predictors.FAMILIES:
            for seed in predictors.seeds_of(family, config):
                predictor = predictors.Predictor(family, seed, config, X, Y)
                settings[family, seed] = predictor(data.inputs_of(target))
                ratios[family, seed] = data.ratio(protocol, settings[family, seed], target)
                print(f"{protocol.title} {regime} {family} {seed}: {ratios[family, seed].mean():.4f}", flush=True)
                if regime == "base":
                    clean[family, seed] = settings[family, seed][rows]
                    for name, (Y0, ed, L) in conditions.items():
                        wrong[name][family, seed] = predictor(data.inputs(Y0, ed, sample["N"], L))
        if regime == "base":
            base_scale = Y.std(0)
        point_blocks.append({
            "regime": ([regime] * len(target["R"]), "s"),
            "curve": (target["curve"].astype(int), "d"),
            "L_km": (target["L_km"], ".4f"),
            "share_of_cutoff": (data.position(target), ".4f"),
            "beyond": (regimes[regime]["beyond"], ".4f"),
            **family_columns(ratios, config),
            **disagreement_columns(settings, Y.std(0), config)})
    data.write_table(out / f"{protocol.name}_shift_points.csv.gz", point_blocks)

    searches = search_all(protocol, sample, conditions, args.workers)
    searches = {"clean": (np.ones(len(rows)), np.ones(len(rows), int)), **searches}
    conditions = {"clean": (sample["Y0"], sample["ed"], sample["L_km"]), **conditions}
    wrong["clean"] = clean
    blocks = []
    for name, (Y0, ed, L) in conditions.items():
        ratios = {key: data.ratio(protocol, settings, sample) for key, settings in wrong[name].items()}
        blocks.append({
            "condition": ([name] * len(rows), "s"),
            "curve": (sample["curve"].astype(int), "d"),
            "L_km": (sample["L_km"], ".4f"),
            "share_of_cutoff": (data.position(sample), ".4f"),
            "Y0_used": (Y0, ".6g"),
            "ed_used": (ed, ".5f"),
            "L_used": (L, ".4f"),
            "search_ratio": (searches[name][0], ".5f"),
            "search_found_key": (searches[name][1], "d"),
            **family_columns(ratios, config),
            **disagreement_columns(wrong[name], base_scale, config)})
    data.write_table(out / f"{protocol.name}_shift_wrong_inputs.csv.gz", blocks)


if __name__ == "__main__":
    main()
