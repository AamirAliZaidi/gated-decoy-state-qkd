import argparse
from pathlib import Path

import numpy as np

from qkd import parallel
from qkd.data import write_table
from qkd.protocols import PROTOCOLS

LOG_Y0 = (-7.0, -5.0)
ED = (0.01, 0.03)
LOG_N = (11.0, 14.0)
SETS = {"train": (1000, 1), "test": (250, 2), "fresh": (250, 3)}


def channels(name, count, seed):
    rng = np.random.default_rng(seed)
    u = np.empty((count, 3))
    for j in range(3):
        u[:, j] = (rng.permutation(count) + rng.random(count)) / count
    Y0 = 10.0 ** (LOG_Y0[0] + u[:, 0] * (LOG_Y0[1] - LOG_Y0[0]))
    ed = ED[0] + u[:, 1] * (ED[1] - ED[0])
    N = 10.0 ** (LOG_N[0] + u[:, 2] * (LOG_N[1] - LOG_N[0]))
    if name == "mdi":
        Y0, ed, N = (np.array([float(f"{v:.10g}") for v in values]) for values in (Y0, ed, N))
    return Y0, ed, N


def curve_rows(task):
    name, curve, Y0, ed, N = task
    protocol = PROTOCOLS[name]
    options = dict(seed=curve) if name == "mdi" else {}
    points, cutoff = protocol.search.search_curve(Y0, ed, N, step=protocol.step_km, **options)
    rows = []
    for point in points:
        settings, rate = [float(v) for v in point["x"]], point["R"]
        if name == "mdi":
            rounded = [float(f"{v:.12g}") for v in settings]
            rounded_rate = protocol.rate(rounded, point["L"], Y0, ed, N)
            if rounded_rate > 0.0:
                settings, rate = rounded, rounded_rate
        rows.append([curve, Y0, ed, N, point["L"], rate, *settings, point["nfev"], point["t"], cutoff])
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=PROTOCOLS, required=True)
    parser.add_argument("--set", choices=SETS, required=True)
    parser.add_argument("--curves", type=int)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--workers", type=int, default=parallel.default_workers())
    args = parser.parse_args()

    protocol = PROTOCOLS[args.protocol]
    count, seed = SETS[args.set]
    count = args.curves or count
    tasks = [(protocol.name, i, float(Y0), float(ed), float(N))
             for i, (Y0, ed, N) in enumerate(zip(*channels(protocol.name, count, seed)))]
    rows = [row for block in parallel.run(curve_rows, tasks, args.workers, "curves", 25) for row in block]

    names = ["curve", "Y0", "ed", "N", "L_km", "R", *protocol.settings, "nfev", "t_s", "cutoff_km"]
    columns = {name: (values, "d" if name == "curve" else f".{protocol.digits}g") for name, values in zip(names, zip(*rows))}
    args.out.mkdir(parents=True, exist_ok=True)
    write_table(args.out / f"{protocol.name}_{args.set}.csv.gz", [columns])


if __name__ == "__main__":
    main()
