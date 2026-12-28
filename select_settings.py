import argparse

from qkd import data, predictors
from qkd.gate import SHORT_SEARCH, GatedSelector
from qkd.protocols import PROTOCOLS
from qkd.results import read_points


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=PROTOCOLS, required=True)
    parser.add_argument("--Y0", type=float, required=True)
    parser.add_argument("--ed", type=float, required=True)
    parser.add_argument("--N", type=float, required=True)
    parser.add_argument("--L", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--short", action="store_true")
    args = parser.parse_args()

    protocol = PROTOCOLS[args.protocol]
    train = read_points(protocol.name, "train")
    network = predictors.Predictor("MLP", args.seed, predictors.FULL, data.inputs_of(train),
                                   data.settings_of(protocol, train))
    select = GatedSelector(protocol, train, network)
    settings, rate, checks = select(args.Y0, args.ed, args.N, args.L, SHORT_SEARCH if args.short else None)

    fired = [name for name, value in checks.items() if value]
    print("checks that fired:", ", ".join(fired) if fired else "none, network answer accepted")
    if settings is None:
        print("no key found")
        return
    for name, value in zip(protocol.settings, settings):
        print(f"{name:4s} {value:.6f}")
    print(f"key rate {rate:.6g}")


if __name__ == "__main__":
    main()
