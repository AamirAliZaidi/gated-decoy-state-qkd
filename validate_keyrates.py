import numpy as np
import pandas as pd

from qkd import keyrate_mdi, search_bb84
from qkd.results import ROOT

BB84_CHANNEL = dict(Y0=1.2e-6, ed=0.024, N=2.8e12)


def bb84_against_published_curve():
    published = pd.read_csv(ROOT / "data" / "wang_lo_2019_fig4_bb84.csv")
    rows, start = [], None
    for L, log_rate in published.itertuples(index=False):
        distance = 5.0 * round(L / 5.0)
        settings, rate = search_bb84.global_search(distance, **BB84_CHANNEL, start=start)
        if rate > 0:
            start = settings
            rows.append(dict(L_km=distance, log10_rate=np.log10(rate), log10_published=log_rate))
    table = pd.DataFrame(rows)
    table["difference"] = table["log10_rate"] - table["log10_published"]
    return table


def mdi_against_published_rows():
    table = pd.read_csv(ROOT / "data" / "published_mdi_rows.csv")
    settings = table[keyrate_mdi.NAMES].to_numpy(float)
    for column, rule in (("ratio", "half_gain"), ("ratio_vacuum_error_bounded_alone", "independent")):
        rates = [keyrate_mdi.key_rate(x, row.L_km, row.Y0, row.ed, row.N, vacuum_error=rule)
                 for x, row in zip(settings, table.itertuples())]
        table[column] = np.array(rates) / table["R_published"]
    return table


def main():
    bb84 = bb84_against_published_curve()
    near = bb84[bb84["L_km"] <= 200]
    print(bb84.round(3).to_string(index=False))
    print(f"BB84: largest difference up to 200 km is {near['difference'].abs().max():.3f} decades")
    mdi = mdi_against_published_rows()
    columns = ["source", "L_km", "R_published", "ratio", "ratio_vacuum_error_bounded_alone"]
    print(mdi[columns].to_string(index=False, formatters={
        "R_published": "{:.4e}".format, "ratio": "{:.3f}".format, "ratio_vacuum_error_bounded_alone": "{:.3f}".format}))
    print(f"MDI-QKD: key rate is {mdi['ratio'].min():.3f} to {mdi['ratio'].max():.3f} times the published one")


if __name__ == "__main__":
    main()
