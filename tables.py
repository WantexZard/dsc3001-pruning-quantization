"""Print Tables 2 and 3 from a verified run. Uses only the standard library."""
import argparse
import csv
from pathlib import Path


def show(path):
    with (path / "spearman.csv").open(newline="") as f:
        stats = {(int(r["bit"]), r["statistic"]): r for r in csv.DictReader(f)}
    with (path / "quality.csv").open(newline="") as f:
        targets = {int(r["bit"]): r for r in csv.DictReader(f) if r["variable"] == "q"}

    def correlation(bit, pair):
        return f"{float(stats[bit, pair]['value']):.3f}"

    print("Table 2\t3b deletion\t3b rounding\t4b deletion\t4b rounding")
    for score in ("S", "U", "V", "P", "Q"):
        print(score, *(correlation(b, f"{score}:{d}") for b in (3, 4)
                       for d in ("DP", "DQ")), sep="\t")
    print("\nTable 3\t3 bits\t4 bits")
    for pair in ("U:V", "P:Q", "DP:DQ"):
        print(pair, *(correlation(b, pair) for b in (3, 4)), sep="\t")
    print("Rounded to zero", *(f"{r['exact_zero']}/{r['n']}" for r in
                               (targets[3], targets[4])), sep="\t")
    pair = "DP:DQ_nonzero_target"
    print(pair, *(f"{correlation(b, pair)} (n={stats[b, pair]['n']})"
                  for b in (3, 4)), sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path(__file__).with_name("results"))
    show(parser.parse_args().path)
