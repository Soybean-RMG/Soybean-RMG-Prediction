"""Write three small CSV files for checking the prediction workflow."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def write_example(folder):
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError("Choose an empty output directory.")

    rng = np.random.default_rng(42)
    ids = [f"case{i:02d}" for i in range(1, 81)]
    markers = [f"M{i:03d}" for i in range(1, 73)]
    x = rng.integers(0, 3, size=(len(ids), len(markers)))
    # An arithmetic test target lets readers check the entire input/output path.
    y = 3 + 0.6 * (x[:, 0] - x[:, 36]) + 0.4 * (x[:, 8] - x[:, 52])
    y += rng.normal(0, 0.2, len(ids))
    geno = pd.DataFrame(x, columns=markers)
    geno.insert(0, "id", ids)
    pheno = pd.DataFrame({"id": ids, "RMG": y.round(3)})
    # Two groups of 36 exercise chromosome boundaries and partial 32-marker blocks.
    positions = pd.DataFrame({"marker": markers, "chrom": np.repeat([1, 2], 36),
                              "pos": np.tile(np.arange(1, 37) * 100000, 2)})
    geno.to_csv(folder / "genotypes.csv", index=False, lineterminator="\n")
    pheno.to_csv(folder / "phenotypes.csv", index=False, lineterminator="\n")
    positions.to_csv(folder / "markers.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="New or empty output directory")
    write_example(parser.parse_args().folder)
