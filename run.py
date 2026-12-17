"""Predict soybean relative maturity group from a panel of SNPs."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent
BLUP = ["rrBLUP", "GBLUP"]
BAYES = ["BayesA", "BayesB", "BayesC", "BRR", "BL"]
TREES = ["RF", "GBDT", "LightGBM"]
NETWORKS = ["CNN", "Transformer"]
MODELS = BLUP + BAYES + TREES + NETWORKS


def read_data(folder):
    """Align both axes by ID before converting to arrays."""
    def table(name, key):
        df = pd.read_csv(folder / name, dtype={key: str})
        if df[key].isna().any():
            raise ValueError(f"Missing {key} in {name}")
        return df.set_index(key, verify_integrity=True)

    geno = table("genotypes.csv", "id")
    pheno = table("phenotypes.csv", "id")
    markers = table("markers.csv", "marker").sort_values(["chrom", "pos"])
    if set(geno.index) != set(pheno.index) or set(geno.columns) != set(markers.index):
        raise ValueError("Sample and marker IDs must match across files")
    X = geno.loc[pheno.index, markers.index].to_numpy(float)
    y = pheno["RMG"].to_numpy(float)
    if not np.isfinite(y).all() or not np.isin(X[~np.isnan(X)], [0, 1, 2]).all():
        raise ValueError("Use finite RMG values and 0/1/2 or blank marker calls")
    coords = markers[["chrom", "pos"]].to_numpy(float)
    if not (np.isfinite(coords) & (coords > 0) & (coords == np.floor(coords))).all():
        raise ValueError("Chromosomes and bp positions must be positive integers")
    return pheno.index, X, y, coords[:, 0].astype(int), coords[:, 1]


def preprocess(train, test):
    """Use only the training rows for imputation and standardization."""
    counts = np.maximum(np.isfinite(train).sum(axis=0), 1)
    mean = np.nansum(train, axis=0) / counts
    centered = np.where(np.isnan(train), mean, train) - mean
    scale = centered.std(axis=0)
    if not np.any(scale >= 1e-8):
        raise ValueError("No variable marker in the training split")
    scale[scale < 1e-8] = np.inf
    return centered / scale, (np.where(np.isnan(test), mean, test) - mean) / scale


def statistical(models, train, y, test, seed, iterations):
    """Run R in a fresh directory to isolate BGLR's posterior samples."""
    with TemporaryDirectory() as tmp:
        for name, values in [("train.csv", train), ("test.csv", test), ("target.txt", y)]:
            np.savetxt(Path(tmp) / name, values, delimiter=",")
        command = ["Rscript", "--vanilla", str(ROOT / "statistical.R"),
                   ",".join(models), str(seed), str(iterations)]
        env = os.environ.copy()
        # Windows R needs a native locale to resolve non-ASCII library paths.
        if os.name == "nt":
            for key in ("LC_ALL", "LANG", "LC_CTYPE"):
                if env.get(key) == "C.UTF-8":
                    del env[key]
        subprocess.run(command, cwd=tmp, env=env, check=True)
        return pd.read_csv(Path(tmp) / "predictions.csv").to_dict("series")


def choose(model, X, y, chrom, pos, args):
    """Select the lowest mean validation MSE. The outer test set is absent."""
    if model in TREES:
        import trees as module
    else:
        import neural as module
    configs = module.configs(model)
    if not args.tune:
        return configs[0], args.epochs

    folds = KFold(3, shuffle=True, random_state=20261122)
    scores, epochs = [], []
    for cfg in configs:
        errors, stops = [], []
        for j, (tr, val) in enumerate(folds.split(X)):
            train, valid = preprocess(X[tr], X[val])
            inputs = (model, cfg, train, y[tr], valid)
            if model in NETWORKS:
                pred, epoch = module.fit_predict(*inputs, chrom, pos, 20261121 + j,
                                                 args.epochs, validation=(valid, y[val]))
                stops.append(epoch)
            else:
                pred = module.fit_predict(*inputs, 20261121 + j)
            errors.append(np.mean((y[val] - pred) ** 2))
        scores.append(np.mean(errors))
        epochs.append(int(np.median(stops)) if stops else None)
    best = np.argmin(scores)
    return configs[best], epochs[best]


def evaluate(y, pred):
    if pred.shape != y.shape or not np.isfinite(pred).all():
        raise ValueError("Invalid predictions")
    sse = np.sum((y - pred) ** 2)
    sst = np.sum((y - y.mean()) ** 2)
    pcc = np.corrcoef(y, pred)[0, 1] if sst and np.ptp(pred) else np.nan
    return dict(PCC=pcc, RMSE=np.sqrt(sse / len(y)), R2=1 - sse / sst if sst else np.nan)


def run(args):
    ids, X, y, chrom, pos = read_data(args.data)
    r_models = [m for m in args.models if m in BLUP + BAYES]
    if r_models and not shutil.which("Rscript"):
        raise SystemExit("Add Rscript to PATH or select only Python models with --models.")
    if set(args.models) & set(NETWORKS):
        import torch
        import neural
        torch.set_num_threads(1)
    if set(args.models) & set(TREES):
        import trees

    scores, predictions, settings = [], [], []
    folds = KFold(args.folds or 5, shuffle=True, random_state=20261121)
    for fold, (tr, te) in enumerate(folds.split(X), 1):
        print(f"Fold {fold}: {len(tr)} training, {len(te)} held out", flush=True)
        train, test = preprocess(X[tr], X[te])
        if np.ptp(y[tr]) == 0:
            raise ValueError("Training RMG values must vary")
        selected = {}
        for model in args.models:
            if model not in r_models:
                cfg, epochs = choose(model, X[tr], y[tr], chrom, pos, args)
                selected[model] = cfg, epochs
                settings.append(dict(fold=fold, model=model, config=cfg,
                                     epochs=epochs if model in NETWORKS else None))
        for seed in args.seeds:
            use_r = [m for m in r_models if m in BAYES or seed == args.seeds[0]]
            results = statistical(use_r, train, y[tr], test, seed, args.iterations) if use_r else {}
            for model, (cfg, epochs) in selected.items():
                inputs = (model, cfg, train, y[tr], test)
                if model in TREES:
                    results[model] = trees.fit_predict(*inputs, seed)
                else:
                    results[model], _ = neural.fit_predict(*inputs, chrom, pos, seed, epochs)
            for model, values in results.items():
                pred = np.asarray(values, float)
                key = dict(fold=fold, model=model, seed=seed)
                scores.append(dict(**key, n=len(te), **evaluate(y[te], pred)))
                predictions.append(pd.DataFrame(dict(**key, id=ids[te], observed=y[te], predicted=pred)))
        if not args.folds:
            break

    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat(predictions).to_csv(args.out / "predictions.csv", index=False)
    metrics = pd.DataFrame(scores)
    metrics.to_csv(args.out / "metrics.csv", index=False)
    pd.DataFrame(settings).to_json(args.out / "settings.json", orient="records", indent=2)
    print(metrics.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--folds", type=int, help="Run all K folds instead of one 80/20 split")
    parser.add_argument("--seeds", nargs="+", type=int, default=[11])
    parser.add_argument("--tune", action="store_true", help="Use three inner folds for model selection")
    parser.add_argument("--epochs", type=int, help="Neural epochs (default 15, or 300 with --tune)")
    parser.add_argument("--iterations", type=int, default=1200, help="BGLR iterations per chain")
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 300 if args.tune else 15
    if not 1 <= args.epochs <= 300 or args.iterations < 20 or args.iterations % 10:
        parser.error("Use 1 to 300 epochs and at least 20 iterations in multiples of ten")
    if args.folds is not None and args.folds < 2:
        parser.error("Use at least two folds")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.models)) != len(args.models):
        parser.error("List each model and seed only once")
    run(args)
