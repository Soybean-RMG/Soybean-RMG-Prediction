# Soybean RMG prediction

Predict relative maturity group (RMG) as a continuous trait from soybean SNP dosages.
One command runs 12 models on the same training and held-out rows using a CPU.
The three CSV files are **software test cases only**. They contain no study
genotypes, accession identifiers, measured phenotypes or genomic coordinates.

## Quick start

From the repository root, use a Python 3.11 environment with R 4.5 and
`Rscript` on your PATH. Install the dependencies once.

```sh
python -m pip install -r requirements.txt
Rscript -e "install.packages(c('rrBLUP','BGLR'), repos='https://cloud.r-project.org')"
python run.py
```

The default run fits each model on 64 rows and predicts the target for the
same 16 held-out rows. Check `results/metrics.csv` for 12 rows and
`results/predictions.csv` for 192 rows. The R packages tested were rrBLUP
4.6.3 and BGLR 1.1.4. Python package versions are in [requirements.txt](requirements.txt).

To run just the two neural networks, install the Python dependencies and use

```sh
python run.py --models CNN Transformer --out results/networks
```

## Models

| Models | Implementation | How the models use markers |
| --- | --- | --- |
| rrBLUP, GBLUP | [statistical.R](statistical.R) | REML with marker effects or a linear genomic relationship matrix |
| BayesA, BayesB, BayesC, BRR, BL | [statistical.R](statistical.R) | Bayesian regression with five choices of prior in BGLR |
| RF, GBDT, LightGBM | [trees.py](trees.py) | Random forests, gradient boosting and leaf-wise gradient boosting |
| CNN | [neural.py](neural.py) | Shared 1D convolutions within each chromosome, followed by mean and max pooling |
| Transformer | [neural.py](neural.py) | Blocks of 32 consecutive SNPs within chromosomes, chromosome embeddings, sinusoidal position encoding and global attention |

The BLUP models use the same standardized marker matrix. With the linear
kernel `G = X Xᵀ / p` for `p` markers, their predictions can agree to numerical
precision. For BayesB and BayesC, prediction uses posterior effects with the
inclusion indicators applied. Both networks train from scratch. The Transformer
uses a mask for the last block on each chromosome and encodes the mean physical
position of each block in megabases.

## Input files

Pass `--data my_folder` to use another panel. Provide these three CSV files.
The [runner](run.py) matches samples and markers by unique IDs. It sorts
markers by chromosome and physical position before fitting any model.

| File | Layout |
| --- | --- |
| [genotypes.csv](data/genotypes.csv) | One row per accession. The first column is `id`. The remaining column names are marker IDs. Values are ALT allele counts (0, 1 or 2). Leave missing calls blank. |
| [phenotypes.csv](data/phenotypes.csv) | One row per accession with `id` and a numeric `RMG` value. The row order determines the seeded split. |
| [markers.csv](data/markers.csv) | One row per SNP with `marker`, integer `chrom` and `pos` in base pairs. Use a consistent allele orientation throughout. |

### How the example works

[example.py](example.py) creates 80 test rows and 72 marker columns from a
fixed seed. Two groups of 36 columns exercise chromosome boundaries and
partial Transformer blocks. The positions are evenly spaced test indices.
The `RMG` column is a numeric test target calculated from four input columns
and a seeded noise term. Run `python example.py new_inputs` to regenerate the
files in a new folder. No study files are read.

This repository illustrates model fitting and evaluation on a supplied panel.
The study populations, upstream LD and GWAS marker selection, independent
test panels and original analysis outputs are outside this example.
The example metrics check software behavior only and have no biological interpretation.

## Evaluation

The quick run uses the first split of a shuffled five-fold partition
(seed 20261121), the first configuration for each tree or neural model,
15 neural epochs, and 1,200 BGLR iterations. The default model seed is 11.
BGLR discards the first half of each chain and retains every fifth draw.
The short chains check the workflow. Assess convergence separately for research use.

For each split, the training rows determine mean imputation and standardization.
Markers with no training variation are set to zero in both partitions.
The networks also standardize the training response and return predictions
on the original RMG scale.

Run all folds or enable model selection with the following options.

```sh
python run.py --folds 5 --models rrBLUP GBLUP RF --out results/cv
python run.py --models CNN Transformer --tune --seeds 11 29 47 71 101 --out results/tuned
```

- `--folds K` evaluates all K folds. Every accession is held out once per model and seed.
- `--tune` compares eight configurations per tree or neural model in three inner folds (seed 20261122). The lowest mean validation MSE wins. Ties favor the first configuration.
- Neural tuning uses AdamW, mini-batches of 32, a gradient norm limit of 1 and up to 300 epochs. Early stopping monitors standardized validation MSE with patience 30 and a minimum improvement of 0.00001. Final fits use the median best epoch over the inner folds. Held-out samples never guide early stopping.
- `--epochs` sets the fixed training length or the tuning limit. `--iterations` sets the BGLR chain length in multiples of ten. Multiple seeds produce separate fits for stochastic models. The two BLUP models run once per fold.
- Use `--out` to keep runs separate. A new run writes the same three filenames in its output folder.

## Results

| File | Contents |
| --- | --- |
| `metrics.csv` | Fold, model, seed, sample count, PCC, RMSE and R² |
| `predictions.csv` | Fold, model, seed, accession ID, observed RMG and predicted RMG |
| `settings.json` | Tree and neural configurations used for each fold, including neural refit epochs |

PCC is Pearson's correlation. RMSE is the square root of the mean squared
prediction error. R² is `1 − Σ(y − ŷ)² / Σ(y − mean(y))²` on the held-out
samples and can be negative. Undefined correlations and R² values are blank.
Metrics are computed for each fit before any averaging across seeds.
