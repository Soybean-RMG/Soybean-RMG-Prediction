"""Chromosome-aware CNN and Transformer regressors for soybean RMG."""

from copy import deepcopy
from math import log

import numpy as np
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel


def configs(model: str) -> list[dict]:
    """Eight prespecified candidates per network, in tie-breaking order."""
    if model == "CNN":
        keys = ("channels", "kernel_size", "dropout", "lr", "weight_decay")
        rows = [
            ([16],     3, .10, 1e-3, 1e-4),
            ([16],     5, .30, 3e-4, 1e-3),
            ([16, 32], 3, .10, 1e-3, 1e-4),
            ([16, 32], 5, .30, 3e-4, 1e-3),
            ([32],     3, .20, 3e-4, 1e-4),
            ([32],     5, .10, 1e-3, 1e-3),
            ([32, 32], 3, .30, 3e-4, 1e-3),
            ([32, 32], 5, .10, 1e-3, 1e-4),
        ]
    elif model == "Transformer":
        keys = ("d_model", "n_heads", "n_layers", "dropout", "lr", "weight_decay")
        rows = [
            (32, 2, 1, .10, 1e-3, 1e-4),
            (32, 2, 2, .30, 3e-4, 1e-3),
            (32, 4, 1, .20, 3e-4, 1e-4),
            (32, 4, 2, .10, 1e-3, 1e-3),
            (64, 2, 1, .10, 3e-4, 1e-4),
            (64, 2, 2, .30, 3e-4, 1e-3),
            (64, 4, 1, .20, 1e-3, 1e-3),
            (64, 4, 2, .10, 3e-4, 1e-4),
        ]
    else:
        raise ValueError("Expected CNN or Transformer")
    return [dict(zip(keys, row)) for row in rows]


def _padded_indices(groups, width):
    """Return marker indices and a valid-position mask for unequal lengths."""
    indices = torch.zeros(len(groups), width, dtype=torch.long)
    valid = torch.zeros_like(indices, dtype=torch.bool)
    for i, group in enumerate(groups):
        indices[i, :len(group)] = torch.as_tensor(group, dtype=torch.long)
        valid[i, :len(group)] = True
    return indices, valid


class CNN(nn.Module):
    """Use the same convolutional filters on each chromosome separately."""

    def __init__(self, groups, cfg):
        super().__init__()
        indices, valid = _padded_indices(groups, max(map(len, groups)))
        self.register_buffer("indices", indices)
        self.register_buffer("valid", valid)
        channels = [1, *cfg["channels"]]
        k = cfg["kernel_size"]
        self.convs = nn.ModuleList(nn.Conv1d(a, b, k, padding=k // 2)
                                   for a, b in zip(channels, channels[1:]))
        self.dropout = nn.Dropout(cfg["dropout"])
        self.head = nn.Sequential(nn.Linear(2 * len(groups) * channels[-1], 64),
                                  nn.ReLU(), nn.Dropout(cfg["dropout"]), nn.Linear(64, 1))

    def forward(self, x):
        batch = len(x)
        mask = self.valid.expand(batch, -1, -1).flatten(0, 1).unsqueeze(1)
        z = x[:, self.indices].flatten(0, 1).unsqueeze(1) * mask
        for conv in self.convs:
            z = self.dropout(torch.relu(conv(z))) * mask
        mean = z.sum(-1) / mask.sum(-1)
        maximum = z.masked_fill(~mask, -torch.inf).amax(-1)
        return self.head(torch.cat([mean, maximum], dim=1).reshape(batch, -1)).squeeze(-1)


class Transformer(nn.Module):
    """Build 32-marker blocks within chromosomes and attend across all blocks."""

    def __init__(self, groups, pos, cfg):
        super().__init__()
        d, drop = cfg["d_model"], cfg["dropout"]
        blocks, chrom_ids = [], []
        for chromosome, group in enumerate(groups):
            for start in range(0, len(group), 32):
                blocks.append(group[start:start + 32])
                chrom_ids.append(chromosome)
        indices, valid = _padded_indices(blocks, 32)
        self.register_buffer("indices", indices)
        self.register_buffer("valid", valid.float())
        self.register_buffer("chrom_ids", torch.tensor(chrom_ids))

        # Fixed sine/cosine encoding of each block's mean physical position in Mb.
        centers = np.array([pos[b].mean() for b in blocks]) / 1e6
        frequencies = torch.exp(torch.arange(0, d, 2) * (-log(10000.) / d))
        angles = torch.tensor(centers, dtype=torch.float32)[:, None] * frequencies
        self.register_buffer("position", torch.stack([angles.sin(), angles.cos()], -1).flatten(1))
        self.project = nn.Linear(2 * 32, d)
        self.chromosome = nn.Embedding(len(groups), d)
        layer = nn.TransformerEncoderLayer(d, cfg["n_heads"], dim_feedforward=2 * d,
                                           dropout=drop, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg["n_layers"], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(),
                                  nn.Dropout(drop), nn.Linear(d // 2, 1))

    def forward(self, x):
        valid = self.valid.expand(len(x), -1, -1)
        tokens = self.project(torch.cat([x[:, self.indices] * valid, valid], dim=-1))
        tokens = tokens + self.position + self.chromosome(self.chrom_ids)
        with sdpa_kernel(SDPBackend.MATH):
            tokens = self.encoder(tokens)
        return self.head(self.norm(tokens).mean(1)).squeeze(-1)


@torch.inference_mode()
def _predict(net, x):
    net.eval()
    return torch.cat([net(batch) for batch in x.split(128)]).double().numpy()


def fit_predict(model, config, X_train, y_train, X_test, chrom, pos, seed, epochs,
                validation=None):
    """Fit on CPU and return predictions on the RMG scale and the best epoch.

    Supply training-standardized dosages, chromosome numbers and positions in bp.
    Pass an inner (X_val, y_val) pair for early stopping. Without validation,
    training runs for exactly the requested number of epochs.
    """
    if model not in ("CNN", "Transformer") or not 1 <= epochs <= 300:
        raise ValueError("Use CNN or Transformer with 1 to 300 epochs")
    X_train, y_train = np.asarray(X_train, float), np.asarray(y_train, float)
    chrom, pos = np.asarray(chrom), np.asarray(pos, float)
    if chrom.shape != pos.shape or chrom.shape != (X_train.shape[1],):
        raise ValueError("Each marker needs a chromosome and a physical position")
    if y_train.shape != (len(X_train),) or not np.isfinite(y_train).all():
        raise ValueError("Expected one finite RMG value per training sample")
    order = np.lexsort((pos, chrom))
    groups = np.split(order, np.flatnonzero(np.diff(chrom[order])) + 1)
    y_mean, y_sd = y_train.mean(), y_train.std()
    if y_sd < 1e-12:
        y_sd = 1.

    def tensor(x):
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] != len(chrom) or not np.isfinite(x).all():
            raise ValueError("Expected an imputed matrix with matching marker columns")
        return torch.tensor(x, dtype=torch.float32)

    train_x = tensor(X_train)
    train_y = torch.tensor((y_train - y_mean) / y_sd, dtype=torch.float32)
    if validation is not None:
        val_x = tensor(validation[0])
        val_y = (np.asarray(validation[1], float) - y_mean) / y_sd
        if val_y.shape != (len(val_x),) or not len(val_y):
            raise ValueError("Expected one RMG value per validation sample")

    torch.manual_seed(int(seed))
    rng = np.random.default_rng(seed)
    net = CNN(groups, config) if model == "CNN" else Transformer(groups, pos, config)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config["lr"],
                                  weight_decay=config["weight_decay"])
    best_loss = reference = float("inf")
    best_epoch, stale, best_weights = epochs, 0, None
    for epoch in range(1, epochs + 1):
        net.train()
        order = rng.permutation(len(train_x))
        for start in range(0, len(order), 32):
            ids = order[start:start + 32]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(net(train_x[ids]), train_y[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()

        if validation is None:
            continue
        mse = np.mean((_predict(net, val_x) - val_y) ** 2)
        if not np.isfinite(mse):
            raise FloatingPointError("Nonfinite validation error")
        # Restore the absolute minimum. The tolerance controls patience only.
        if mse < best_loss:
            best_loss, best_epoch = mse, epoch
            best_weights = deepcopy(net.state_dict())
        if mse < reference - 1e-5:
            reference, stale = mse, 0
        else:
            stale += 1
            if stale >= 30:
                break

    if best_weights is not None:
        net.load_state_dict(best_weights)
    predictions = _predict(net, tensor(X_test)) * y_sd + y_mean
    if not np.isfinite(predictions).all():
        raise FloatingPointError("Nonfinite RMG predictions")
    return predictions, int(best_epoch)
