# ===============================================================================================================
# SOURCE: implemented from the paper, not from the authors' released code
#   Miao, X., Wu, Y., Wang, J., Gao, Y., Mao, X., & Yin, J. (2021). Generative Semi-supervised Learning for
#   Multivariate Time Series Imputation. Proceedings of the AAAI Conference on Artificial Intelligence, 35(10),
#   8983-8991. https://ojs.aaai.org/index.php/AAAI/article/view/17086
#
# This module connects ImputeGAP's 2D matrix (rows = timestamps, columns = series, NaN = missing) to the model core
# in model.py: matrix -> samples -> training on the training samples -> final pass on all samples -> matrix.
# Everything stays in memory (no files). Samples are overlapping sliding windows by default, as for BRITS in
# ImputeGAP (sliding_windows=1), or non-overlapping samples (sliding_windows=0, the paper's samples and 80/20 split).
# ===============================================================================================================
import numpy as np
import torch
from torch.utils.data import DataLoader

import imputegap.tools.utils as utils_imp
from imputegap.wrapper.AlgoPython.SSGAN import model as core

SAMPLE_AXES = ("window", "column")
PAPER_BETA = 5.0


# ---------------------------------------------------------------- matrix <-> samples
def check_sliding_windows(n_rows, seq_len, sliding_windows):
    """Sliding windows must cover every row: at least seq_len rows, a stride of at most seq_len (a larger stride skips
    the rows between two windows), and (n_rows - seq_len) divisible by the stride."""
    if int(sliding_windows) != sliding_windows or sliding_windows < 0:
        raise ValueError(f"sliding_windows must be an integer >= 0, got {sliding_windows!r}")
    if sliding_windows == 0:
        return
    if n_rows < seq_len:
        raise ValueError(f"sliding windows need at least seq_len={seq_len} rows, the matrix has {n_rows}; "
                         f"use a smaller seq_len or sliding_windows=0")
    if sliding_windows > seq_len:
        raise ValueError(f"sliding_windows={sliding_windows} is larger than seq_len={seq_len}: the rows between two "
                         f"windows would be in no window; use a stride of at most seq_len (e.g. 1)")
    if (n_rows - seq_len) % sliding_windows:
        raise ValueError(f"with sliding_windows={sliding_windows} and seq_len={seq_len} the last "
                         f"{(n_rows - seq_len) % sliding_windows} of {n_rows} rows are in no window; use a stride that "
                         f"divides n_rows - seq_len = {n_rows - seq_len} (e.g. 1)")


def to_samples(matrix, seq_len=24, sample_axis="window", sliding_windows=0):
    """Cut the matrix into samples of shape (n_samples, steps, features); NaN = missing.

    "window": windows of seq_len rows, the columns are the features.
              sliding_windows=0: non-overlapping windows; a last window shorter than seq_len is padded with NaN
              (missing), from_samples drops the padding again.
              sliding_windows=s >= 1: overlapping windows starting every s rows (ImputeGAP's window_truncation, as
              for BRITS); from_samples averages the overlapping values (reconstruction_window_based).
    "column": one sample per column (steps = rows, 1 feature), e.g. ImputeGAP's classification datasets;
              sliding_windows does not apply.
    """
    x = np.array(matrix, dtype=float)
    if sample_axis == "window":
        if sliding_windows:
            check_sliding_windows(x.shape[0], seq_len, sliding_windows)
            return np.asarray(utils_imp.window_truncation(x, seq_len=seq_len, stride=int(sliding_windows),
                                                          info="ssgan", verbose=False), dtype=float)
        return np.array(utils_imp.dataset_add_dimensionality(x, seq_length=seq_len, reshapable=True, adding_nans=True,
                                                             three_dim=True, verbose=False))
    if sample_axis == "column":
        return x.T[:, :, None].copy()
    raise ValueError(f"sample_axis must be one of {SAMPLE_AXES}, got {sample_axis!r}")


def from_samples(samples, shape, sample_axis="window", sliding_windows=0):
    """Inverse of to_samples: back to a matrix of the given (rows, columns) shape. With sliding windows every value
    is the mean over the windows that contain it."""
    if sample_axis == "window":
        if sliding_windows:
            rec = utils_imp.reconstruction_window_based(torch.as_tensor(np.asarray(samples, dtype=np.float32)),
                                                        nbr_timestamps=shape[0], sliding_windows=int(sliding_windows),
                                                        verbose=False)
            return rec.numpy().astype(float)
        return np.array(utils_imp.dataset_reverse_dimensionality(np.asarray(samples), expected_n=shape[0], verbose=False))
    if sample_axis == "column":
        return np.asarray(samples)[:, :, 0].T.copy()
    raise ValueError(f"sample_axis must be one of {SAMPLE_AXES}, got {sample_axis!r}")


# ---------------------------------------------------------------- BRITS-style batches
def compute_deltas(masks):
    """Time gaps per sample (BRITS definition, as in the paper's data preparation): 1 at the first step, then
    1 + previous gap where the value is missing. masks: (n_samples, steps, features)."""
    masks = np.asarray(masks, dtype=float)
    d = np.ones_like(masks)
    for t in range(1, masks.shape[1]):
        d[:, t] = 1 + (1 - masks[:, t]) * d[:, t - 1]
    return d


def make_batch(values, masks, labels=None, idx=None, device=None):
    """The batch dict the model core expects (same layout as the paper-following reference's collate).

    values: samples, NaN or anything where masks == 0 (set to 0); masks: 1 = observed.
    labels: encoded labels (encode_labels), -1 = unlabelled; None = no labels.
    """
    masks = np.asarray(masks, dtype=float)
    vals = np.where(masks > 0, np.nan_to_num(np.asarray(values, dtype=float), nan=0.0), 0.0)

    def tensor(a):
        return torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)

    def side(v, m):
        return {"values": tensor(v), "masks": tensor(m), "deltas": tensor(compute_deltas(m))}

    n = len(masks)
    if labels is None:
        lab, labeled = np.zeros(n, dtype=int), np.zeros(n)
    else:
        codes = np.asarray(labels, dtype=int)
        lab, labeled = np.where(codes < 0, 0, codes), (codes >= 0).astype(float)
    return {"forward": side(vals, masks), "backward": side(vals[:, ::-1], masks[:, ::-1]),
            "labels": torch.tensor(lab, dtype=torch.long, device=device), "labeled": tensor(labeled),
            "idx": torch.as_tensor(np.arange(n) if idx is None else idx, dtype=torch.long)}


def slice_batch(batch, ids):
    """Rows `ids` of a batch dict; 'idx' becomes ids (the samples' rows in the epoch's K)."""
    dev = batch["labels"].device
    rows = ids.to(dev)
    return {"forward": {k: v[rows] for k, v in batch["forward"].items()},
            "backward": {k: v[rows] for k, v in batch["backward"].items()},
            "labels": batch["labels"][rows], "labeled": batch["labeled"][rows], "idx": ids}


# ---------------------------------------------------------------- split and masks
def split_samples(n, tr_ratio, seed, test_samples=None):
    """Split the n samples into training and held-out samples (sorted indices).

    Default: a seeded random split, round(tr_ratio * n) samples for training, the rest held out (the paper's protocol
    for PhysioNet and Activity: random 80/20).
    test_samples: a fixed split instead, given as the indices of the held-out samples (0 .. n-1, in the order of
    to_samples). Use it when the evaluation protocol prescribes which samples are held out, which a random split
    cannot reproduce: e.g. the paper's KDD protocol (Miao et al., AAAI 2021) holds out the months 3, 6, 9 and 12, or
    a comparison must use exactly the split of an earlier run. tr_ratio is then ignored. Raises ValueError for
    duplicates, indices outside 0 .. n-1, or a split that leaves no training sample.
    """
    if test_samples is not None:
        test = np.unique(np.asarray(test_samples, dtype=int))
        if len(test) != len(np.asarray(test_samples).ravel()):
            raise ValueError("test_samples contains duplicates")
        if len(test) and (test[0] < 0 or test[-1] >= n):
            raise ValueError(f"test_samples must be sample indices in [0, {n}), got {test[0]}..{test[-1]}")
        train = np.setdiff1d(np.arange(n), test)
        if len(train) < 1:
            raise ValueError("test_samples leaves no training sample")
        return train, test
    if not 0 < tr_ratio <= 1:
        raise ValueError(f"tr_ratio must be in (0, 1], got {tr_ratio}")
    n_train = int(round(tr_ratio * n))
    if n_train < 1:
        raise ValueError(f"tr_ratio={tr_ratio} leaves no training sample out of {n}")
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[:n_train]), np.sort(perm[n_train:])


def validation_mask(masks, held_out, val_ratio, seed):
    """V: round(val_ratio * observed) observed entries of the held-out samples, hidden only to log a validation
    RMSE. Its own random stream, drawn once."""
    masks = np.asarray(masks)
    v = np.zeros(masks.shape, dtype=bool)
    held = np.asarray(held_out, dtype=int)
    if val_ratio <= 0 or len(held) == 0:
        return v
    candidates = np.zeros(masks.shape, dtype=bool)
    candidates[held] = masks[held] > 0
    flat = np.flatnonzero(candidates)
    k = int(round(val_ratio * len(flat)))
    chosen = np.random.default_rng([seed, 1]).choice(flat, size=k, replace=False)
    v.flat[chosen] = True
    return v


# ---------------------------------------------------------------- parameter rules
def resolve_tr_ratio(tr_ratio=None, params=None, task="default"):
    """Order: explicit argument -> params["tr_ratio"] -> 1.0 if task == "classification" (the data brings its own
    test set) -> 0.8 (the paper's 80/20 split)."""
    if tr_ratio is not None:
        return float(tr_ratio)
    if params and params.get("tr_ratio") is not None:
        return float(params["tr_ratio"])
    if task == "classification":
        return 1.0
    return 0.8


def resolve_beta(beta, labels):
    """"auto": the paper's 5 with labels, 0 (no classifier) without. Explicit values are kept; beta > 0 needs labels."""
    if isinstance(beta, str):
        if beta != "auto":
            raise ValueError(f"beta must be a number or 'auto', got {beta!r}")
        return PAPER_BETA if labels is not None else 0.0
    beta = float(beta)
    if beta < 0:
        raise ValueError(f"beta must be >= 0, got {beta}")
    if beta > 0 and labels is None:
        raise ValueError("beta > 0 switches the classifier on, which needs labels (params['labels']).")
    return beta


def _is_unlabelled(v):
    return str(v).strip() in ("-1", "-1.0")


def encode_labels(labels, n_samples):
    """Labels -> (codes 0..n_classes-1, -1 = unlabelled; n_classes).

    -1 (int, float or the string '-1') marks an unlabelled sample (as in scikit-learn's semi-supervised learners).
    Datasets whose real classes include -1 (e.g. ECG200, Wafer, FordA) must be relabelled first:
        y = np.where(y == '-1', '0', y)
    A single class is allowed when no sample is unlabelled (the paper's KDD data: all samples have the same label);
    a single class next to -1 samples raises an error, since it usually means a forgotten relabelling.
    """
    y = np.asarray(labels)
    if y.ndim != 1 or len(y) != n_samples:
        raise ValueError(f"labels: expected one label per sample ({n_samples} samples), got shape {y.shape}.")
    unl = np.array([_is_unlabelled(v) for v in y], dtype=bool)
    classes, inverse = np.unique(y[~unl], return_inverse=True)
    if unl.any():
        print(f"(SSGAN) {int(unl.sum())} of {n_samples} samples are unlabelled (label -1).")
        if len(classes) < 2:
            # one class left next to -1 samples: most likely a real class -1 counted as unlabelled
            raise ValueError(f"SSGAN's classifier needs at least two labelled classes next to unlabelled (-1) samples, "
                             f"found {len(classes)}. If -1 is a real class in your data (e.g. ECG200), relabel it "
                             f"first: y = np.where(y == '-1', '0', y).")
    elif len(classes) == 1:
        # every sample has the same label: allowed, as in the paper's KDD setting ("samples with a same label")
        print(f"(SSGAN) all {n_samples} samples have the same label: the classifier can only learn a constant "
              f"(the paper's KDD setting).")
    codes = np.full(n_samples, -1, dtype=int)
    codes[~unl] = inverse
    return codes, len(classes)


# ---------------------------------------------------------------- the imputation
def _impute_samples(G, batch, batch_size):
    G.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(batch["labels"]), batch_size):
            ids = torch.arange(start, min(start + batch_size, len(batch["labels"])))
            xhat, _ = G(slice_batch(batch, ids))
            out.append(xhat.cpu().numpy())
    G.train()
    return np.concatenate(out).astype(float)


def recovSSGAN(incomp_data, seq_len=24, epochs=30, batch_size=64, hidden=64, alpha=5.0, beta="auto", labels=None,
               sample_axis="window", lr=1e-3, dropout=0.5, reminder_rate=0.8, d_steps=5, pretrain=5, tr_ratio=None,
               val_ratio=0.1, self_train_fraction=0.5, seed=42, use_cuda=0, verbose=True, test_samples=None,
               sliding_windows=1):
    """Impute the NaNs of incomp_data with SSGAN. Returns (recov_data, details).

    test_samples: optional, SSGAN only. Indices of the samples to hold out (0 .. n_samples-1, samples as cut by
        sample_axis: windows of seq_len rows in order, or columns), replacing the random tr_ratio split. For protocols
        that fix the held-out samples, which the matrix alone cannot express, e.g. the paper's KDD split by calendar
        months (3, 6, 9, 12), or reusing the split of an earlier run. Held-out samples are never trained on; the NaNs
        inside them form details["test_mask"]. tr_ratio is ignored, and details["tr_ratio"] reports the effective
        share of training samples. Only with sliding_windows=0 (sliding windows have no held-out samples).

    sliding_windows: with sample_axis="window", the stride between overlapping windows (default 1, as BRITS in
        ImputeGAP: the same data gives far more training windows). All windows are trained on, so there are no
        held-out samples: tr_ratio and test_samples do not apply (an explicit tr_ratio other than 1.0 prints a note,
        test_samples raises), test_mask is empty, and the overlapping predictions are averaged on the way back.
        sliding_windows=0: non-overlapping samples with the paper's 80/20 split and test_mask. Ignored with
        sample_axis="column". A matrix with fewer than seq_len rows falls back to sliding_windows=0 (with a note).
        The stride must be at most seq_len and divide n_rows - seq_len, so that every row is in a window.

    tr_ratio: share of training samples with non-overlapping samples or columns; None (default) = 0.8, the paper's
        split.

    details: test_mask (NaNs inside held-out samples, matrix shape; empty with sliding windows, so scoring with it
    gives NaN), val_mask (V, matrix shape), train_idx, test_idx, beta, n_classes, tr_ratio, sample_axis,
    sliding_windows.
    """
    x = np.array(incomp_data, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"incomp_data must be a 2D matrix, got shape {x.shape}")
    if sample_axis not in SAMPLE_AXES:
        raise ValueError(f"sample_axis must be one of {SAMPLE_AXES}, got {sample_axis!r}")
    device = torch.device("cuda" if use_cuda else "cpu")

    # per-column standardisation, inverted on output
    mean = np.nan_to_num(np.nanmean(x, axis=0), nan=0.0) if np.isfinite(x).any() else np.zeros(x.shape[1])
    std = np.nanstd(x, axis=0) if np.isfinite(x).any() else np.ones(x.shape[1])
    std = np.where(np.isfinite(std) & (std > 0), std, 1.0)
    stride = 0                                   # sliding windows apply only to the window layout
    if sample_axis == "window":
        if x.shape[0] < seq_len and int(sliding_windows) == sliding_windows and sliding_windows > 0:
            print(f"(SSGAN) the matrix has {x.shape[0]} rows, fewer than seq_len={seq_len}, so sliding windows are not "
                  f"possible: using non-overlapping samples instead (sliding_windows=0, one sample padded to "
                  f"seq_len rows).")
            sliding_windows = 0
        check_sliding_windows(x.shape[0], seq_len, sliding_windows)
        stride = int(sliding_windows)
    if stride and test_samples is not None:
        raise ValueError("test_samples needs held-out samples, which sliding windows do not have: "
                         "pass sliding_windows=0 together with test_samples")
    samples = to_samples((x - mean) / std, seq_len=seq_len, sample_axis=sample_axis, sliding_windows=stride)
    masks = (~np.isnan(samples)).astype(float)
    n, steps, n_features = samples.shape

    codes, n_classes = (None, 2) if labels is None else encode_labels(labels, n)
    beta = resolve_beta(beta, labels)
    alpha = float(alpha)
    if stride:
        # like BRITS in ImputeGAP: train on every window, no held-out samples
        if tr_ratio is not None and float(tr_ratio) != 1.0:
            print(f"(SSGAN) tr_ratio={tr_ratio} has no effect with sliding windows (sliding_windows={stride}): every "
                  f"window is trained on and nothing is held out. Pass sliding_windows=0 for the 80/20 split.")
        train_idx, test_idx, tr_ratio = np.arange(n), np.arange(0), 1.0
    else:
        tr_ratio = 0.8 if tr_ratio is None else tr_ratio
        train_idx, test_idx = split_samples(n, tr_ratio, seed, test_samples=test_samples)
    if test_samples is not None:
        tr_ratio = len(train_idx) / n          # the effective share, for the log and details
    val = validation_mask(masks, test_idx, val_ratio, seed)

    if verbose:
        print(f"\n(IMPUTATION) SSGAN\n\tMatrix: {x.shape[0]}, {x.shape[1]}\n\tsample_axis: {sample_axis}, sliding_windows: {stride}\n\tsamples: {n} x "
              f"{steps} steps x {n_features} features\n\ttraining samples: {len(train_idx)} (tr_ratio {tr_ratio}), "
              f"held out: {len(test_idx)}{' (fixed test_samples)' if test_samples is not None else ''}\n\tlabels: {'none' if codes is None else f'{n_classes} classes'}\n\t"
              f"alpha: {alpha}, beta: {beta}\n\tepochs: {epochs}, batch_size: {batch_size}, hidden: {hidden}\n\t"
              f"device: {device}\n")

    torch.manual_seed(seed)
    train_batch = make_batch(samples[train_idx], masks[train_idx],
                             labels=None if codes is None else codes[train_idx], device=device)
    loader = DataLoader(range(len(train_idx)), batch_size=batch_size, shuffle=True,
                        collate_fn=lambda ids: slice_batch(train_batch, torch.tensor(ids, dtype=torch.long)))
    G = core.Generator(n_features=n_features, hidden=hidden).to(device)
    # at least two outputs: with a single class (the paper's KDD data) a one-output softmax would be constant and give no
    # signal at all; the paper-following reference uses two outputs and learns to predict the one class
    DC = core.DiscClassifier(n_features=n_features, hidden=hidden, n_classes=max(2, n_classes), dropout=dropout).to(device)

    on_epoch = None
    if verbose:
        held_batch = make_batch(samples[test_idx], masks[test_idx] * (1 - val[test_idx]), device=device) if val.any() else None

        def on_epoch(ep, stats):
            line = f"\tepoch {ep}: L_rec {stats['L_rec']:.4f}, L_D {stats['L_D']:.4f}, L_C {stats['L_C']:.4f}"
            if held_batch is not None:
                xhat = _impute_samples(G, held_batch, batch_size)
                v = val[test_idx]
                line += f", validation RMSE (normalised) {np.sqrt(np.mean((xhat[v] - samples[test_idx][v]) ** 2)):.4f}"
            print(line)

    core.train(G, DC, loader, n_samples=len(train_idx), n_steps=steps, epochs=epochs, alpha=alpha, beta=beta, lr=lr,
               d_steps=d_steps, pretrain=pretrain, reminder_rate=reminder_rate,
               self_train_fraction=self_train_fraction, on_epoch=on_epoch)

    # final pass: every sample, all of M visible (V included)
    xhat = _impute_samples(G, make_batch(samples, masks, device=device), batch_size)
    imputed = from_samples(np.where(masks > 0, samples, xhat), x.shape, sample_axis=sample_axis,
                           sliding_windows=stride) * std + mean
    nan = np.isnan(x)
    recov = x.copy()
    recov[nan] = imputed[nan]

    if stride:      # no held-out samples, V is empty
        test_mask, val_mask = np.zeros(x.shape, dtype=bool), np.zeros(x.shape, dtype=bool)
    else:
        held = np.zeros(samples.shape)
        held[test_idx] = 1.0
        test_mask = (from_samples(held, x.shape, sample_axis=sample_axis) > 0.5) & nan
        val_mask = from_samples(val.astype(float), x.shape, sample_axis=sample_axis) > 0.5
    details = {"test_mask": test_mask, "val_mask": val_mask, "train_idx": train_idx, "test_idx": test_idx,
               "beta": beta, "n_classes": n_classes, "tr_ratio": tr_ratio, "sample_axis": sample_axis,
               "sliding_windows": stride}
    return recov, details
