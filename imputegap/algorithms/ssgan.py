import time

from imputegap.wrapper.AlgoPython.SSGAN.recovSSGAN import recovSSGAN
from imputegap.tools import utils


def ssgan(incomp_data, seq_len=24, epochs=30, batch_size=64, hidden=64, alpha=5.0, beta="auto", labels=None,
          sample_axis="window", lr=1e-3, dropout=0.5, reminder_rate=0.8, d_steps=5, pretrain=5, tr_ratio=None,
          val_ratio=0.1, self_train_fraction=0.5, seed=42, test_samples=None, sliding_windows=1, logs=True,
          use_cuda=0, verbose=True, return_details=False):
    """
    Perform imputation using the SSGAN algorithm (semi-supervised generative adversarial network).

    Parameters
    ----------
    incomp_data : numpy.ndarray
        The input matrix with contamination (missing values represented as NaNs).

    seq_len : int, optional
        Number of rows per sample with sample_axis="window" (default 24). Ignored with sample_axis="column".

    sliding_windows : int, optional
        Stride between consecutive windows with sample_axis="window" (default 1, as for BRITS in ImputeGAP). With
        s >= 1 the windows overlap, every window is trained on (no held-out samples: tr_ratio and test_samples do not
        apply, test_mask is empty) and the overlapping predictions are averaged. 0: non-overlapping samples with the
        paper's 80/20 split and test_mask. s must be at most seq_len and divide n_rows - seq_len; a matrix with fewer
        than seq_len rows falls back to 0 (with a note).

    epochs : int, optional
        Number of training epochs (default 30, as in the paper).

    batch_size : int, optional
        Number of samples per batch (default 64; the paper uses 128 for PhysioNet and 64 otherwise).

    hidden : int, optional
        Size of the hidden state of the generator and discriminator RNNs (default 64, as in the paper).

    alpha : float, optional
        Weight of the adversarial term in the generator loss (default 5, as in the paper).

    beta : float or "auto", optional
        Weight of the classifier term in the generator loss. "auto" (default): 5 (the paper's value) when labels are
        given, 0 (no classifier) without labels. beta > 0 without labels raises an error.

    labels : array-like, optional
        One label per sample (window or column, see sample_axis); -1 or '-1' marks an unlabelled sample. With sliding
        windows that is one label per window, n_rows - seq_len + 1 labels for stride 1 (window i starts at row
        i * stride); with sliding_windows=0, ceil(n_rows / seq_len); with sample_axis="column", one per column.
        Classes whose real label is -1 (e.g. ECG200) must be relabelled first: y = np.where(y == '-1', '0', y). Never
        pass test labels (y_test). Default None (no classifier).

    sample_axis : str, optional
        "window" (default): windows of seq_len rows are the samples (overlapping with sliding_windows >= 1,
        non-overlapping with 0), the columns are the features.
        "column": one sample per column (ImputeGAP's classification datasets, one label per series).

    lr : float, optional
        Adam learning rate (default 1e-3).

    dropout : float, optional
        Dropout rate before the classifier head (default 0.5, as in the paper).

    reminder_rate : float, optional
        Share of mask entries revealed to the discriminator through the temporal reminder matrix (default 0.8).

    d_steps : int, optional
        Discriminator steps per generator step (default 5, as in the paper).

    pretrain : int, optional
        Classifier pre-training epochs (default 5, as in the paper).

    tr_ratio : float, optional
        Share of samples used for training with sliding_windows=0 or sample_axis="column" (None = 0.8, the paper's
        80/20 split). The held-out samples are never trained on; the NaNs inside them are returned as test_mask (see
        return_details). With sliding windows it has no effect; an explicit value other than 1.0 prints a note.

    val_ratio : float, optional
        Share of the observed values of the held-out samples hidden for the validation RMSE in the log (default 0.1).

    self_train_fraction : float, optional
        Share of the unlabelled samples per batch that receive pseudo-labels (default 0.5).

    seed : int, optional
        Random seed (default 42).

    test_samples : array-like, optional
        Indices of the samples to hold out, replacing the random tr_ratio split, for protocols that fix the held-out
        samples (e.g. the paper's KDD split by calendar months). Default None.

    logs : bool, optional
        Whether to log the execution time (default True).

    use_cuda : int, optional
        CUDA usage mode: 0: force CPU; 1: use CUDA if available, otherwise CPU; 2: detect CUDA automatically.

    verbose : bool, optional
        Whether to display information during the imputation (default True).

    return_details : bool, optional
        If True, return (recov_data, details) instead of recov_data. details contains test_mask (True = a NaN inside
        a held-out sample, matrix shape; empty with sliding windows), val_mask, train_idx, test_idx, beta, n_classes,
        tr_ratio, sample_axis and sliding_windows.

    Returns
    -------
    numpy.ndarray
        The imputed matrix; observed values are returned unchanged.

    Example
    -------
    .. code-block:: python

        recov_data = ssgan(incomp_data=incomp_data, seq_len=24, epochs=30)
        print(recov_data)

    References
    ----------
    Miao, X., Wu, Y., Wang, J., Gao, Y., Mao, X. & Yin, J. Generative Semi-supervised Learning for Multivariate Time
    Series Imputation. Proceedings of the AAAI Conference on Artificial Intelligence, 35(10), 8983-8991 (2021).
    https://ojs.aaai.org/index.php/AAAI/article/view/17086
    """
    start_time = time.time()  # Record start time
    use_cuda = utils.check_cuda(use_cuda=use_cuda, verbose=verbose)

    recov_data, details = recovSSGAN(incomp_data=incomp_data, seq_len=seq_len, epochs=epochs, batch_size=batch_size,
                                     hidden=hidden, alpha=alpha, beta=beta, labels=labels, sample_axis=sample_axis,
                                     lr=lr, dropout=dropout, reminder_rate=reminder_rate, d_steps=d_steps,
                                     pretrain=pretrain, tr_ratio=tr_ratio, val_ratio=val_ratio,
                                     self_train_fraction=self_train_fraction, seed=seed, use_cuda=use_cuda,
                                     verbose=verbose, test_samples=test_samples, sliding_windows=sliding_windows)

    end_time = time.time()
    if logs and verbose:
        print(f"\n> logs: imputation ssgan - Execution Time: {(end_time - start_time):.4f} seconds\n")

    if return_details:
        return recov_data, details
    return recov_data
