"""
Interface tests for SSGAN (Miao et al., AAAI 2021) in ImputeGAP.

These tests check the parts that ImputeGAP's tolerance test (test_imputation_ssgan.py) cannot see: the matrix <-> sample
adapter, the masks, the train/test split, the label handling, and the parameter rules that SSGAN adds to ImputeGAP's
interface (labels, sample_axis, test_mask, tr_ratio resolution, beta="auto"). They use small synthetic matrices and
tiny models, so they run in seconds on a CPU; only the last test uses an ImputeGAP dataset (Strawberry).
"""
import contextlib
import io
import unittest

import numpy as np
import torch

from imputegap.wrapper.AlgoPython.SSGAN import model as M
from imputegap.wrapper.AlgoPython.SSGAN import recovSSGAN as R

# tiny models so that every end-to-end call takes seconds
# sliding_windows=0: these tests check the paper's samples, split and test_mask; TestSlidingWindows checks the default
FAST = {"seq_len": 12, "epochs": 1, "batch_size": 8, "hidden": 8, "d_steps": 1, "pretrain": 1, "sliding_windows": 0}


def reference_parse_delta(masks):
    """parse_delta from ds-seminar/ssgan-paper/prep_physionet.py (BRITS definition), copied unchanged as the reference:
    1 at the first step, then 1 + previous delta where the variable is missing. masks: (steps, features)."""
    deltas = [np.ones(masks.shape[1])]
    for h in range(1, masks.shape[0]):
        deltas.append(np.ones(masks.shape[1]) + (1 - masks[h]) * deltas[-1])
    return np.array(deltas)


def synthetic(n_rows=100, n_cols=4, missing=0.15, seed=0):
    """Smooth series with scattered NaNs; returns (complete, incomplete)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_rows)[:, None]
    full = np.sin(t / 7.0 + np.arange(n_cols)) + 0.1 * rng.standard_normal((n_rows, n_cols))
    incomp = full.copy()
    incomp[rng.random((n_rows, n_cols)) < missing] = np.nan
    return full, incomp


def held_out_rows(test_idx, seq_len, n_rows):
    rows = np.zeros(n_rows, dtype=bool)
    for i in test_idx:
        rows[i * seq_len:(i + 1) * seq_len] = True
    return rows


def silent(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


# ======================================================================================== adapter: matrix <-> samples
class TestSamples(unittest.TestCase):

    def test_window_round_trip_divisible(self):
        _, x = synthetic(n_rows=96)
        s = R.to_samples(x, seq_len=12, sample_axis="window")
        self.assertEqual(s.shape, (8, 12, 4))
        np.testing.assert_array_equal(s[3], x[36:48])
        np.testing.assert_array_equal(R.from_samples(s, x.shape, sample_axis="window"), x)

    def test_window_round_trip_not_divisible(self):
        """100 rows, seq_len 12: the last window holds 4 real rows; the padding is missing (NaN) and dropped again."""
        _, x = synthetic(n_rows=100)
        s = R.to_samples(x, seq_len=12, sample_axis="window")
        self.assertEqual(s.shape, (9, 12, 4))
        np.testing.assert_array_equal(s[8, :4], x[96:])
        self.assertTrue(np.isnan(s[8, 4:]).all())
        np.testing.assert_array_equal(R.from_samples(s, x.shape, sample_axis="window"), x)

    def test_column_round_trip(self):
        """sample_axis="column" (D3a): one sample per column, steps = rows, one feature."""
        _, x = synthetic(n_rows=50, n_cols=6)
        s = R.to_samples(x, seq_len=12, sample_axis="column")
        self.assertEqual(s.shape, (6, 50, 1))
        np.testing.assert_array_equal(s[2, :, 0], x[:, 2])
        np.testing.assert_array_equal(R.from_samples(s, x.shape, sample_axis="column"), x)

    def test_unknown_sample_axis(self):
        _, x = synthetic()
        with self.assertRaises(ValueError):
            R.to_samples(x, seq_len=12, sample_axis="rows")


class TestDeltasAndBatch(unittest.TestCase):

    def setUp(self):
        _, x = synthetic(n_rows=96)
        self.samples = R.to_samples(x, seq_len=12, sample_axis="window")
        self.masks = (~np.isnan(self.samples)).astype(float)

    def test_deltas_equal_parse_delta(self):
        d = R.compute_deltas(self.masks)
        self.assertEqual(d.shape, self.masks.shape)
        for i in range(len(self.masks)):
            np.testing.assert_array_equal(d[i], reference_parse_delta(self.masks[i]))

    def test_batch_both_directions(self):
        b = R.make_batch(self.samples, self.masks)
        fw, bw = b["forward"], b["backward"]
        for side in (fw, bw):
            for key in ("values", "masks", "deltas"):
                self.assertEqual(tuple(side[key].shape), self.samples.shape)
                self.assertEqual(side[key].dtype, torch.float32)
        values = np.nan_to_num(self.samples, nan=0.0)
        np.testing.assert_allclose(fw["values"].numpy(), values, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(fw["masks"].numpy(), self.masks)
        np.testing.assert_array_equal(fw["deltas"].numpy(), R.compute_deltas(self.masks))
        np.testing.assert_allclose(bw["values"].numpy(), values[:, ::-1], rtol=0, atol=1e-6)
        np.testing.assert_array_equal(bw["masks"].numpy(), self.masks[:, ::-1])
        np.testing.assert_array_equal(bw["deltas"].numpy(), R.compute_deltas(self.masks[:, ::-1]))
        np.testing.assert_array_equal(b["idx"].numpy(), np.arange(len(self.samples)))

    def test_batch_unlabelled_samples(self):
        """Encoded label -1 = unlabelled (D3): labelled flag 0, and the label index stays valid for the loss."""
        codes = np.array([0, -1, 1, 1, -1, 0, 0, 1])
        b = R.make_batch(self.samples, self.masks, labels=codes)
        np.testing.assert_array_equal(b["labeled"].numpy(), (codes != -1).astype(float))
        lab = b["labels"].numpy()
        np.testing.assert_array_equal(lab[codes != -1], codes[codes != -1])
        self.assertTrue((lab >= 0).all())

    def test_batch_without_labels(self):
        b = R.make_batch(self.samples, self.masks)
        self.assertEqual(b["labeled"].sum().item(), 0)


# ======================================================================================== split and masks (D4, section 2.2)
class TestSplit(unittest.TestCase):

    def test_exact_count_and_partition(self):
        for n, tr in ((9, 0.8), (50, 0.8), (42, 0.5), (10, 0.9)):
            train, test = R.split_samples(n, tr_ratio=tr, seed=3)
            self.assertEqual(len(train), int(round(tr * n)))
            self.assertEqual(set(train) | set(test), set(range(n)))
            self.assertFalse(set(train) & set(test))

    def test_seeded(self):
        a = R.split_samples(50, tr_ratio=0.8, seed=1)
        b = R.split_samples(50, tr_ratio=0.8, seed=1)
        c = R.split_samples(50, tr_ratio=0.8, seed=2)
        np.testing.assert_array_equal(a[0], b[0])
        self.assertNotEqual(set(a[0]), set(c[0]))

    def test_full_training(self):
        train, test = R.split_samples(9, tr_ratio=1.0, seed=0)
        self.assertEqual(len(train), 9)
        self.assertEqual(len(test), 0)

    def test_fixed_test_samples(self):
        """A fixed split (e.g. the paper's KDD months) replaces the random one; tr_ratio is then ignored."""
        train, test = R.split_samples(9, tr_ratio=0.8, seed=0, test_samples=[7, 2])
        np.testing.assert_array_equal(test, [2, 7])
        np.testing.assert_array_equal(train, [0, 1, 3, 4, 5, 6, 8])
        for bad in ([2, 2], [9], [-1], list(range(9))):
            with self.assertRaises(ValueError):
                R.split_samples(9, tr_ratio=0.8, seed=0, test_samples=bad)

    def test_invalid_ratio(self):
        for tr in (0.0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                R.split_samples(9, tr_ratio=tr, seed=0)
        with self.assertRaises(ValueError):   # round(0.1 * 3) = 0 training samples
            R.split_samples(3, tr_ratio=0.1, seed=0)


class TestValidationMask(unittest.TestCase):

    def setUp(self):
        _, x = synthetic(n_rows=96)
        self.masks = (~np.isnan(R.to_samples(x, seq_len=12, sample_axis="window"))).astype(float)
        self.held = np.array([1, 5])

    def test_only_observed_in_held_out_samples(self):
        v = R.validation_mask(self.masks, self.held, val_ratio=0.1, seed=0)
        self.assertEqual(v.shape, self.masks.shape)
        self.assertEqual(v.dtype, bool)
        self.assertFalse((v & (self.masks == 0)).any(), "V must be disjoint from the missing values")
        outside = np.ones(len(self.masks), dtype=bool)
        outside[self.held] = False
        self.assertFalse(v[outside].any(), "V may only lie in held-out samples")
        self.assertEqual(v.sum(), int(round(0.1 * self.masks[self.held].sum())))

    def test_seeded_and_empty_cases(self):
        a = R.validation_mask(self.masks, self.held, val_ratio=0.1, seed=4)
        b = R.validation_mask(self.masks, self.held, val_ratio=0.1, seed=4)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(R.validation_mask(self.masks, self.held, val_ratio=0.0, seed=0).any())
        self.assertFalse(R.validation_mask(self.masks, np.array([], dtype=int), val_ratio=0.1, seed=0).any())


# ======================================================================================== parameter rules (D2b, D4a)
class TestResolution(unittest.TestCase):

    def test_tr_ratio_order(self):
        """D4a: explicit argument -> params -> task ("classification" brings its own test set: 1.0) -> 0.8 (paper)."""
        self.assertEqual(R.resolve_tr_ratio(0.5, {"tr_ratio": 0.7}, "classification"), 0.5)
        self.assertEqual(R.resolve_tr_ratio(None, {"tr_ratio": 0.7}, "classification"), 0.7)
        self.assertEqual(R.resolve_tr_ratio(None, {}, "classification"), 1.0)
        self.assertEqual(R.resolve_tr_ratio(None, None, "classification"), 1.0)
        self.assertEqual(R.resolve_tr_ratio(None, None, "default"), 0.8)
        self.assertEqual(R.resolve_tr_ratio(None, {"epochs": 3}, "forecasting"), 0.8)

    def test_beta(self):
        """D2b: "auto" = 5 (paper) with labels, 0 without; explicit values respected; beta > 0 needs labels."""
        labels = np.array(["1", "2"])
        self.assertEqual(R.resolve_beta("auto", None), 0.0)
        self.assertEqual(R.resolve_beta("auto", labels), 5.0)
        self.assertEqual(R.resolve_beta(0, labels), 0.0)
        self.assertEqual(R.resolve_beta(2.5, labels), 2.5)
        self.assertEqual(R.resolve_beta(0, None), 0.0)
        with self.assertRaises(ValueError):
            R.resolve_beta(5, None)


class TestLabels(unittest.TestCase):

    def test_string_labels_as_imputegap_gives_them(self):
        codes, n_classes = R.encode_labels(np.array(["1", "2", "1", "2"]), n_samples=4)
        np.testing.assert_array_equal(codes, [0, 1, 0, 1])
        self.assertEqual(n_classes, 2)

    def test_unlabelled_marker(self):
        """D3/D3b: -1 marks unlabelled, as an integer or as the string '-1' (sklearn convention)."""
        codes, n = silent(R.encode_labels, np.array(["1", "-1", "2", "1"]), n_samples=4)
        np.testing.assert_array_equal(codes, [0, -1, 1, 0])
        self.assertEqual(n, 2)
        codes, n = silent(R.encode_labels, np.array([3, -1, 5, 3]), n_samples=4)
        np.testing.assert_array_equal(codes, [0, -1, 1, 0])
        codes, n = silent(R.encode_labels, np.array([3.0, -1.0, 5.0, 3.0]), n_samples=4)
        np.testing.assert_array_equal(codes, [0, -1, 1, 0])

    def test_unlabelled_count_is_reported(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            R.encode_labels(np.array(["1", "-1", "2", "-1", "1"]), n_samples=5)
        self.assertIn("2", out.getvalue())
        self.assertIn("unlabelled", out.getvalue().lower())

    def test_single_class_without_unlabelled_is_allowed(self):
        """(a), 2026-12-13: all samples with the same label is the paper's KDD setting ("samples with a same label")."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            codes, n = R.encode_labels(np.array(["1"] * 5), n_samples=5)
        np.testing.assert_array_equal(codes, [0] * 5)
        self.assertEqual(n, 1)
        self.assertIn("same label", out.getvalue())

    def test_single_class_next_to_unlabelled_is_an_error(self):
        for y in (np.array(["1", "-1", "1"]), np.array(["-1", "-1", "-1"])):
            with self.assertRaises(ValueError):
                silent(R.encode_labels, y, n_samples=3)

    def test_wrong_length(self):
        with self.assertRaises(ValueError):
            R.encode_labels(np.array(["1", "2", "1"]), n_samples=4)

    def test_real_minus_one_class_needs_relabelling(self):
        """D3b: a dataset whose real classes are '-1' and '1' (ECG200, Wafer, FordA) leaves one labelled class
        if passed as-is, and must fail loudly; after the documented relabelling it works."""
        y = np.array(["-1", "1", "-1", "1"])
        with self.assertRaises(ValueError) as ctx:
            silent(R.encode_labels, y, n_samples=4)
        self.assertIn("relabel", str(ctx.exception).lower())
        codes, n = R.encode_labels(np.where(y == "-1", "0", y), n_samples=4)
        self.assertEqual(n, 2)
        self.assertFalse((codes == -1).any())


# ======================================================================================== model core
class TestModel(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(0)
        _, x = synthetic(n_rows=192, n_cols=3)
        samples = R.to_samples(x, seq_len=12, sample_axis="window")
        masks = (~np.isnan(samples)).astype(float)
        self.codes = np.arange(len(samples)) % 2
        self.batch = R.make_batch(samples, masks, labels=self.codes)
        self.m = self.batch["forward"]["masks"]
        self.G = M.Generator(n_features=3, hidden=8)
        self.DC = M.DiscClassifier(n_features=3, hidden=8, n_classes=2, dropout=0.5)
        self.r = M.reminder(self.m, M.draw_k(len(samples), 12, 3, rate=0.8))

    def test_reminder(self):
        """Eq. 3: R = K*M + 0.5(1-K)."""
        k = M.draw_k(4000, 12, 3, rate=0.8)
        self.assertEqual(tuple(k.shape), (4000, 12, 3))
        self.assertAlmostEqual(k.mean().item(), 0.8, delta=0.01)
        m = (torch.rand(4000, 12, 3) < 0.7).float()
        r = M.reminder(m, k)
        self.assertTrue(torch.equal(r[k == 1], m[k == 1]))
        self.assertTrue((r[k == 0] == 0.5).all())

    def _generator_grad(self, term):
        self.G.zero_grad()
        self.DC.zero_grad()
        xhat, l_rec = self.G(self.batch)
        if term == "reconstruction":
            loss = l_rec
        elif term == "adversarial":
            loss = ((1 - self.m) * torch.log(1 - self.DC.discriminate(xhat, self.r) + M.EPS)).mean()
        else:
            loss = M.class_loss(self.DC.classify(xhat, self.r), self.batch["labels"], self.batch["labeled"])
        loss.backward()
        return sum(p.grad.abs().sum().item() for p in self.G.parameters() if p.grad is not None)

    def test_every_loss_term_reaches_the_generator(self):
        """The paper's point: the discriminator and the classifier must send gradient to the generator
        (the released code does not)."""
        for term in ("reconstruction", "adversarial", "classifier"):
            self.assertGreater(self._generator_grad(term), 0.0, term)

    def test_unlabelled_samples_carry_no_class_loss(self):
        xhat, _ = self.G(self.batch)
        probs = self.DC.classify(xhat, self.r)
        zero = torch.zeros_like(self.batch["labeled"])
        self.assertEqual(M.class_loss(probs, self.batch["labels"], zero).item(), 0.0)

    def test_targets_keep_true_labels(self):
        """With every sample labelled, self-training changes nothing."""
        xhat, _ = self.G(self.batch)
        labels, weight = M.targets(self.DC, xhat.detach(), self.r, self.batch, fraction=0.5)
        self.assertTrue(torch.equal(labels, self.batch["labels"]))
        self.assertTrue(torch.equal(weight, self.batch["labeled"]))


# ======================================================================================== the wrapper end to end
class TestRecovSSGAN(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.full, cls.incomp = synthetic(n_rows=100, n_cols=4)
        cls.recov, cls.details = silent(R.recovSSGAN, cls.incomp.copy(), tr_ratio=0.8, seed=0, verbose=False, **FAST)
        cls.held = held_out_rows(cls.details["test_idx"], FAST["seq_len"], len(cls.incomp))

    def test_output_contract(self):
        """ImputeGAP's contract: same shape, no NaN, observed values unchanged, only NaNs filled."""
        obs = ~np.isnan(self.incomp)
        self.assertEqual(self.recov.shape, self.incomp.shape)
        self.assertFalse(np.isnan(self.recov).any())
        np.testing.assert_array_equal(self.recov[obs], self.incomp[obs])

    def test_split_and_test_mask(self):
        """9 windows (the last one padded), tr_ratio 0.8 -> 7 training windows; test_mask = NaNs in held-out windows."""
        self.assertEqual(len(self.details["train_idx"]), 7)
        self.assertEqual(len(self.details["test_idx"]), 2)
        expected = np.isnan(self.incomp) & self.held[:, None]
        self.assertEqual(self.details["test_mask"].dtype, bool)
        np.testing.assert_array_equal(self.details["test_mask"], expected)
        self.assertTrue(expected.any())

    def test_validation_mask_in_matrix_space(self):
        v = self.details["val_mask"]
        self.assertEqual(v.shape, self.incomp.shape)
        self.assertFalse((v & np.isnan(self.incomp)).any())
        self.assertFalse(v[~self.held].any())

    def test_same_seed_same_output(self):
        again, _ = silent(R.recovSSGAN, self.incomp.copy(), tr_ratio=0.8, seed=0, verbose=False, **FAST)
        np.testing.assert_array_equal(again, self.recov)

    def test_held_out_windows_never_trained_on(self):
        """Permute the observed values inside the held-out windows (column by column, NaN pattern kept, so the
        normalisation statistics stay the same). The training windows must be imputed exactly as before; the
        held-out windows must change (otherwise the test has no power)."""
        rng = np.random.default_rng(7)
        altered = self.incomp.copy()
        for j in range(altered.shape[1]):
            rows = np.where(self.held & ~np.isnan(altered[:, j]))[0]
            altered[rows, j] = altered[rng.permutation(rows), j]
        recov2, details2 = silent(R.recovSSGAN, altered, tr_ratio=0.8, seed=0, verbose=False, **FAST)
        np.testing.assert_array_equal(details2["test_idx"], self.details["test_idx"])
        nan = np.isnan(self.incomp)
        np.testing.assert_allclose(recov2[nan & ~self.held[:, None]], self.recov[nan & ~self.held[:, None]], rtol=0, atol=1e-5)
        self.assertFalse(np.allclose(recov2[nan & self.held[:, None]], self.recov[nan & self.held[:, None]], rtol=0, atol=1e-9))

    def test_final_pass_sees_validation_values(self):
        """V is hidden only for the validation score; the final imputation must use it. Swapping two V values of
        one column keeps the statistics and the training, so it can only change the output if the final pass sees V."""
        v = self.details["val_mask"]
        col = next(j for j in range(v.shape[1]) if len(np.unique(self.incomp[v[:, j], j])) >= 2)
        rows = np.where(v[:, col])[0]
        a = rows[0]
        b = next(r for r in rows[1:] if self.incomp[r, col] != self.incomp[a, col])
        swapped = self.incomp.copy()
        swapped[a, col], swapped[b, col] = swapped[b, col], swapped[a, col]
        recov2, _ = silent(R.recovSSGAN, swapped, tr_ratio=0.8, seed=0, verbose=False, **FAST)
        nan = np.isnan(self.incomp) & self.held[:, None]
        self.assertFalse(np.allclose(recov2[nan], self.recov[nan], rtol=0, atol=1e-9))

    def test_full_training_holds_nothing_out(self):
        _, details = silent(R.recovSSGAN, self.incomp.copy(), tr_ratio=1.0, seed=0, verbose=False, **FAST)
        self.assertEqual(len(details["test_idx"]), 0)
        self.assertFalse(details["test_mask"].any())

    def test_labels_switch_the_classifier_on(self):
        labels = np.array(["a", "b"] * 4 + ["a"])     # one per window (9)
        recov, details = silent(R.recovSSGAN, self.incomp.copy(), labels=labels, seed=0, verbose=False, **FAST)
        self.assertEqual(details["beta"], 5.0)
        self.assertEqual(details["n_classes"], 2)
        self.assertFalse(np.isnan(recov).any())

    def test_fixed_test_samples(self):
        _, details = silent(R.recovSSGAN, self.incomp.copy(), test_samples=[0, 8], seed=0, verbose=False, **FAST)
        np.testing.assert_array_equal(details["test_idx"], [0, 8])
        held = held_out_rows([0, 8], FAST["seq_len"], len(self.incomp))
        np.testing.assert_array_equal(details["test_mask"], np.isnan(self.incomp) & held[:, None])

    def test_single_class_labels_run_the_classifier(self):
        """The paper's KDD setting: one label for every sample, classifier on (beta 5)."""
        recov, details = silent(R.recovSSGAN, self.incomp.copy(), labels=np.array(["1"] * 9), seed=0, verbose=False, **FAST)
        self.assertEqual(details["beta"], 5.0)
        self.assertEqual(details["n_classes"], 1)
        self.assertFalse(np.isnan(recov).any())

    def test_no_labels_no_classifier(self):
        self.assertEqual(self.details["beta"], 0.0)

    def test_label_errors(self):
        with self.assertRaises(ValueError):    # 8 labels for 9 windows
            silent(R.recovSSGAN, self.incomp.copy(), labels=np.array(["a", "b"] * 4), verbose=False, **FAST)
        with self.assertRaises(ValueError):    # beta > 0 without labels
            silent(R.recovSSGAN, self.incomp.copy(), beta=3.0, verbose=False, **FAST)

    def test_column_layout(self):
        """sample_axis="column": 6 columns -> round(0.8 * 6) = 5 training columns, one column held out entirely."""
        _, x = synthetic(n_rows=40, n_cols=6, seed=1)
        recov, details = silent(R.recovSSGAN, x.copy(), sample_axis="column", tr_ratio=0.8, seed=0, verbose=False, **FAST)
        self.assertEqual(recov.shape, x.shape)
        self.assertFalse(np.isnan(recov).any())
        self.assertEqual(len(details["test_idx"]), 1)
        cols = np.zeros(6, dtype=bool)
        cols[details["test_idx"]] = True
        np.testing.assert_array_equal(details["test_mask"], np.isnan(x) & cols[None, :])


# ======================================================================================== ImputeGAP interface
class TestSlidingWindows(unittest.TestCase):
    """The default since 2026-12-13, as BRITS in ImputeGAP: overlapping windows, all trained on, averaged back."""

    def test_windows_start_every_stride_rows(self):
        x = np.arange(20.0).reshape(10, 2)
        w = R.to_samples(x, seq_len=4, sliding_windows=1)
        self.assertEqual(w.shape, (7, 4, 2))
        for i in range(7):
            np.testing.assert_array_equal(w[i], x[i:i + 4])
        self.assertEqual(R.to_samples(x, seq_len=4, sliding_windows=2).shape, (4, 4, 2))

    def test_overlapping_values_are_averaged(self):
        windows = np.zeros((3, 2, 1))
        windows[:, :, 0] = [[1, 2], [4, 6], [8, 10]]      # rows 0-1, 1-2, 2-3
        back = R.from_samples(windows, (4, 1), sliding_windows=1)
        np.testing.assert_allclose(back[:, 0], [1, (2 + 4) / 2, (6 + 8) / 2, 10])

    def test_round_trip(self):
        full, _ = synthetic(n_rows=50, n_cols=3, seed=4)
        for stride in (1, 2):
            back = R.from_samples(R.to_samples(full, seq_len=10, sliding_windows=stride), full.shape, sliding_windows=stride)
            np.testing.assert_allclose(back, full, rtol=1e-6, atol=1e-6)

    def test_rows_must_be_covered(self):
        x = np.zeros((10, 2))
        for seq_len, stride in ((12, 1), (4, 4), (4, -1), (4, 1.5), (2, 4)):    # (2, 4): rows 2-3, 6-9 uncovered
            with self.assertRaises(ValueError):
                R.check_sliding_windows(len(x), seq_len, stride)
        R.check_sliding_windows(len(x), 4, 2)     # (10 - 4) % 2 == 0

    def test_default_trains_on_every_window(self):
        full, incomp = synthetic(n_rows=60, n_cols=3, seed=5)
        params = {k: v for k, v in FAST.items() if k != "sliding_windows"}
        recov, details = silent(R.recovSSGAN, incomp.copy(), seed=0, verbose=False, **params)
        self.assertEqual(details["sliding_windows"], 1)
        self.assertEqual(len(details["train_idx"]), 60 - FAST["seq_len"] + 1)
        self.assertEqual(len(details["test_idx"]), 0)
        self.assertEqual(details["tr_ratio"], 1.0)
        self.assertFalse(details["test_mask"].any())
        self.assertFalse(np.isnan(recov).any())
        observed = ~np.isnan(incomp)
        np.testing.assert_array_equal(recov[observed], incomp[observed])

    def test_explicit_tr_ratio_is_reported_as_ignored(self):
        _, incomp = synthetic(n_rows=60, n_cols=3, seed=5)
        sliding = dict(FAST, sliding_windows=1)
        for kwargs, noted in (({}, False), ({"tr_ratio": 1.0}, False), ({"tr_ratio": 0.8}, True)):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                _, details = R.recovSSGAN(incomp.copy(), seed=0, verbose=False, **kwargs, **sliding)
            self.assertEqual("has no effect" in out.getvalue(), noted, kwargs)
            self.assertEqual(details["tr_ratio"], 1.0)

    def test_class_notes_only_an_explicit_tr_ratio(self):
        from imputegap.tools import utils
        _, incomp = synthetic(n_rows=60, n_cols=3, seed=5)
        params = {k: v for k, v in FAST.items() if k != "sliding_windows"}       # the default: sliding windows
        for kwargs, noted in (({}, False), ({"tr_ratio": 0.8}, True)):
            imputer = silent(utils.config_impute_algorithm, incomp_data=incomp, algorithm="ssgan", verbose=False)
            imputer.verbose = False
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                imputer.impute(params=dict(params), **kwargs)
            self.assertEqual("has no effect" in out.getvalue(), noted, kwargs)
            self.assertFalse(imputer.test_mask.any())

    def test_short_matrix_falls_back_to_non_overlapping(self):
        """Fewer rows than seq_len: no sliding window fits, so one padded non-overlapping sample is used (a note)."""
        _, incomp = synthetic(n_rows=FAST["seq_len"] - 2, n_cols=3, seed=7)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            recov, details = R.recovSSGAN(incomp.copy(), seed=0, verbose=False, **dict(FAST, sliding_windows=1))
        self.assertIn("sliding windows are not possible", out.getvalue())
        self.assertEqual(details["sliding_windows"], 0)
        self.assertEqual(recov.shape, incomp.shape)
        self.assertFalse(np.isnan(recov).any())

    def test_test_samples_need_non_overlapping_samples(self):
        _, incomp = synthetic(n_rows=60, n_cols=3, seed=5)
        with self.assertRaises(ValueError):
            silent(R.recovSSGAN, incomp.copy(), test_samples=[0], verbose=False, **dict(FAST, sliding_windows=1))

    def test_column_layout_ignores_sliding_windows(self):
        _, incomp = synthetic(n_rows=30, n_cols=6, seed=6)
        _, details = silent(R.recovSSGAN, incomp.copy(), sample_axis="column", tr_ratio=0.8, seed=0, verbose=False,
                            **dict(FAST, sliding_windows=1))
        self.assertEqual(details["sliding_windows"], 0)
        self.assertEqual(len(details["train_idx"]) + len(details["test_idx"]), 6)


class TestImputeGAPInterface(unittest.TestCase):

    def test_registered(self):
        from imputegap.recovery.manager import TimeSeries
        from imputegap.tools import utils
        ts = silent(TimeSeries)
        self.assertIn("SSGAN", ts.algorithms)
        self.assertIn("SSGAN", utils.list_of_algorithms_deep_learning())

    def _imputer(self, incomp, task="default"):
        from imputegap.recovery.imputation import Imputation
        from imputegap.tools import utils
        imputer = silent(utils.config_impute_algorithm, incomp_data=incomp, algorithm="ssgan", task=task, verbose=False)
        self.assertIsInstance(imputer, Imputation.DeepLearning.SSGAN)
        self.assertEqual(imputer.algorithm, "ssgan")
        imputer.verbose = False
        return imputer

    def test_impute_and_score(self):
        full, incomp = synthetic()
        imputer = self._imputer(incomp)
        silent(imputer.impute, params=dict(FAST))
        self.assertEqual(imputer.recov_data.shape, incomp.shape)
        self.assertFalse(np.isnan(imputer.recov_data).any())
        self.assertTrue(imputer.test_mask.any())
        silent(imputer.score, full, mask=imputer.test_mask)
        self.assertTrue(np.isfinite(imputer.metrics["RMSE"]))

    def test_class_equals_adapter(self):
        """The class only forwards parameters: with the paper's protocol (sliding_windows=0, fixed held-out samples,
        labels) it returns exactly what recovSSGAN returns for the same parameters. recovSSGAN itself is checked
        against the paper-following reference outside the repository (KDD, PhysioNet, Activity)."""
        _, incomp = synthetic(n_rows=96, n_cols=4, seed=8)
        labels = np.array([0, 1, -1, 0, 1, 0, 1, -1])                 # 96 rows / seq_len 12 = 8 windows
        params = dict(FAST, labels=labels, test_samples=[2, 5], seed=3)
        imputer = self._imputer(incomp.copy())
        imputer.use_cuda = 0
        silent(imputer.impute, params=dict(params))
        recov, details = silent(R.recovSSGAN, incomp.copy(), use_cuda=0, verbose=False, **params)
        self.assertEqual(details["beta"], 5)
        self.assertTrue(details["test_mask"].any())
        np.testing.assert_array_equal(imputer.recov_data, recov)
        np.testing.assert_array_equal(imputer.test_mask, details["test_mask"])

    def test_classification_task_defaults(self):
        """task="classification": tr_ratio 1.0 (own test set, D4a) and sample_axis "column" (D3a) come from the task,
        also when the caller passes only some params (labels reach SSGAN that way)."""
        _, incomp = synthetic(n_rows=40, n_cols=6, seed=2)
        imputer = self._imputer(incomp, task="classification")
        silent(imputer.impute, params=dict(FAST))
        self.assertFalse(imputer.test_mask.any())
        # an explicit tr_ratio wins over the task; held-out samples are then whole columns
        silent(imputer.impute, params=dict(FAST), tr_ratio=0.8)
        self.assertTrue(imputer.test_mask.any())
        for j in range(incomp.shape[1]):
            col = imputer.test_mask[:, j]
            self.assertTrue((not col.any()) or np.array_equal(col, np.isnan(incomp[:, j])), f"column {j}")

    def test_strawberry_by_dataset(self):
        """The paper's setting on ImputeGAP's labelled data: one model, all classes, labels passed as params (D3a)."""
        from imputegap.recovery.manager import TimeSeries
        from imputegap.tools import utils
        ts = silent(TimeSeries)
        silent(ts.load_classify_dataset, "Strawberry", verbose=False)
        sets = ts.load_proper_output_classify()
        y_train = sets[1]
        params = dict(FAST, batch_size=64, labels=y_train)
        alg, recov, miss = silent(utils.prepare_series_by_class, labels=y_train, raw_data=ts.data.copy(), imputer="ssgan",
                                  params=params, imputation_by_class=False, task="classification", verbose=False)
        self.assertEqual(recov.shape, ts.data.shape)
        self.assertFalse(np.isnan(recov).any())

    def test_strawberry_by_class_rejects_full_labels(self):
        """By-class mode calls SSGAN once per class with the same params, so the full label list cannot match."""
        from imputegap.recovery.manager import TimeSeries
        from imputegap.tools import utils
        ts = silent(TimeSeries)
        silent(ts.load_classify_dataset, "Strawberry", verbose=False)
        y_train = ts.load_proper_output_classify()[1]
        with self.assertRaises(ValueError):
            silent(utils.prepare_series_by_class, labels=y_train, raw_data=ts.data.copy(), imputer="ssgan",
                   params=dict(FAST, labels=y_train), imputation_by_class=True, task="classification", verbose=False)


if __name__ == "__main__":
    unittest.main()
