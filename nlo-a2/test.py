"""Local tests for NLO Assignment 2 (synthetic data; optional real data file)."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from main import (
    bisection,
    grad_llh,
    image_data,
    line_search_BFGS,
    load_data,
    log_likelihood,
    mlogit,
    mlogit_accuracy,
    split_mlogit_accuracies,
    train_test_split,
)


def _make_synth(m: int = 40, p: int = 4, d: int = 3, seed: int = 0):
    """Create a separable-ish synthetic one-hot classification problem."""
    rng = np.random.default_rng(seed)
    # True parameters for classes 0..d-2; class d-1 is baseline
    true_theta = rng.normal(0.0, 1.0, size=(d - 1) * (p + 1))
    X = rng.normal(0.0, 1.0, size=(m, p))

    # Build probabilities from true_theta and sample labels
    from main import class_probabilities

    probs = class_probabilities(true_theta, X, d)
    labels = np.array([rng.choice(d, p=probs[i]) for i in range(m)])
    Y = np.zeros((m, d), dtype=float)
    Y[np.arange(m), labels] = 1.0
    return X, Y, true_theta


class TestLoadData(unittest.TestCase):
    def test_shapes_scaling_one_hot(self):
        # Labels 2,0,1 → sorted classes [0,1,2]; features not yet scaled
        content = (
            "label;f1;f2;f3;f4\n"
            "2;0;10;20;30\n"
            "0;5;15;25;35\n"
            "1;10;20;30;40\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            X, Y = load_data(path)
            self.assertEqual(X.ndim, 2)
            self.assertEqual(Y.ndim, 2)
            self.assertEqual(X.shape, (3, 4))
            self.assertEqual(Y.shape, (3, 3))
            self.assertTrue(np.allclose(Y.sum(axis=1), 1.0))
            # Sorted class order: 0,1,2 → rows map to [0,1,0], [1,0,0], [0,0,1]
            np.testing.assert_array_equal(Y[0], [0, 0, 1])
            np.testing.assert_array_equal(Y[1], [1, 0, 0])
            np.testing.assert_array_equal(Y[2], [0, 1, 0])
            self.assertAlmostEqual(float(X.min()), 0.0)
            self.assertAlmostEqual(float(X.max()), 1.0)
            # Affine: original min 0 → 0, max 40 → 1
            self.assertAlmostEqual(X[0, 0], 0.0)
            self.assertAlmostEqual(X[2, 3], 1.0)
            self.assertAlmostEqual(X[1, 0], 5.0 / 40.0)
            self.assertIsInstance(float(X[0, 0]), float)
        finally:
            os.unlink(path)


class TestImageData(unittest.TestCase):
    def test_invert_and_reshape(self):
        side = 4
        p = side * side
        row = np.linspace(0.0, 1.0, p)
        X = np.vstack([row, 1.0 - row])
        img = image_data(X, 0)
        self.assertEqual(img.ndim, 2)
        self.assertEqual(img.shape, (side, side))
        self.assertGreaterEqual(float(img.min()), 0.0)
        self.assertLessEqual(float(img.max()), 1.0)
        # First feature was 0 → after invert becomes 1 (white)
        self.assertAlmostEqual(float(img[0, 0]), 1.0)
        # Last feature was 1 → after invert becomes 0 (black)
        self.assertAlmostEqual(float(img[-1, -1]), 0.0)
        img1 = image_data(X, 1)
        np.testing.assert_allclose(img1, 1.0 - (1.0 - row).reshape(side, side))


class TestGradLlh(unittest.TestCase):
    def test_shape_and_finite_difference(self):
        X, Y, _ = _make_synth(m=25, p=3, d=3, seed=1)
        n_params = (Y.shape[1] - 1) * (X.shape[1] + 1)
        theta = np.linspace(-0.2, 0.3, n_params)
        g = grad_llh(theta, X, Y)
        self.assertEqual(g.ndim, 1)
        self.assertEqual(g.shape, (n_params,))

        # Central finite differences on F
        eps = 1e-6
        g_fd = np.empty_like(g)
        for k in range(n_params):
            e = np.zeros(n_params)
            e[k] = eps
            g_fd[k] = (log_likelihood(theta + e, X, Y) - log_likelihood(theta - e, X, Y)) / (
                2 * eps
            )
        self.assertTrue(np.allclose(g, g_fd, rtol=1e-5, atol=1e-5), msg=np.max(np.abs(g - g_fd)))


class TestBisection(unittest.TestCase):
    def test_quadratic_minimum(self):
        # phi(alpha) = 0.5*(alpha - 2)^2 → phi' = alpha - 2; root at 2
        def deriv(a):
            return a - 2.0

        # Need grad(L) < 0: L=0 works
        a_star = bisection(deriv, 0.0, 1e-4)
        self.assertAlmostEqual(a_star, 2.0, places=3)
        self.assertIsInstance(a_star, float)


class TestBFGS(unittest.TestCase):
    def test_simple_quadratic(self):
        # f(x) = 0.5 x^T A x - b^T x with A SPD → min at A^{-1} b
        A = np.array([[4.0, 1.0], [1.0, 3.0]])
        b = np.array([1.0, 2.0])
        x_star = np.linalg.solve(A, b)

        def grad(x):
            x = np.asarray(x, dtype=float).ravel()
            return A @ x - b

        x0 = np.zeros(2)
        H0 = np.eye(2)
        path = line_search_BFGS(grad, x0, H0, delta=1e-3, epsilon=1e-6)
        self.assertIsInstance(path, list)
        self.assertGreaterEqual(len(path), 2)
        self.assertEqual(path[0].ndim, 1)
        np.testing.assert_allclose(path[0], x0)
        np.testing.assert_allclose(path[-1], x_star, rtol=1e-4, atol=1e-4)
        self.assertLessEqual(float(np.linalg.norm(grad(path[-1]))), 1e-6)


class TestTrainTestSplit(unittest.TestCase):
    def test_sizes_and_partition(self):
        X, Y, _ = _make_synth(m=50, p=2, d=2, seed=2)
        beta = 0.7
        Xtr, Ytr, Xte, Yte = train_test_split(X, Y, beta, seed=99)
        m_train = int(np.round(beta * 50))
        self.assertEqual(Xtr.shape[0], m_train)
        self.assertEqual(Ytr.shape[0], m_train)
        self.assertEqual(Xte.shape[0], 50 - m_train)
        self.assertEqual(Yte.shape[0], 50 - m_train)
        self.assertEqual(Xtr.shape[1], X.shape[1])
        self.assertEqual(Ytr.shape[1], Y.shape[1])
        # Deterministic for fixed seed
        Xtr2, _, Xte2, _ = train_test_split(X, Y, beta, seed=99)
        np.testing.assert_array_equal(Xtr, Xtr2)
        np.testing.assert_array_equal(Xte, Xte2)
        # Different seed → different train set (with high probability)
        Xtr3, _, _, _ = train_test_split(X, Y, beta, seed=100)
        self.assertFalse(np.array_equal(Xtr, Xtr3))


class TestMlogit(unittest.TestCase):
    def test_fit_improves_and_accuracy_range(self):
        X, Y, _ = _make_synth(m=60, p=3, d=3, seed=7)
        n_params = (Y.shape[1] - 1) * (X.shape[1] + 1)
        theta0 = np.zeros(n_params)
        acc0 = mlogit_accuracy(theta0, X, Y)
        theta = mlogit(X, Y)
        self.assertEqual(theta.ndim, 1)
        self.assertEqual(theta.shape, (n_params,))
        acc = mlogit_accuracy(theta, X, Y)
        self.assertIsInstance(acc, float)
        self.assertGreaterEqual(acc, 0.0)
        self.assertLessEqual(acc, 1.0)
        # Fitted model should beat (or match) zero init on this synthetic set
        self.assertGreaterEqual(acc, acc0 - 1e-12)
        # With signal in the data, expect better than chance (~1/3) by a bit
        self.assertGreater(acc, 0.4)

    def test_split_mlogit_accuracies(self):
        X, Y, _ = _make_synth(m=80, p=3, d=3, seed=11)
        inn, out = split_mlogit_accuracies(X, Y)
        for a in (inn, out):
            self.assertIsInstance(a, float)
            self.assertGreaterEqual(a, 0.0)
            self.assertLessEqual(a, 1.0)
        # In-sample usually at least as good as out-of-sample (not guaranteed, but soft check)
        self.assertGreater(inn, 0.3)
        self.assertGreater(out, 0.2)


class TestSampleDigitsData(unittest.TestCase):
    def test_sample_digits_smoke(self):
        """Smoke-test load_data / image_data / accuracy on bundled sample_digits.csv."""
        path = os.path.join(os.path.dirname(__file__), "sample_digits.csv")
        # Optional override for a larger external file if present
        override = os.environ.get("NLO_A2_DATA", "")
        if override and os.path.isfile(override):
            path = override
        self.assertTrue(os.path.isfile(path), f"missing sample data: {path}")

        X, Y = load_data(path)
        self.assertEqual(X.ndim, 2)
        self.assertEqual(Y.ndim, 2)
        self.assertEqual(X.shape[0], Y.shape[0])
        self.assertAlmostEqual(float(X.min()), 0.0, places=5)
        self.assertAlmostEqual(float(X.max()), 1.0, places=5)
        self.assertTrue(np.allclose(Y.sum(axis=1), 1.0))
        # Bundled sample: 40 rows, 8x8 pixels, classes 0–9
        if os.path.basename(path) == "sample_digits.csv":
            self.assertEqual(X.shape, (40, 64))
            self.assertEqual(Y.shape, (40, 10))

        p = X.shape[1]
        side = int(np.sqrt(p))
        self.assertEqual(side * side, p)
        img = image_data(X, 0)
        self.assertEqual(img.ndim, 2)
        self.assertEqual(img.shape, (side, side))
        self.assertGreaterEqual(float(img.min()), 0.0)
        self.assertLessEqual(float(img.max()), 1.0)

        n_params = (Y.shape[1] - 1) * (p + 1)
        n = min(200, X.shape[0])
        acc = mlogit_accuracy(np.zeros(n_params), X[:n], Y[:n])
        self.assertIsInstance(acc, float)
        self.assertGreaterEqual(acc, 0.0)
        self.assertLessEqual(acc, 1.0)


if __name__ == "__main__":
    unittest.main()
