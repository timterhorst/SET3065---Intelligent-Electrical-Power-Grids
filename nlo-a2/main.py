"""NLO Assignment 2: multinomial logistic regression helpers."""

from __future__ import annotations

import math
from typing import Callable, List, Tuple

import numpy as np


def load_data(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load semicolon-separated labeled data and return affine-scaled X and one-hot Y.

    The first column holds class labels; remaining columns are features.
    Y columns are ordered by sorted unique class labels ascending.
    X is scaled so its global minimum maps to 0 and maximum to 1.
    """
    raw = np.loadtxt(path, delimiter=";", skiprows=1)
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)

    labels = raw[:, 0]
    X = np.asarray(raw[:, 1:], dtype=float)

    classes = np.sort(np.unique(labels))
    d = classes.size
    m = X.shape[0]
    Y = np.zeros((m, d), dtype=float)
    class_to_col = {c: j for j, c in enumerate(classes)}
    for i, lab in enumerate(labels):
        Y[i, class_to_col[lab]] = 1.0

    xmin = float(np.min(X))
    xmax = float(np.max(X))
    denom = xmax - xmin
    if denom == 0.0:
        X = np.zeros_like(X, dtype=float)
    else:
        X = (X - xmin) / denom

    return X, Y


def image_data(X: np.ndarray, i: int) -> np.ndarray:
    """Return observation i reshaped as a square image with black digits on white.

    After affine scaling, larger feature values are darker in the original data.
    For matplotlib's gray colormap (0=black, 1=white), the image is inverted so
    digits appear dark on a light background.
    """
    row = np.asarray(X[i], dtype=float)
    p = row.size
    side = int(math.sqrt(p))
    if side * side != p:
        raise ValueError(f"Feature dimension p={p} is not a perfect square")
    img = row.reshape(side, side)
    return 1.0 - img


def _softmax_logits(theta: np.ndarray, X: np.ndarray, d: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute linear predictors and class probabilities for the multinomial logit.

    Returns
    -------
    eta : ndarray, shape (m, d-1)
        Affine scores v_j + w_j · x_i for classes 1..d-1.
    Q : ndarray, shape (m,)
        Normalizers 1 + sum_j exp(eta_ij).
    """
    m, p = X.shape
    params = (d - 1) * (p + 1)
    theta = np.asarray(theta, dtype=float).reshape(params)

    eta = np.empty((m, d - 1), dtype=float)
    for j in range(d - 1):
        block = j * (p + 1)
        v = theta[block]
        w = theta[block + 1 : block + 1 + p]
        eta[:, j] = v + X @ w

    # Numerically stable: subtract row-wise max over {0} union eta
    # Q_i = 1 + sum exp(eta_ij) = exp(m_i) * (exp(-m_i) + sum exp(eta_ij - m_i))
    # with m_i = max(0, max_j eta_ij).
    row_max = np.maximum(0.0, np.max(eta, axis=1))
    exp_eta = np.exp(eta - row_max[:, None])
    Q = np.exp(-row_max) + np.sum(exp_eta, axis=1)
    return eta, Q


def class_probabilities(theta: np.ndarray, X: np.ndarray, d: int) -> np.ndarray:
    """Return predicted class probabilities q_ij for all observations.

    Columns 0..d-2 correspond to parameterized classes; column d-1 is the
    baseline class with probability 1/Q_i.
    """
    eta, Q = _softmax_logits(theta, X, d)
    row_max = np.maximum(0.0, np.max(eta, axis=1))
    exp_eta = np.exp(eta - row_max[:, None])
    probs = np.empty((X.shape[0], d), dtype=float)
    probs[:, : d - 1] = exp_eta / Q[:, None]
    probs[:, d - 1] = np.exp(-row_max) / Q
    return probs


def log_likelihood(theta: np.ndarray, X: np.ndarray, Y: np.ndarray) -> float:
    """Evaluate the unregularized multinomial log-likelihood F(theta)."""
    m, p = X.shape
    d = Y.shape[1]
    eta, Q = _softmax_logits(theta, X, d)
    # F = sum_i [ sum_{j<d} Y_ij * eta_ij - log Q_i ]
    # log Q_i = log(exp(-m) + sum exp(eta-m)) + m, with m = row_max
    row_max = np.maximum(0.0, np.max(eta, axis=1))
    exp_eta = np.exp(eta - row_max[:, None])
    log_Q = row_max + np.log(np.exp(-row_max) + np.sum(exp_eta, axis=1))
    F = float(np.sum(Y[:, : d - 1] * eta) - np.sum(log_Q))
    return F


def grad_llh(theta: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Return the gradient of the unregularized log-likelihood F at theta.

    The gradient is stacked in the same order as theta:
    [dv1; dw1; ...; dv_{d-1}; dw_{d-1}].
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    theta = np.asarray(theta, dtype=float).ravel()
    m, p = X.shape
    d = Y.shape[1]

    probs = class_probabilities(theta, X, d)
    residual = Y[:, : d - 1] - probs[:, : d - 1]  # (m, d-1)

    grad = np.empty((d - 1) * (p + 1), dtype=float)
    for j in range(d - 1):
        block = j * (p + 1)
        rj = residual[:, j]
        grad[block] = float(np.sum(rj))
        grad[block + 1 : block + 1 + p] = X.T @ rj

    return grad


def bisection(grad: Callable[[float], float], L: float, delta: float) -> float:
    """Minimize a univariate function whose derivative is ``grad`` via Algorithm 1.

    Starts from a lower bound L with grad(L) < 0 and expands an upper bound until
    the derivative changes sign, then bisects until the bracket width is at most
    ``delta``.
    """
    U = L + delta
    while grad(U) < 0:
        U = L + 2.0 * (U - L)

    while U - L > delta:
        M = 0.5 * (L + U)
        gM = grad(M)
        if gM < 0:
            L = M
        elif gM > 0:
            U = M
        else:
            L = M
            U = M

    return 0.5 * (L + U)


def line_search_BFGS(
    grad: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    H0: np.ndarray,
    delta: float,
    epsilon: float,
) -> List[np.ndarray]:
    """Minimize a smooth function on R^n with BFGS and bisection line search.

    Uses search direction p = -H g and chooses step length by applying
    ``bisection`` to the directional derivative along p, starting from L = 0.
    Returns the list of visited iterates including the starting point.
    """
    x = np.asarray(x0, dtype=float).ravel().copy()
    H = np.asarray(H0, dtype=float).copy()
    n = x.size
    I = np.eye(n)

    iterates: List[np.ndarray] = [x.copy()]
    g = np.asarray(grad(x), dtype=float).ravel()

    while float(np.linalg.norm(g)) > epsilon:
        p = -H @ g

        def phi_prime(alpha: float, x=x, p=p) -> float:
            g_alpha = np.asarray(grad(x + alpha * p), dtype=float).ravel()
            return float(g_alpha @ p)

        # Descent direction should satisfy phi'(0) < 0; if not, fall back to -g.
        if phi_prime(0.0) >= 0.0:
            p = -g
            H = I.copy()

            def phi_prime(alpha: float, x=x, p=p) -> float:
                g_alpha = np.asarray(grad(x + alpha * p), dtype=float).ravel()
                return float(g_alpha @ p)

        alpha = bisection(phi_prime, 0.0, delta)
        x_new = x + alpha * p
        g_new = np.asarray(grad(x_new), dtype=float).ravel()

        s = x_new - x
        y = g_new - g
        ys = float(y @ s)
        if abs(ys) > 1e-16:
            rho = 1.0 / ys
            V = I - rho * np.outer(s, y)
            H = V @ H @ (I - rho * np.outer(y, s)) + rho * np.outer(s, s)

        x = x_new
        g = g_new
        iterates.append(x.copy())

    return iterates


def mlogit(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Fit a regularized multinomial logit model and return the parameter vector.

    Maximizes F(theta) - ||theta||^2 / (2 rho) by minimizing the negated
    regularized objective with BFGS line search and the assignment hyperparameters.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    m, p = X.shape
    d = Y.shape[1]
    n_params = (d - 1) * (p + 1)

    rho = 1e-2 * m
    delta = 1e-2
    epsilon = 0.1 * math.sqrt(m * (d - 1) * (p + 1))
    x0 = np.zeros(n_params, dtype=float)
    H0 = (d / m) * np.eye(n_params)

    def obj_grad(theta: np.ndarray) -> np.ndarray:
        return -grad_llh(theta, X, Y) + theta / rho

    path = line_search_BFGS(obj_grad, x0, H0, delta, epsilon)
    return path[-1]


def mlogit_accuracy(theta: np.ndarray, X: np.ndarray, Y: np.ndarray) -> float:
    """Return the proportion of correctly classified observations in [0, 1]."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    d = Y.shape[1]
    probs = class_probabilities(theta, X, d)
    pred = np.argmax(probs, axis=1)
    true = np.argmax(Y, axis=1)
    return float(np.mean(pred == true))


def train_test_split(
    X: np.ndarray, Y: np.ndarray, beta: float, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split observations into train and test sets with fraction beta for training.

    Training indices are drawn without replacement from a Generator seeded by
    ``seed``. Test indices are the remaining rows in sorted order.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    m = X.shape[0]
    m_train = int(np.round(beta * m))
    m_train = max(0, min(m, m_train))

    rng = np.random.default_rng(seed)
    train_idx = rng.choice(m, size=m_train, replace=False)
    mask = np.ones(m, dtype=bool)
    mask[train_idx] = False
    test_idx = np.nonzero(mask)[0]

    return X[train_idx], Y[train_idx], X[test_idx], Y[test_idx]


def split_mlogit_accuracies(
    X: np.ndarray, Y: np.ndarray
) -> Tuple[float, float]:
    """Fit on a 70% train split (seed 123456) and return in-/out-of-sample accuracies."""
    Xtrain, Ytrain, Xtest, Ytest = train_test_split(X, Y, 0.7, 123456)
    theta = mlogit(Xtrain, Ytrain)
    in_sample = mlogit_accuracy(theta, Xtrain, Ytrain)
    out_of_sample = mlogit_accuracy(theta, Xtest, Ytest)
    return in_sample, out_of_sample
