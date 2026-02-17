import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Activation Functions & Their Derivatives
# ─────────────────────────────────────────────────────────────────────────────

def sigmoid(z):
    """
    σ(z) = 1 / (1 + e^{-z})
    Clipped to [-100, 100] to prevent numerical overflow.
    """
    return 1.0 / (1.0 + np.exp(-np.clip(z, -100, 100)))


def sigmoid_grad(z):
    """
    dσ/dz = σ(z) · (1 − σ(z))
    Saturates toward 0 at large |z|, causing vanishing gradients in deep nets.
    """
    s = sigmoid(z)
    return s * (1.0 - s)


def relu(z):
    """ReLU(z) = max(0, z)"""
    return np.maximum(0.0, z)


def relu_grad(z):
    """
    d ReLU/dz = 1 if z > 0 else 0
    Non-saturating for positive inputs → healthier gradient flow.
    """
    return (z > 0).astype(float)


def softmax(z):
    """
    softmax(z)_k = exp(z_k) / Σ_j exp(z_j)
    Numerically stable: subtract row-max before exp.
    Input shape: (N, C); Output shape: (N, C)
    """
    z_shifted = z - z.max(axis=1, keepdims=True)
    e = np.exp(z_shifted)
    return e / e.sum(axis=1, keepdims=True)


# ─────────────────────────────────────────────────────────────────────────────
# Weight Initialisation
# ─────────────────────────────────────────────────────────────────────────────

def init_weights(n_in, H1, H2, n_out, seed=42):
    """
    He (Kaiming) initialisation: W ~ N(0, sqrt(2/fan_in))
    Works well for both Sigmoid and ReLU activations.

    Returns
    -------
    W1:(n_in,H1), b1:(1,H1), W2:(H1,H2), b2:(1,H2), W3:(H2,n_out), b3:(1,n_out)
    """
    rng = np.random.default_rng(seed)
    W1 = rng.standard_normal((n_in, H1))   * np.sqrt(2.0 / n_in)
    b1 = np.zeros((1, H1))
    W2 = rng.standard_normal((H1, H2))     * np.sqrt(2.0 / H1)
    b2 = np.zeros((1, H2))
    W3 = rng.standard_normal((H2, n_out))  * np.sqrt(2.0 / H2)
    b3 = np.zeros((1, n_out))
    return W1, b1, W2, b2, W3, b3


# ─────────────────────────────────────────────────────────────────────────────
# Forward Propagation
# ─────────────────────────────────────────────────────────────────────────────

def forward(X, W1, b1, W2, b2, W3, b3, act):
    """
    Two-hidden-layer feedforward network forward pass.

    Forward equations
    -----------------
        Z1   = X W1 + b1          pre-activation, layer 1
        A1   = act(Z1)            hidden layer 1 output
        Z2   = A1 W2 + b2         pre-activation, layer 2
        A2   = act(Z2)            hidden layer 2 output
        Z3   = A2 W3 + b3         output logits
        Yhat = softmax(Z3)        predicted class probabilities

    Parameters
    ----------
    X    : (N, d)
    W1   : (d, H1),   b1 : (1, H1)
    W2   : (H1, H2),  b2 : (1, H2)
    W3   : (H2, C),   b3 : (1, C)
    act  : callable – element-wise activation function

    Returns
    -------
    Z1, A1, Z2, A2, Z3, Yhat
    """
    Z1   = X  @ W1 + b1;   A1   = act(Z1)
    Z2   = A1 @ W2 + b2;   A2   = act(Z2)
    Z3   = A2 @ W3 + b3;   Yhat = softmax(Z3)
    return Z1, A1, Z2, A2, Z3, Yhat


# ─────────────────────────────────────────────────────────────────────────────
# Loss Function
# ─────────────────────────────────────────────────────────────────────────────

def cross_entropy(Yhat, Y):
    """
    Categorical cross-entropy: L = -1/N Σ_i Σ_k Y_ik log(Yhat_ik)

    Parameters
    ----------
    Yhat : (N, C) – predicted probabilities
    Y    : (N, C) – one-hot ground-truth labels

    Returns  scalar loss value.
    """
    return -np.mean(np.sum(Y * np.log(Yhat + 1e-15), axis=1))


# ─────────────────────────────────────────────────────────────────────────────
# Backpropagation
# ─────────────────────────────────────────────────────────────────────────────

def backward(X, Y, Z1, A1, Z2, A2, Z3, Yhat, W2, W3, act_grad):
    """
    Standard backpropagation for the two-hidden-layer network.

    Gradient derivations (chain rule, notation from lecture notes)
    ----------------------------------------------------------------
    m = batch size

    Output layer (softmax + cross-entropy, combined δ):
        delta3   = dL/dZ3  = (Yhat - Y) / m        shape (N, C)
        dL/dW3   = A2^T @ delta3                    shape (H2, C)
        dL/db3   = sum_rows(delta3)                 shape (1,  C)

    Hidden layer 2:
        dL/dA2   = delta3 @ W3^T                    shape (N, H2)
        delta2   = dL/dZ2 = dL/dA2 * g'(Z2)         shape (N, H2)
        dL/dW2   = A1^T @ delta2                    shape (H1, H2)
        dL/db2   = sum_rows(delta2)                 shape (1,  H2)

    Hidden layer 1:
        dL/dA1   = delta2 @ W2^T                    shape (N, H1)
        delta1   = dL/dZ1 = dL/dA1 * g'(Z1)         shape (N, H1)
        dL/dW1   = X^T @ delta1                     shape (d,  H1)
        dL/db1   = sum_rows(delta1)                 shape (1,  H1)

    Returns
    -------
    grads         : (dW1, db1, dW2, db2, dW3, db3)
    gW1_mag       : mean |dW1|  – used for gradient magnitude analysis
    gW2_mag       : mean |dW2|
    """
    m = X.shape[0]

    # ── Output layer ────────────────────────────────────────────────────────
    delta3 = (Yhat - Y) / m
    dW3    = A2.T @ delta3
    db3    = delta3.sum(axis=0, keepdims=True)

    # ── Hidden layer 2 ───────────────────────────────────────────────────────
    dA2    = delta3 @ W3.T
    delta2 = dA2 * act_grad(Z2)
    dW2    = A1.T @ delta2
    db2    = delta2.sum(axis=0, keepdims=True)

    # ── Hidden layer 1 ───────────────────────────────────────────────────────
    dA1    = delta2 @ W2.T
    delta1 = dA1 * act_grad(Z1)
    dW1    = X.T @ delta1
    db1    = delta1.sum(axis=0, keepdims=True)

    grads = (dW1, db1, dW2, db2, dW3, db3)
    return grads, np.mean(np.abs(dW1)), np.mean(np.abs(dW2))


# ─────────────────────────────────────────────────────────────────────────────
# Input Gradient (∂L/∂x) — used in Part C
# ─────────────────────────────────────────────────────────────────────────────

def input_gradient(X, Y_oh, params, act, act_grad):
    """
    Compute ∂L/∂x by extending backprop one step past layer 1.

    After obtaining delta1 in backward(), we continue:
        dL/dX = delta1 @ W1^T        shape (N, d)

    This is the foundation of gradient-based feature attribution (Aggarwal 2.8).
    E[|dL/dxi|] across all samples gives a scalar importance score per feature.

    Returns
    -------
    dX : (N, d)  – per-sample input gradients
    """
    W1, b1, W2, b2, W3, b3 = params
    Z1 = X @ W1 + b1;   A1 = act(Z1)
    Z2 = A1 @ W2 + b2;  A2 = act(Z2)
    Z3 = A2 @ W3 + b3;  Yhat = softmax(Z3)

    m      = X.shape[0]
    delta3 = (Yhat - Y_oh) / m
    dA2    = delta3 @ W3.T;   delta2 = dA2 * act_grad(Z2)
    dA1    = delta2 @ W2.T;   delta1 = dA1 * act_grad(Z1)
    dX     = delta1 @ W1.T   # ∂L/∂x
    return dX


# ─────────────────────────────────────────────────────────────────────────────
# Misc helpers
# ─────────────────────────────────────────────────────────────────────────────

def one_hot(y, C):
    """Convert integer label vector to one-hot matrix. Shape: (N, C)."""
    Y = np.zeros((len(y), C))
    Y[np.arange(len(y)), y] = 1
    return Y


def accuracy(X, y, params, act):
    """Classification accuracy for a given dataset split."""
    W1, b1, W2, b2, W3, b3 = params
    _, _, _, _, _, Yhat = forward(X, W1, b1, W2, b2, W3, b3, act)
    return (Yhat.argmax(axis=1) == y).mean()


def section(title):
    bar = "═" * 62
    print(f"\n╔{bar}╗")
    print(f"║  {title:<60s}║")
    print(f"╚{bar}╝")
