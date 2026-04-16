
import numpy as np

def qnlp_encode(X, qrng_seed, mask_ratio=0.9):
    """
    Quantum-inspired NLP encoder.
    - X: TF-IDF matrix (scipy sparse or numpy)
    - qrng_seed: quantum random seed
    - mask_ratio: percentage of features to keep
    """

    rng = np.random.default_rng(qrng_seed)

    # Convert to dense if needed
    X = X.toarray()

    # 1. Normalize vectors (quantum state normalization)
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    X_norm = X / norms

    # 2. QRNG-based feature masking (quantum measurement)
    mask = rng.random(X_norm.shape) < mask_ratio
    X_masked = X_norm * mask

    return X_masked
