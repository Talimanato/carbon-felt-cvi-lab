import numpy as np


def relative_residual(lhs: np.ndarray, rhs: np.ndarray) -> float:
    """Relative L2 imbalance of the current discrete, linearized equation."""
    error = lhs - rhs
    scale = max(float(np.linalg.norm(lhs)), float(np.linalg.norm(rhs)), 1e-30)
    return float(np.linalg.norm(error)) / scale
