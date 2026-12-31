import numpy as np

def compute_tkeo(x):
    """Compute the discrete Teager-Kaiser Energy Operator (TKEO).

    Evaluates :math:`\\Psi[x_n] = x_n^2 - x_{n-1} x_{n+1}` for interior samples,
    with endpoints set to :math:`x_n^2`.

    Parameters
    ----------
    x : array_like
        One-dimensional signal array.

    Returns
    -------
    numpy.ndarray
        Instantaneous Teager-Kaiser energy array with the same shape as ``x``.
    """
    x = np.asarray(x)
    energy = np.zeros_like(x)
    energy[0] = x[0] ** 2
    energy[1:-1] = x[1:-1] ** 2 - x[:-2] * x[2:]
    energy[-1] = x[-1] ** 2
    return energy