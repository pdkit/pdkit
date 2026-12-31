from scipy.fft import rfft as _rfft, irfft as _irfft, dct as _dct, idct as _idct

def rfft(x, n):
    """Compute the one-dimensional real-input FFT along the last axis.

    Wraps :func:`scipy.fft.rfft`.

    Parameters
    ----------
    x : array_like
        Real-valued input array.
    n : int
        Transform length along the last axis.

    Returns
    -------
    numpy.ndarray
        Complex one-sided spectrum.
    """
    return _rfft(x, n=n, axis=-1)

def irfft(X, n):
    """Compute the inverse real-input FFT along the last axis.

    Wraps :func:`scipy.fft.irfft`.

    Parameters
    ----------
    X : array_like
        Complex one-sided spectrum.
    n : int
        Output real signal length along the last axis.

    Returns
    -------
    numpy.ndarray
        Reconstructed real-valued array.
    """
    return _irfft(X, n=n, axis=-1)

def rdct(y, type=2, norm="ortho"):
    """Compute the Discrete Cosine Transform along the last axis.

    Wraps :func:`scipy.fft.dct`.

    Parameters
    ----------
    y : array_like
        Input real array.
    type : int, optional
        DCT type (default: ``2``).
    norm : str or None, optional
        Normalization mode (default: ``"ortho"``).

    Returns
    -------
    numpy.ndarray
        DCT coefficients.
    """
    return _dct(y, type=type, norm=norm, axis=-1)

def irdct(c, type=2, norm="ortho"):
    """Compute the inverse Discrete Cosine Transform along the last axis.

    Wraps :func:`scipy.fft.idct`.

    Parameters
    ----------
    c : array_like
        DCT coefficient array.
    type : int, optional
        DCT type (default: ``2``).
    norm : str or None, optional
        Normalization mode (default: ``"ortho"``).

    Returns
    -------
    numpy.ndarray
        Reconstructed real array.
    """
    return _idct(c, type=type, norm=norm, axis=-1)