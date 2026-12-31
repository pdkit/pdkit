import numpy as np

def frq2mel(f_hz):
    """Convert frequency values from Hertz to the Mel scale.

    Parameters
    ----------
    f_hz : float or array_like
        Frequency value(s) in Hz.

    Returns
    -------
    numpy.ndarray
        Corresponding Mel-scale frequency value(s).
    """
    f = np.asarray(f_hz, dtype=float)
    return 2595.0 * np.log10(1.0 + f / 700.0)

def mel2frq(mel):
    """Convert frequency values from the Mel scale to Hertz.

    Parameters
    ----------
    mel : float or array_like
        Frequency value(s) in Mels.

    Returns
    -------
    numpy.ndarray
        Corresponding frequency value(s) in Hz.
    """
    m = np.asarray(mel, dtype=float)
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)