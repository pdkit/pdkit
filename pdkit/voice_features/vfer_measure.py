import logging
import numpy as np
import scipy.signal
from pdkit.voice_features.tkeo import compute_tkeo

def log_bb(x):
    """Natural log with zero and negative handling, matching MATLAB log_bb function"""
    x = np.asarray(x)
    with np.errstate(divide='ignore', invalid='ignore'):
        result = np.log(x)
    
    if result.ndim == 0:
        return 0.0 if x <= 0 else result
    
    result[x <= 0] = 0
    return result

def compute_vfer_measure(data, fs, VF_close, VF_open):
    """Compute Vocal Fold Excitation Ratio (VFER) dysphonia measures.

    Segments the voice signal by glottal closure cycles, filters each cycle
    through overlapping 500 Hz FIR bandpass filters (:func:`scipy.signal.firwin`),
    and summarizes Hilbert envelope cross-correlations (:func:`scipy.signal.hilbert`),
    Teager-Kaiser energy, and squared-energy sub-band ratios.

    Parameters
    ----------
    data : array_like
        One-dimensional voice waveform.
    fs : float
        Sampling frequency in Hz.
    VF_close : array_like
        Glottal closure instant (GCI) sample indices.
    VF_open : array_like
        Glottal opening instant (GOI) sample indices.

    Returns
    -------
    numpy.ndarray
        Seven-element array ``[VFER_mean, VFER_std, VFER_entropy, VFER_SNR_TKEO, VFER_SNR_SEO, VFER_NSR_TKEO, VFER_NSR_SEO]``.
    """

    filt_order = 100
    BW = 500
    Fshift = 500
    Fmax = fs/2 - BW - 300

    Fc1 = np.arange(1, Fmax, Fshift)
    Fc2 = Fc1 + BW

    filters = []
    for f1, f2 in zip(Fc1, Fc2):
        nyquist = fs / 2
        low = f1 / nyquist
        high = f2 / nyquist
        if high >= 1.0:
            high = 0.99 
        if low >= high:
            continue
        
        numtaps = filt_order + 1
        taps = scipy.signal.firwin(numtaps, [low, high], window='hamming', pass_zero=False)
        filters.append(taps)

    logging.debug(f"Number of filters: {len(filters)}")
    logging.debug(f"Number of GCI cycles: {len(VF_close)-1}")

    NEm = []
    signal_BW_TKEO = []
    signal_BW_SEO = []

    for seg_idx in range(len(VF_close)-1):
        tseries = data[VF_close[seg_idx]:VF_close[seg_idx+1]]
        
        Dwindow = np.hanning(len(tseries))
        segment_sig = tseries * Dwindow
        
        if len(tseries) > 50:
            sig_TKEO = []
            sig_SEO = []
            sigBW = np.zeros((50, len(filters)))
            
            for ii, taps in enumerate(filters):
                # Use lfilter for FIR
                thanasis = scipy.signal.lfilter(taps, 1.0, segment_sig)
                sigBW[:, ii] = thanasis[:50]
                sig_TKEO.append(np.mean(compute_tkeo(sigBW[:, ii])))
                sig_SEO.append(np.mean(sigBW[:, ii])**2)
            
            Hilb_tr = scipy.signal.hilbert(sigBW, axis=0)
            Hilb_env = np.abs(Hilb_tr)

            max_corr = 0
            for i in range(Hilb_env.shape[1]):
                for j in range(Hilb_env.shape[1]):
                    corr = np.correlate(Hilb_env[:, i], Hilb_env[:, j], mode='full')
                    max_corr = max(max_corr, np.max(corr))
            NEm.append(max_corr)
                        
            signal_BW_TKEO.append(sig_TKEO)
            signal_BW_SEO.append(sig_SEO)

    if not NEm:
        NEm = [0]
        signal_BW_TKEO = [np.zeros(len(filters))]
        signal_BW_SEO = [np.zeros(len(filters))]

    NEm = np.array(NEm)
    signal_BW_TKEO = np.array(signal_BW_TKEO)
    signal_BW_SEO = np.array(signal_BW_SEO)
    
    VFTKEO = np.mean(signal_BW_TKEO, axis=0)
    VFSEO = np.mean(signal_BW_SEO, axis=0)
    VFlog_SEO = np.mean(log_bb(signal_BW_SEO), axis=0)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        signal_BW_TKEO2 = np.mean(np.log(signal_BW_TKEO), axis=0)
        signal_BW_TKEO2 = np.nan_to_num(signal_BW_TKEO2, neginf=-100.0)

    VFER = np.zeros(7)
    VFER[0] = np.mean(NEm)
    VFER[1] = np.std(NEm)
    VFER[2] = -np.sum(NEm * log_bb(NEm))
    
    N = len(VFTKEO)
    VFER[3] = np.sum(VFTKEO[:min(5, N)]) / np.sum(VFTKEO[min(5, N):min(10, N)])
    VFER[4] = np.sum(VFSEO[:min(5, N)]) / np.sum(VFSEO[min(5, N):min(10, N)]) 
    VFER[5] = np.sum(signal_BW_TKEO2[min(5, N):min(10, N)]) / np.sum(signal_BW_TKEO2[:min(5, N)])
    VFER[6] = np.sum(VFlog_SEO[min(5, N):min(10, N)]) / np.sum(VFlog_SEO[:min(5, N)])

    return VFER
