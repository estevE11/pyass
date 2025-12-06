import numpy as np
from scipy.signal import resample
from .gammatone import Gfb_Analyzer, Gfb_Synthesizer
from .erbBW import erbBW

def myPemoAnalysisFilterBank(x, fs, M=None):
    """
    Implements myPemoAnalysisFilterBank.m
    """
    MinCF = 20
    MaxCF = fs / 2
    base_freq = 1000
    filters_per_ERB = 1.0
    
    fsOrig = fs
    if fs / 2 < 1.5 * MaxCF:
        # x = resample(x, round(1.5*fs), fs);
        # scipy.signal.resample takes number of samples, not target fs directly.
        num_samples = int(round(len(x) * 1.5))
        x = resample(x, num_samples)
        fs = round(1.5 * fs)
        
    analyzer = Gfb_Analyzer(fs, MinCF, base_freq, MaxCF, filters_per_ERB)
    analyzer.fsOrig = fsOrig
    analyzer.fast = True # We don't have fast implementation but let's keep the flag
    
    gfb_out, analyzer = analyzer.process(x)
    Nb = gfb_out.shape[0]
    
    if M is None:
        # M = exp(-2*1i*pi/fs*analyzer.center_frequencies_hz(:)*(0:size(gfb_out,2)-1));
        # center_frequencies_hz is 1D array. (0:size-1) is 1D array.
        # Outer product.
        t = np.arange(gfb_out.shape[1])
        M = np.exp(-2j * np.pi / fs * analyzer.center_frequencies_hz[:, np.newaxis] * t)
        
    gfb_out = gfb_out * M
    
    # Decimate
    bw = erbBW(analyzer.center_frequencies_hz)
    alpha_dec = 2
    gfb_out_dec = []
    Ndec = np.floor(fs / bw / alpha_dec).astype(int)
    
    for k in range(Nb):
        # gfb_out_dec{k} = resample(gfb_out(k,:),1,Ndec(k));
        # resample(x, p, q) resamples by p/q. Here 1/Ndec[k].
        # So new length is len(x) / Ndec[k].
        new_len = int(np.ceil(len(gfb_out[k]) / Ndec[k]))
        # scipy.signal.resample(x, num)
        # Note: MATLAB resample applies an anti-aliasing filter.
        # scipy.signal.resample does FFT-based resampling.
        # It might be better to use decimate or resample_poly.
        # But let's stick to resample for now as it is easier to match length.
        
        # Wait, MATLAB resample(x, p, q) uses a polyphase filter implementation.
        # scipy.signal.resample uses FFT.
        # scipy.signal.resample_poly uses polyphase.
        # Let's use resample_poly(x, 1, Ndec[k])
        from scipy.signal import resample_poly
        # But resample_poly might introduce delay?
        # MATLAB resample compensates for delay.
        
        # Let's use simple slicing for now? No, that would alias.
        # Let's use resample_poly.
        
        # gfb_out_dec.append(resample_poly(gfb_out[k], 1, Ndec[k]))
        # Actually, let's use resample to match the number of samples exactly if possible.
        # But Ndec varies per band.
        
        # MATLAB: resample(seq, p, q).
        gfb_out_dec.append(resample_poly(gfb_out[k], 1, Ndec[k]))

    analyzer.Ndec = Ndec
    analyzer.fs = fs
    analyzer.bw = bw
    
    return gfb_out_dec, analyzer, M

def myPemoSynthesisFilterBank(xFB, analyzer, M=None):
    """
    Implements myPemoSynthesisFilterBank.m
    """
    Nb = len(xFB)
    fs = analyzer.sampling_frequency_hz # This was updated in Analysis to be the upsampled one
    
    # max length
    # max(cellfun('length',xFB(:)).*analyzer.Ndec(:))
    max_len = 0
    for k in range(Nb):
        max_len = max(max_len, len(xFB[k]) * analyzer.Ndec[k])
        
    gfb_out_proc = np.zeros((Nb, max_len), dtype=complex)
    
    from scipy.signal import resample_poly
    
    for k in range(Nb):
        # resample(xFB{k},analyzer.Ndec(k),1)
        upsampled = resample_poly(xFB[k], analyzer.Ndec[k], 1)
        length = min(len(upsampled), max_len)
        gfb_out_proc[k, :length] = upsampled[:length]
        
    if M is None:
        t = np.arange(gfb_out_proc.shape[1])
        M = np.exp(2j * np.pi / fs * analyzer.center_frequencies_hz[:, np.newaxis] * t)
        
    # Ensure M matches size
    if M.shape[1] < gfb_out_proc.shape[1]:
        # Extend M? Or truncate gfb_out_proc?
        # Usually they should match if calculated same way.
        # But if we passed M from analysis, it might be shorter/longer?
        # Analysis M was calculated on gfb_out which was before decimation.
        # Synthesis gfb_out_proc is after upsampling.
        # They should be roughly same size.
        length = min(M.shape[1], gfb_out_proc.shape[1])
        gfb_out_proc = gfb_out_proc[:, :length] * M[:, :length]
    else:
        gfb_out_proc = gfb_out_proc * M[:, :gfb_out_proc.shape[1]]
        
    desired_delay_in_seconds = 1.0 / fs * 1000 # 1000 samples? No, 1/fs * 1000 is 1000/fs seconds?
    # MATLAB: desired_delay_in_seconds = 1 / fs*1000;
    # If fs=44100, delay = 1000/44100 = 0.022s = 22ms.
    
    synthesizer = Gfb_Synthesizer(analyzer, desired_delay_in_seconds)
    xSynth, synthesizer = synthesizer.process(gfb_out_proc)
    
    # xSynth = resample(xSynth,analyzer.fsOrig,analyzer.fs);
    # Downsample back to original fs.
    # analyzer.fs is the upsampled one (e.g. 1.5*fsOrig).
    # So we want resample(xSynth, fsOrig, fs).
    # But resample takes number of samples.
    target_len = int(round(len(xSynth) * analyzer.fsOrig / analyzer.fs))
    xSynth = resample(xSynth, target_len)
    
    # xSynth = xSynth(round(desired_delay_in_seconds*analyzer.fsOrig+1):end);
    start_idx = int(round(desired_delay_in_seconds * analyzer.fsOrig))
    if start_idx < len(xSynth):
        xSynth = xSynth[start_idx:]
    else:
        xSynth = np.array([])
        
    return xSynth, synthesizer, M
