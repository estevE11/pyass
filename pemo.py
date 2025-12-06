import numpy as np
from scipy.signal import lfilter, resample, resample_poly
from .gammatone import Gfb_Analyzer

def pemo_internal(x, fs, modproc='lp'):
    # Scaling
    x = 10 * x
    
    # Basilar membrane filtering
    fmin = 235
    fmax = min(0.5 * fs, 14500)
    
    fsOrig = fs
    if fs < 3 * fmax:
        # x = resample(x, round(1.5*fs), fs);
        target_len = int(round(len(x) * 1.5))
        x = resample(x, target_len)
        fs = round(1.5 * fs)
        
    analyzer = Gfb_Analyzer(fs, fmin, 1000, fmax, 1.0)
    analyzer.fast = True
    
    # rx = real(Gfb_Analyzer_process(analyzer,x));
    rx, _ = analyzer.process(x)
    rx = np.real(rx)
    
    nband, nsampl = rx.shape
    
    # Envelope extraction
    # Haircell model
    # gain=exp(-pi*2000/fs);
    # rx=filter(1-gain,[1 -gain],max(rx,0),[],2);
    
    gain = np.exp(-np.pi * 2000 / fs)
    rx = np.maximum(rx, 0)
    rx = lfilter([1 - gain], [1, -gain], rx, axis=1)
    
    # Adaptation loops
    dbrange = 100.0
    thresh = 10**(-dbrange/20)
    bw = 1.0 / (np.pi * np.array([0.005, 0.05, 0.129, 0.253, 0.5]))
    
    rx = np.maximum(rx, thresh)
    
    # We need to iterate over bands and stages
    # This is slow in Python, but necessary if we don't have C extension.
    # Can we vectorize?
    # The filter is IIR, so dependent on previous samples.
    # But we can vectorize over bands.
    
    for s in range(5):
        gain_s = np.exp(-np.pi * bw[s] / fs)
        thresh_s = np.sqrt(thresh) # Wait, thresh is updated in loop?
        # MATLAB:
        # sthresh=thresh;
        # for s=1:5
        #   gain=...
        #   sthresh=sqrt(sthresh);
        #   factor=sthresh;
        #   for t=1:nsampl
        #     rx(b,t)=rx(b,t)/factor;
        #     factor=max((1-gain)*rx(b,t)+gain*factor,sthresh);
        #   end
        # end
        
        # The `sthresh` variable is local to the band loop in MATLAB.
        # But here I want to vectorize over bands.
        # `thresh` is constant.
        # `sthresh` evolves with `s`.
        
        # Let's rewrite the loop structure to match MATLAB logic but vectorized over bands.
        
        # Initialize factor for all bands
        # factor = sthresh (which is sqrt(thresh) for s=1)
        
        # But sthresh changes with s.
        # Let's restart.
        pass

    # Correct implementation of adaptation loops
    # rx is (nband, nsampl)
    
    # We can process all bands in parallel for the time loop.
    
    current_thresh = thresh
    
    for s in range(5):
        gain_s = np.exp(-np.pi * bw[s] / fs)
        current_thresh = np.sqrt(current_thresh)
        factor = np.full(nband, current_thresh)
        
        # Time loop
        # This is the bottleneck.
        # We can use numba if available, but probably not.
        # We can use lfilter?
        # factor[t] = (1-gain)*rx[t] + gain*factor[t-1]
        # This looks like a lowpass filter on rx.
        # But rx[t] is modified: rx[t] = rx[t] / factor[t-1] (before update?)
        # MATLAB:
        # rx(b,t)=rx(b,t)/factor;
        # factor=max((1-gain)*rx(b,t)+gain*factor,sthresh);
        # Note that rx(b,t) on RHS of factor update is the NEW rx(b,t).
        
        # So:
        # y[t] = x[t] / factor[t-1]
        # factor[t] = max((1-gain)*y[t] + gain*factor[t-1], sthresh)
        
        # This is non-linear IIR. Cannot use lfilter.
        # Must loop.
        
        for t in range(nsampl):
            rx[:, t] = rx[:, t] / factor
            factor = (1 - gain_s) * rx[:, t] + gain_s * factor
            factor = np.maximum(factor, current_thresh)
            
    rx = (dbrange / (1 - current_thresh)) * (rx - current_thresh)
    
    # Modulation filtering
    if modproc == 'fb':
        # Downsample to 800 Hz
        # rx=resample(rx.',800,fs).';
        target_len = int(round(nsampl * 800 / fs))
        rx = resample(rx, target_len, axis=1)
        nsampl = rx.shape[1]
        fs = 800
        
        fc = np.array([0, 5] + [10 * (5/3)**i for i in range(6)])
        bw_mod = np.array([5, 5] + [5 * (5/3)**i for i in range(6)])
    else:
        # Downsample to 100 Hz
        target_len = int(round(nsampl * 100 / fs))
        rx = resample(rx, target_len, axis=1)
        nsampl = rx.shape[1]
        fs = 100
        
        fc = np.array([0])
        bw_mod = np.array([15.92])
        
    nmod = len(fc)
    mx = np.zeros((nband, nsampl, nmod), dtype=complex)
    
    for m in range(nmod):
        gain_m = np.exp(-np.pi * bw_mod[m] / fs)
        # mx(:,:,m)=filter(1-gain,[1 -gain*exp(2i*pi*fc(m)/fs)],rx,[],2);
        b = [1 - gain_m]
        a = [1, -gain_m * np.exp(2j * np.pi * fc[m] / fs)]
        mx[:, :, m] = lfilter(b, a, rx, axis=1)
        
    # Hilbert envelope above 10 Hz
    above = fc > 10
    # mx(:,:,~above)=real(mx(:,:,~above));
    mx[:, :, ~above] = np.real(mx[:, :, ~above])
    # mx(:,:,above)=abs(mx(:,:,above));
    mx[:, :, above] = np.abs(mx[:, :, above])
    
    return np.real(mx), fs

def pemo_metric(mref, mtest, fs):
    nband, nsampl, nmod = mref.shape
    
    # Assimilation
    assim = np.abs(mtest) < np.abs(mref)
    mtest[assim] = 0.25 * mref[assim] + 0.75 * mtest[assim]
    
    # PSMt
    flen = int(min(nsampl, 0.1 * fs))
    nfram = int(np.floor(nsampl / flen))
    nsampl = nfram * flen
    
    mref = mref[:, :nsampl, :]
    mtest = mtest[:, :nsampl, :]
    
    PSMt = np.zeros(nfram)
    
    # Reshape to (nband, flen, nfram, nmod)
    # Actually we loop over t (frames).
    
    # Vectorized calculation?
    # lref: (nband * flen) vector for each mod.
    
    for t in range(nfram):
        lPSM = np.zeros(nmod)
        lNMS = np.zeros(nmod)
        
        for m in range(nmod):
            lref = mref[:, t*flen : (t+1)*flen, m].flatten()
            lref = lref - np.mean(lref)
            
            ltest = mtest[:, t*flen : (t+1)*flen, m].flatten()
            lNMS[m] = np.sum(ltest**2)
            
            ltest = ltest - np.mean(ltest)
            
            denom = np.sqrt(np.sum(lref**2) * np.sum(ltest**2))
            if denom == 0:
                lPSM[m] = 0 # Or 1? If both are zero?
            else:
                lPSM[m] = np.sum(lref * ltest) / denom
                
        if np.sum(lNMS) == 0:
            PSMt[t] = 0
        else:
            PSMt[t] = np.sum(lPSM * lNMS) / np.sum(lNMS)
            
    # Lowpass-filtered RMS
    ilen = int(1 * fs)
    # mtest=sum(sum(mtest.^2,1),3); -> Sum over band (1) and mod (3). Result (1, nsampl).
    mtest_sq = np.sum(np.sum(mtest**2, axis=0), axis=1) # (nsampl,)
    
    RMS = np.zeros(nfram)
    for t in range(nfram):
        # ltest=mtest(max(1,(t-.5)*flen-.5*ilen+1):min(nsampl,(t-.5)*flen+.5*ilen));
        # Python indices.
        # t is 0-based.
        # center = (t + 0.5) * flen (in samples)
        # start = center - 0.5 * ilen
        # end = center + 0.5 * ilen
        
        center = (t + 0.5) * flen
        start = int(max(0, center - 0.5 * ilen))
        end = int(min(nsampl, center + 0.5 * ilen))
        
        ltest = mtest_sq[start:end]
        if len(ltest) > 0:
            RMS[t] = np.mean(ltest)
            
    # Weighted percentile
    ind = np.argsort(PSMt)
    PSMt_sorted = PSMt[ind]
    RMS_sorted = RMS[ind]
    
    RMS_cumsum = np.cumsum(RMS_sorted)
    if RMS_cumsum[-1] == 0:
        return 0 # Or NaN?
        
    threshold = 0.5 * RMS_cumsum[-1]
    idx = np.where(RMS_cumsum >= threshold)[0]
    
    if len(idx) > 0:
        return PSMt_sorted[idx[0]]
    else:
        return PSMt_sorted[-1]
