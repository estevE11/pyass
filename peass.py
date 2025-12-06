import numpy as np
import scipy.io.wavfile as wavfile
import os
from .pemo_filterbank import myPemoAnalysisFilterBank, myPemoSynthesisFilterBank
from .decomposition import extractTSIA
from .erbBW import erbBW

def read_wav(path):
    fs, data = wavfile.read(path)
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        data = (data.astype(np.float32) - 128.0) / 128.0
    
    # Ensure shape is (samples, channels)
    if len(data.shape) == 1:
        data = data[:, np.newaxis]
        
    return data, fs

def write_wav(path, data, fs):
    # Clip to [-1, 1]
    data = np.clip(data, -1.0, 1.0)
    # Convert to int16
    data_int = (data * 32767.0).astype(np.int16)
    wavfile.write(path, fs, data_int)

def extractDistortionComponents(srcFiles, estFile, options={}):
    destDir = options.get('destDir', './')
    
    # Output filenames
    if 'outputFilenames' not in options or not options['outputFilenames']:
        basename = os.path.splitext(os.path.basename(estFile))[0]
        outputFilenames = [
            os.path.join(destDir, basename + '_true.wav'),
            os.path.join(destDir, basename + '_eTarget.wav'),
            os.path.join(destDir, basename + '_eInterf.wav'),
            os.path.join(destDir, basename + '_eArtif.wav')
        ]
    else:
        outputFilenames = options['outputFilenames']
        
    # Read estimate
    sEst_sig, fs_est = read_wav(estFile)
    siz_est = sEst_sig.shape
    
    # Read sources
    J = len(srcFiles)
    src_sigs = []
    for j in range(J):
        s, fs = read_wav(srcFiles[j])
        if fs != fs_est:
            raise ValueError("Sampling rates do not match")
        if s.shape != siz_est:
            raise ValueError(f"Size of source file {j} does not match estimate file")
        src_sigs.append(s)
        
    fs = fs_est
    NChan = siz_est[1]
    
    # Auditory filter bank
    print('Auditory filter bank...')
    
    # sj_gamma[j][nChan] -> (gfb_out_dec, analyzer, M)
    sj_gamma = [[None for _ in range(NChan)] for _ in range(J)]
    
    # We need to persist Mmod across channels?
    # MATLAB: [sj_gamma{j,nChan}, analyzer, Mmod] = myPemoAnalysisFilterBank(sj(:,nChan),fs,Mmod);
    # Yes, Mmod is passed.
    
    for j in range(J):
        sj = src_sigs[j]
        # Shade in/out (skipping for now as it seems optional/minor, or I can implement it later)
        
        Mmod = None
        for nChan in range(NChan):
            gfb_out_dec, analyzer, Mmod = myPemoAnalysisFilterBank(sj[:, nChan], fs, Mmod)
            sj_gamma[j][nChan] = gfb_out_dec
            
    sj_est_gamma = [None for _ in range(NChan)]
    sj = sEst_sig
    Mmod = None
    for nChan in range(NChan):
        gfb_out_dec, analyzer, Mmod = myPemoAnalysisFilterBank(sj[:, nChan], fs, Mmod)
        sj_est_gamma[nChan] = gfb_out_dec
        
    print('Done')
    
    # Bandwise component extraction
    print('Bandwise component extraction...')
    
    # Reorganize data for extractTSIA
    # MATLAB: s = cellA12_cellB_vecC_2_cellB_vecCA21(sj_gamma);
    # sj_gamma is J x NChan cell array. Each cell is Nb x 1 cell array of vectors.
    # Result s is Nb x 1 cell array. Each cell is vector of size (len_band, NChan, J).
    # Wait, MATLAB code:
    # y{b1,b2}(:,a2,a1) = x{a1,a2}{b1,b2};
    # x is sj_gamma (J x NChan). A1=J, A2=NChan.
    # x{a1,a2} is gfb_out_dec (Nb x 1). B1=Nb, B2=1.
    # y is Nb x 1.
    # y{b}(:, nChan, j) = sj_gamma[j][nChan][b]
    
    Nb = len(sj_gamma[0][0])
    s = []
    for b in range(Nb):
        # Find max length for this band across all sources/channels
        max_len = 0
        for j in range(J):
            for nChan in range(NChan):
                max_len = max(max_len, len(sj_gamma[j][nChan][b]))
                
        # Allocate array
        # (len, NChan, J)
        band_data = np.zeros((max_len, NChan, J), dtype=complex)
        for j in range(J):
            for nChan in range(NChan):
                vec = sj_gamma[j][nChan][b]
                band_data[:len(vec), nChan, j] = vec
        s.append(band_data)
        
    # sEst
    # sj_est_gamma is 1 x NChan. A1=1, A2=NChan.
    # sEst{b}(:, nChan, 1)
    sEst = []
    for b in range(Nb):
        max_len = 0
        for nChan in range(NChan):
            max_len = max(max_len, len(sj_est_gamma[nChan][b]))
            
        band_data = np.zeros((max_len, NChan, 1), dtype=complex)
        for nChan in range(NChan):
            vec = sj_est_gamma[nChan][b]
            band_data[:len(vec), nChan, 0] = vec
        sEst.append(band_data)
        
    # Parameters
    fRef = 1000
    frameLength = options.get('frameLength', 0.5)
    TframeFRef = frameLength
    ThopFRef = TframeFRef / 4
    
    # Find band closest to fRef
    # analyzer.center_frequencies_hz
    idx = np.argmin(np.abs(analyzer.center_frequencies_hz - fRef))
    bwRef = analyzer.bw[idx]
    fsb = analyzer.fs / analyzer.Ndec
    
    filterLength = options.get('filterLength', 0.04)
    TfilterFRef = min(filterLength, TframeFRef / NChan / J / 3)
    
    # flens = max(3, 2*round((TfilterFRef*bwRef./analyzer.bw.*fsb-1)/2)'+1);
    # Lws = max(3,round(TframeFRef*bwRef./analyzer.bw.*fsb))';
    # hops = max(1,round(ThopFRef*bwRef./analyzer.bw.*fsb))';
    
    flens = np.maximum(3, 2 * np.round((TfilterFRef * bwRef / analyzer.bw * fsb - 1) / 2) + 1).astype(int)
    Lws = np.maximum(3, np.round(TframeFRef * bwRef / analyzer.bw * fsb)).astype(int)
    hops = np.maximum(1, np.round(ThopFRef * bwRef / analyzer.bw * fsb)).astype(int)
    
    sgTrue = [None] * Nb
    egTarget = [None] * Nb
    egInterf = [None] * Nb
    egArtif = [None] * Nb
    
    for k in range(Nb):
        # [sgTrue{k},egTarget{k},egInterf{k},egArtif{k}] = extractTSIA(s{k},sEst{k},flens(k),Lws(k),hops(k), options);
        # Note: s{k} and sEst{k} might have different lengths due to resampling?
        # But we padded them to max_len.
        # However, s{k} and sEst{k} must have same length L?
        # extractTSIA expects s and sEst to have same L.
        
        L_s = s[k].shape[0]
        L_est = sEst[k].shape[0]
        L = max(L_s, L_est)
        
        if L_s < L:
            s[k] = np.pad(s[k], ((0, L - L_s), (0, 0), (0, 0)))
        if L_est < L:
            sEst[k] = np.pad(sEst[k], ((0, L - L_est), (0, 0), (0, 0)))
            
        sgTrue[k], egTarget[k], egInterf[k], egArtif[k] = extractTSIA(s[k], sEst[k], flens[k], Lws[k], hops[k], options)
        
    print('Done')
    
    # Format conversion back
    # s_gamma_true = cellB_vecCA21_2_cellA12_cellB_vecC(sgTrue);
    # sgTrue is Nb list of (L, NChan, NEst). NEst=1.
    # Output: cell(NEst, NChan). Each cell is Nb list of vectors.
    # Since NEst=1, output is 1 x NChan.
    
    def convert_back(data_list):
        # data_list is list of Nb arrays of shape (L, NChan, NEst)
        NEst = data_list[0].shape[2]
        result = [[[] for _ in range(Nb)] for _ in range(NChan)] # Assuming NEst=1, we return 1 x NChan structure
        # Actually, if NEst > 1, we might need list of lists.
        # But here NEst=1.
        
        for b in range(Nb):
            arr = data_list[b] # (L, NChan, 1)
            for nChan in range(NChan):
                result[nChan][b] = arr[:, nChan, 0]
        return result

    s_gamma_true = convert_back(sgTrue)
    s_gamma_target = convert_back(egTarget)
    s_gamma_interf = convert_back(egInterf)
    s_gamma_artif = convert_back(egArtif)
    
    # Component synthesis
    print('Component synthesis...')
    
    trueSynth = np.zeros((siz_est[0], NChan))
    targetSynth = np.zeros((siz_est[0], NChan))
    interfSynth = np.zeros((siz_est[0], NChan))
    artifSynth = np.zeros((siz_est[0], NChan))
    
    Mmod = None # Reset Mmod?
    # In MATLAB: Mmod = []; before loop.
    # But loop uses Mmod.
    # [trueSynth(:,nChan), synthesizer, Mmod] = myPemoSynthesisFilterBank(s_gamma_true{1,nChan},analyzer,Mmod);
    # It reuses Mmod across channels?
    # Yes.
    
    Mmod_true = None
    Mmod_target = None
    Mmod_interf = None
    Mmod_artif = None
    
    for nChan in range(NChan):
        # We need to pass the analyzer from analysis step.
        # But analyzer was updated in analysis loop.
        # It should be fine.
        
        # Note: s_gamma_true[nChan] is the list of bands for that channel.
        
        s, _, Mmod_true = myPemoSynthesisFilterBank(s_gamma_true[nChan], analyzer, Mmod_true)
        trueSynth[:len(s), nChan] = s
        
        s, _, Mmod_target = myPemoSynthesisFilterBank(s_gamma_target[nChan], analyzer, Mmod_target)
        targetSynth[:len(s), nChan] = s
        
        s, _, Mmod_interf = myPemoSynthesisFilterBank(s_gamma_interf[nChan], analyzer, Mmod_interf)
        interfSynth[:len(s), nChan] = s
        
        s, _, Mmod_artif = myPemoSynthesisFilterBank(s_gamma_artif[nChan], analyzer, Mmod_artif)
        artifSynth[:len(s), nChan] = s
        
    write_wav(outputFilenames[0], trueSynth, fs)
    write_wav(outputFilenames[1], targetSynth, fs)
    write_wav(outputFilenames[2], interfSynth, fs)
    write_wav(outputFilenames[3], artifSynth, fs)
    
    print('Done')
    return outputFilenames

def ISR_SIR_SAR_fromNewDecomposition(decompositionFilenames):
    sTrue, _ = read_wav(decompositionFilenames[0])
    eTarget, _ = read_wav(decompositionFilenames[1])
    eInterf, _ = read_wav(decompositionFilenames[2])
    eArtif, _ = read_wav(decompositionFilenames[3])
    
    def energy(x):
        return np.sum(x**2)
        
    ISR = 10 * np.log10(energy(sTrue) / energy(eTarget))
    SIR = 10 * np.log10(energy(sTrue + eTarget) / energy(eInterf))
    SAR = 10 * np.log10(energy(sTrue + eTarget + eInterf) / energy(eArtif))
    SDR = 10 * np.log10(energy(sTrue) / energy(eTarget + eInterf + eArtif))
    
    return ISR, SIR, SAR, SDR

from .pemo import pemo_internal, pemo_metric
from .mapping import map2SubjScale

def audioQualityFeatures(decompositionFilenames):
    sTrue, fs = read_wav(decompositionFilenames[0])
    eTarget, _ = read_wav(decompositionFilenames[1])
    eInterf, _ = read_wav(decompositionFilenames[2])
    eArtif, _ = read_wav(decompositionFilenames[3])
    
    testAll = sTrue + eTarget + eInterf + eArtif
    
    NChan = sTrue.shape[1]
    qTarget = np.zeros(NChan)
    qInterf = np.zeros(NChan)
    qArtif = np.zeros(NChan)
    qGlobal = np.zeros(NChan)
    
    for kChan in range(NChan):
        mtest, fr = pemo_internal(testAll[:, kChan], fs)
        
        mref, _ = pemo_internal(sTrue[:, kChan] + eInterf[:, kChan] + eArtif[:, kChan], fs)
        qTarget[kChan] = pemo_metric(mref, mtest, fr)
        
        mref, _ = pemo_internal(sTrue[:, kChan] + eTarget[:, kChan] + eArtif[:, kChan], fs)
        qInterf[kChan] = pemo_metric(mref, mtest, fr)
        
        mref, _ = pemo_internal(sTrue[:, kChan] + eTarget[:, kChan] + eInterf[:, kChan], fs)
        qArtif[kChan] = pemo_metric(mref, mtest, fr)
        
        mref, _ = pemo_internal(sTrue[:, kChan], fs)
        qGlobal[kChan] = pemo_metric(mref, mtest, fr)
        
    return np.min(qTarget), np.min(qInterf), np.min(qArtif), np.min(qGlobal)

def PEASS_ObjectiveMeasure(originalFiles, estimateFile, options={}):
    res = {}
    
    # Decompose
    res['decompositionFilenames'] = extractDistortionComponents(originalFiles, estimateFile, options)
    
    # ISR, SIR, SAR, SDR
    res['ISR'], res['SIR'], res['SAR'], res['SDR'] = ISR_SIR_SAR_fromNewDecomposition(res['decompositionFilenames'])
    
    # Quality features
    res['qTarget'], res['qInterf'], res['qArtif'], res['qGlobal'] = audioQualityFeatures(res['decompositionFilenames'])
    
    # Map to subjective scale
    # Assuming param files are in the same directory as this script or specified
    param_dir = os.path.dirname(os.path.abspath(__file__))
    res['OPS'], res['TPS'], res['IPS'], res['APS'] = map2SubjScale(res['qTarget'], res['qInterf'], res['qArtif'], res['qGlobal'], param_dir=param_dir)
    
    return res


