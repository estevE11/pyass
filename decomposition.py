import numpy as np
from scipy.linalg import toeplitz, cholesky, solve, pinv
from scipy.signal import get_window

def LSDecompose(se, s, flen2, wa):
    """
    Weighted least-squares projection.
    """
    flen = 2 * flen2 + 1
    J = s.shape[1]
    
    # S = zeros(size(se,1),J*flen);
    # for j=1:J
    #    S(:,(j-1)*flen+1:j*flen) = toeplitzC(s(flen:end,j),s(flen:-1:1,j));
    # end
    
    # MATLAB toeplitz(c, r)
    # c is first column, r is first row.
    # s(flen:end, j) is the first column.
    # s(flen:-1:1, j) is the first row.
    
    S_blocks = []
    for j in range(J):
        col = s[flen-1:, j] # Python 0-indexed, so flen-1 is the flen-th element
        row = s[flen-1::-1, j] # flen-1 down to 0
        
        # In MATLAB toeplitz(c, r), if c[0] != r[0], c[0] is used.
        # Here col[0] = s[flen-1], row[0] = s[flen-1]. They match.
        
        # However, scipy.linalg.toeplitz(c, r) constructs a matrix where
        # c is the first column and r is the first row.
        # The size will be len(c) x len(r).
        # len(col) = len(s) - flen + 1.
        # len(row) = flen.
        # So size is (len(s)-flen+1) x flen.
        # Wait, MATLAB code: S is size(se,1) x (J*flen).
        # se size?
        # In LSDecompose_tv:
        # sew = se(wBegin:wEnd,:); -> Lw x nchanEst
        # sw has zeros padded.
        # s in LSDecompose_tv has size Lw + flen - 1.
        # So len(col) = (Lw + flen - 1) - flen + 1 = Lw.
        # So S block is Lw x flen.
        # se is Lw x nchanEst.
        # So dimensions match.
        
        T = toeplitz(col, row)
        S_blocks.append(T)
        
    S = np.hstack(S_blocks)
    
    # Weighted
    # Sw = diag(wa)*S;
    # se = diag(wa)*se;
    # wa is vector of length Lw.
    # Broadcasting: wa[:, None] * S
    
    Sw = wa[:, np.newaxis] * S
    se_w = wa[:, np.newaxis] * se
    
    # Least squares
    gramSw = np.dot(Sw.T, Sw)
    
    lambda_reg = 10**-15
    reg = lambda_reg * np.eye(gramSw.shape[0])
    
    try:
        # [R testCond] = chol(gramSw+lambda*eye(size(gramSw)));
        # if testCond ...
        # scipy.linalg.cholesky raises LinAlgError if not positive definite
        R = cholesky(gramSw + reg, lower=False) # MATLAB chol returns upper triangular by default
        # y = R\(R'\Sw'*se);
        # R' * x = Sw' * se -> solve for x
        # R * y = x -> solve for y
        
        rhs = np.dot(Sw.T, se_w)
        x = solve(R.T, rhs)
        y = solve(R, x)
        
    except np.linalg.LinAlgError:
        # use pseudo-inverse
        y = np.dot(pinv(Sw), se_w)
        
    # proj = zeros([size(se), size(s,2)]); % length x channels x sources
    proj = np.zeros((se.shape[0], se.shape[1], J), dtype=complex)
    
    # Wa = diag(wa);
    # proj(:,:,j) = Wa*S(:,(j-1)*flen+(1:flen))*y((j-1)*flen+(1:flen),:);
    
    for j in range(J):
        S_j = S[:, j*flen : (j+1)*flen]
        y_j = y[j*flen : (j+1)*flen, :]
        
        # S_j * y_j -> (Lw x flen) * (flen x nchanEst) -> Lw x nchanEst
        term = np.dot(S_j, y_j)
        proj[:, :, j] = wa[:, np.newaxis] * term
        
    return proj

def LSDecompose_tv(se, s, flen, Lw, hop):
    """
    Time-varying least-squares decomposition.
    """
    flen2 = (flen - 1) // 2
    if flen2 != (flen - 1) / 2:
        raise ValueError('Not an odd order')
        
    # Padding
    # s (end+1:end+flen-1+Lw-1,:) = 0;
    # se(end+1:end+flen-1+Lw-1,:) = 0;
    pad_len = flen - 1 + Lw - 1
    s = np.pad(s, ((0, pad_len), (0, 0)), 'constant')
    se = np.pad(se, ((0, pad_len), (0, 0)), 'constant')
    
    nsampl, nsrc = s.shape
    nchanEst = se.shape[1]
    
    # Windows
    # fahandle = @hann;
    # wa = sqrt(flipud(window(fahandle,Lw,'periodic')));
    # MATLAB hann(L,'periodic') is equivalent to scipy.signal.get_window('hann', L+1)[:-1]?
    # Or 'hann' in scipy is symmetric by default.
    # 'periodic' means it's DFT-even.
    # scipy.signal.windows.hann(M, sym=False) gives periodic window.
    
    wa = np.sqrt(np.flipud(get_window('hann', Lw, fftbins=True)))
    ws = np.sqrt(np.flipud(get_window('hann', Lw, fftbins=True)))
    
    # WS = zeros(Lw,nchanEst,nsrc);
    # for chan = 1:nchanEst
    #     for j=1:nsrc
    #         WS(:,chan,j) = ws;
    #     end
    # end
    # Broadcasting will handle this.
    
    wBegin = 0 # Python 0-indexed
    wEnd = wBegin + Lw # Exclusive end
    
    sproj = np.zeros((nsampl, nchanEst, nsrc), dtype=complex)
    wAccum = np.zeros((nsampl, 1))
    
    Ns = s.shape[1]
    Ls = s.shape[0] # This is the padded length
    
    # while wEnd-Lw/2<=size(sproj,1)-Lw+1
    # MATLAB: wEnd is inclusive index.
    # Python: wEnd is exclusive index.
    # MATLAB: wBegin=1, wEnd=Lw.
    # Python: wBegin=0, wEnd=Lw.
    # Condition: wEnd - Lw/2 <= size(sproj,1) - Lw + 1
    # Python equivalent: wEnd - 1 - Lw/2 <= nsampl - Lw
    
    while wEnd - 1 - Lw/2 <= nsampl - Lw:
        sew = se[wBegin:wEnd, :]
        
        # sw construction
        # sw = [zeros(max(0,flen2-wBegin+1),Ns);...
        #       s(max(1,wBegin-flen2):min(end,wEnd+flen2),:);...
        #       zeros(max(0,wEnd+flen2-Ls),Ns)];
        
        # Python indices:
        # wBegin is 0-based.
        # MATLAB wBegin=1 corresponds to Python wBegin=0.
        # flen2 - wBegin + 1 (MATLAB) -> flen2 - (wBegin+1) + 1 = flen2 - wBegin.
        # If flen2 > wBegin, we need padding at start.
        
        pad_pre = max(0, flen2 - wBegin)
        
        # s indices:
        # max(1, wBegin - flen2) (MATLAB) -> max(0, wBegin - flen2) (Python)
        # min(end, wEnd + flen2) (MATLAB) -> min(Ls, wEnd + flen2) (Python)
        
        idx_start = max(0, wBegin - flen2)
        idx_end = min(Ls, wEnd + flen2)
        
        s_part = s[idx_start:idx_end, :]
        
        pad_post = max(0, (wEnd + flen2) - Ls)
        
        sw = np.vstack([np.zeros((pad_pre, Ns)), s_part, np.zeros((pad_post, Ns))])
        
        sprojw = LSDecompose(sew, sw, flen2, wa)
        
        # overlap add
        # sproj(wBegin:wEnd,:,:) = sproj(wBegin:wEnd,:,:) + sprojw(1:Lw,:,:).*WS;
        # WS is just ws broadcasted.
        
        sproj[wBegin:wEnd, :, :] += sprojw * ws[:, np.newaxis, np.newaxis]
        
        wAccum[wBegin:wEnd, 0] += ws * wa
        
        wBegin += hop
        wEnd += hop
        
    # Normalize
    I = wAccum != 0
    # wAccum is (nsampl, 1). I is boolean mask.
    # sproj is (nsampl, nchanEst, nsrc).
    
    # We can just divide where wAccum != 0.
    for j in range(nsrc):
        for c in range(nchanEst):
             sproj[I[:,0], c, j] /= wAccum[I[:,0], 0]
             
    # sproj = sproj(1:end-Lw+1,:,:);
    sproj = sproj[:-Lw+1, :, :]
    
    return sproj

def extractTSIA(s, sEst, flen, Lw, hop, options):
    """
    Decompose each multichannel estimate sEst into TSIA using original sources s.
    """
    L, NChan, NSources = s.shape
    NEst = sEst.shape[2]
    
    # s = reshape(s,[L,NSources*NChan]);
    # sEst = reshape(sEst,[L,NEst*NChan]);
    # MATLAB reshape is column-major.
    # s is (L, NChan, NSources).
    # reshape to (L, NSources*NChan).
    # In MATLAB, the first dimension is L. The second is NChan. The third is NSources.
    # It stacks columns. So it iterates NChan first, then NSources.
    # So it becomes [s(:,1,1), s(:,2,1), ..., s(:,1,2), ...]
    
    s_reshaped = s.reshape(L, NSources * NChan, order='F')
    sEst_reshaped = sEst.reshape(L, NEst * NChan, order='F')
    
    # Projection on all sources/channels
    yProjAll_ = LSDecompose_tv(sEst_reshaped, s_reshaped, flen, Lw, hop)
    
    # merge projections on channels and remove last samples (filter length)
    # yProjAll = zeros([L,NChan,NSources]);
    # for nSource = 1:NSources
    #     yProjAll(:,:,nSource) = sum(yProjAll_(1:end-flen+1,:,(nSource-1)*NChan+(1:NChan)),3);
    # end
    
    # yProjAll_ is (L_out, NEst*NChan, NSources*NChan).
    # Wait, LSDecompose_tv returns (nsampl, nchanEst, nsrc).
    # Here nchanEst = NEst*NChan. nsrc = NSources*NChan.
    # So yProjAll_ is (L_out, NEst*NChan, NSources*NChan).
    
    # But wait, LSDecompose_tv takes s which has NSources*NChan columns.
    # So nsrc in LSDecompose_tv is NSources*NChan.
    # So output is (L_out, NEst*NChan, NSources*NChan).
    
    # The MATLAB code says:
    # yProjAll(:,:,nSource) = sum(yProjAll_(1:end-flen+1,:,(nSource-1)*NChan+(1:NChan)),3);
    # It sums over the 3rd dimension (sources).
    # But yProjAll_ is 3D.
    # The 2nd dimension is estimate channels.
    # The 3rd dimension is source channels.
    # We want to sum over the channels of each source to get the contribution of that source.
    # But wait, `yProjAll` in MATLAB is initialized as (L, NChan, NSources).
    # But `yProjAll_` 2nd dim is NEst*NChan.
    # The assignment `yProjAll(:,:,nSource) = ...` implies we are assigning to all channels of yProjAll?
    # But the RHS has size (L_out, NEst*NChan).
    # If NEst=1, then it matches NChan.
    # If NEst > 1, then yProjAll should probably be (L, NEst*NChan, NSources)?
    # Let's check `extractTSIA.m` again.
    # yProjAll = zeros([L,NChan,NSources]);
    # It seems it assumes NEst=1? Or it's a bug in my understanding?
    # Line 9: NEst = size(sEst,3);
    # Line 30: eSpat = zeros(size(sEst)); -> (L, NChan, NEst)
    # Line 54: eInterf = sum(yProjAll,3) - eSpat - sTrue;
    
    # If NEst > 1, `yProjAll` size (L, NChan, NSources) seems wrong if it's supposed to hold projections for all estimates.
    # Unless `yProjAll` is only used when NEst=1?
    # But `extractDistortionComponents` calls it with `sEst` which is `estFile`. `estFile` is usually 1 file (multichannel). So NEst=1.
    # `sEst` in `extractDistortionComponents` comes from `sEst = cellA12_cellB_vecC_2_cellB_vecCA21(sj_est_gamma);`.
    # `sj_est_gamma` is cell(1, NChan).
    # `sEst` is cell array of bands.
    # Inside `extractTSIA`, `sEst` is passed as `sEst{k}`.
    # `sEst{k}` is (L, NChan, 1). So NEst=1.
    # So `yProjAll` size (L, NChan, NSources) is correct because NEst*NChan = NChan.
    
    yProjAll = np.zeros((L, NEst * NChan, NSources), dtype=complex)
    
    # Trim yProjAll_ to L
    yProjAll_ = yProjAll_[:L, :, :]
    
    for nSource in range(NSources):
        # (nSource-1)*NChan+(1:NChan) -> Python: nSource*NChan : (nSource+1)*NChan
        cols = range(nSource * NChan, (nSource + 1) * NChan)
        # Sum over the 3rd dimension (source channels)
        yProjAll[:, :, nSource] = np.sum(yProjAll_[:, :, cols], axis=2)
        
    eSpat = np.zeros((L, NEst * NChan), dtype=complex)
    
    if options.get('FLAG_2PROJ', False):
         # ... implementation of 2PROJ ...
         pass
    else:
         # eSpat = yProjAll(:,:,1:NEst)-sTrue;
         # This assumes NSources >= NEst?
         # Usually target is source 1.
         # If NEst=1, eSpat = yProjAll[:,:,0] - sTrue.
         pass
         
    # Reconstruct sTrue
    # sTrue = zeros([L,NChan,NEst]);
    # for nEst=1:NEst
    #     sTrue(:,:,nEst) = s(:,1:NChan);
    # end
    # sTrue is just the target source (first source).
    
    sTrue = np.zeros((L, NChan, NEst), dtype=complex)
    for nEst in range(NEst):
        sTrue[:, :, nEst] = s[:, :, 0]
        
    sTrue_reshaped = sTrue.reshape(L, NEst * NChan, order='F')
    
    if options.get('FLAG_2PROJ', False):
        pass # TODO
    else:
        # eSpat = yProjAll(:,:,1:NEst)-sTrue;
        # MATLAB: 1:NEst. If NEst=1, index 1.
        # Python: 0:NEst.
        eSpat = yProjAll[:, :, :NEst].reshape(L, NEst*NChan, order='F') - sTrue_reshaped
        
    # eInterf = sum(yProjAll,3) - eSpat - sTrue;
    # sum(yProjAll, 3) sums over sources.
    sum_yProjAll = np.sum(yProjAll, axis=2) # (L, NEst*NChan)
    eInterf = sum_yProjAll - eSpat - sTrue_reshaped
    
    # eArtif = reshape(sEst,[L,NChan,NEst]) - sTrue - eSpat - eInterf;
    # All are reshaped to (L, NEst*NChan) currently except sTrue/eSpat/eInterf which I kept reshaped.
    
    eArtif = sEst_reshaped - sTrue_reshaped - eSpat - eInterf
    
    # Reshape back to (L, NChan, NEst)
    sTrue = sTrue_reshaped.reshape(L, NChan, NEst, order='F')
    eSpat = eSpat.reshape(L, NChan, NEst, order='F')
    eInterf = eInterf.reshape(L, NChan, NEst, order='F')
    eArtif = eArtif.reshape(L, NChan, NEst, order='F')
    
    return sTrue, eSpat, eInterf, eArtif
