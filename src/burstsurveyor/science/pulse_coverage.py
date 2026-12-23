"""Replicated prominence check: a lower error cannot excuse a missing peak.

This checks observable morphology, not physical component count. Channel folds,
frequency correlation inflation and an off-burst empirical noise scale reduce
sensitivity to individual channels. Full-data screening makes it conditional.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_widths

POLICY = dict(discovery_snr=6.,fold_snr=3.,missing_fraction=.5,
              scales=(1,2,4,8,16,32,64,128,256),max_features=24)


def _blocked(data):
    """Switch layouts above two white-noise scales of native lag-one correlation."""
    pairs = np.count_nonzero(np.diff(data.indices) == 1) * np.count_nonzero(data.noise_time)
    return bool(getattr(data, "rho_channel", 0.) * np.sqrt(pairs) > 2)


def _folds(band, blocked):
    """Partition usable channels into folds differing by at most one channel."""
    size = len(band)
    if not blocked or size < 8:
        return band[::2], band[1::2]
    # Distribute exactly half the samples in runs of about four. Short outer
    # runs at the band edges keep both folds sensitive to a spectral slope.
    blocks = round(size / 8)
    inner = np.arange(size // 2)
    block = ((2 * inner + 1) * blocks) // (2 * len(inner))
    offset = np.rint((block + .5) * (size - len(inner)) / blocks).astype(int)
    outer = np.ones(size, dtype=bool)
    outer[inner + offset] = False
    return band[outer], band[~outer]


def _smooth(y,mask,sigma,periodic=False):
    norm=gaussian_filter1d(mask.astype(float),sigma,mode='wrap' if periodic else 'nearest')
    return gaussian_filter1d(y*mask,sigma,mode='wrap' if periodic else 'nearest')/np.maximum(norm,1e-12)


def catalogue(data, mask=None):
    mask=np.ones(data.e.length,bool) if mask is None else np.asarray(mask,bool)
    features=[]
    noise_mask=np.asarray(data.noise_time)&mask
    rho = max(data.rho_freq, getattr(data, "rho_channel", 0.))
    inflation = np.sqrt((1 + rho) / max(1e-6, 1 - rho))
    blocked = _blocked(data)
    for splits in (1,2,4):
        for band in np.array_split(data.indices,splits):
            if len(band)<8:continue
            folds = _folds(band, blocked)
            profiles=[]; theoretical=[]
            for ii in folds:
                w=1/data.var[ii]
                y=data.e.raw[ii].astype(float)
                y-=y[:,mask].mean(axis=1,keepdims=True)
                profiles.append(w@y/w.sum())
                theoretical.append(np.sqrt(1/w.sum())*inflation)
            for sigma in POLICY['scales']:
                if sigma>max(1,data.e.length/16):break
                smooth=[_smooth(p,mask,sigma,bool(getattr(data, "c", {}).get("periodic"))) for p in profiles]
                noise=[]
                for p,floor in zip(smooth,theoretical):
                    off=p[noise_mask]
                    empirical=1.4826*np.median(abs(off-np.median(off))) if len(off)>12 else floor
                    # Native sample variance provides a conservative floor;
                    # do not claim independent samples after smoothing.
                    noise.append(max(empirical,floor/np.sqrt(max(1.,sigma))))
                avg=(smooth[0]+smooth[1])/2
                scale=np.hypot(*noise)/2
                from .circular import peaks as circular_peaks
                finder = circular_peaks if getattr(data, "c", {}).get('periodic') else find_peaks
                peaks,props=finder(avg,prominence=POLICY['discovery_snr']*scale,
                    distance=max(2,sigma),wlen=max(9,8*sigma+1))
                for k,peak in enumerate(peaks):
                    lo=int(props['left_bases'][k]);hi=int(props['right_bases'][k])
                    if peak-lo<1 or hi-peak<1:continue
                    # The SAME peak and neighboring troughs must recur in both folds.
                    contrast=[p[peak]-max(p[lo % len(p)],p[hi % len(p)]) for p in smooth]
                    z=np.asarray(contrast)/noise
                    if z.min()<POLICY['fold_snr']:continue
                    prominence=float(avg[peak]-max(avg[lo % len(avg)],avg[hi % len(avg)]))
                    width=float(peak_widths(np.tile(avg,3) if getattr(data, "c", {}).get("periodic") else avg,[peak+len(avg) if getattr(data, "c", {}).get("periodic") else peak],rel_height=.5)[0][0])/2.355
                    features.append(dict(time_bin=int(peak),sigma_bins=max(.55,width),
                        smooth_sigma=int(sigma),time_bins=[lo,hi+1],
                        channel_bins=[int(band.min()),int(band.max())+1],
                        channels=band.tolist(),contrast=prominence,noise=float(scale),
                        snr=prominence/scale,fold_snr=z.tolist()))
    # Retain localized evidence from any band. Duplicates across scales are
    # suppressed only at the same time, never by the brightest pulse's height.
    kept=[]
    for f in sorted(features,key=lambda x:-x['snr']):
        from .circular import distance
        if any((distance(f['time_bin'],g['time_bin'],data.e.length) if getattr(data, "c", {}).get('periodic') else abs(f['time_bin']-g['time_bin']))<=max(2,min(f['smooth_sigma'],g['smooth_sigma']))
               for g in kept):continue
        kept.append(f)
        if len(kept)==POLICY['max_features']:break
    return kept


def assess(data,row,features,mask=None,*,pixels=None):
    from .scintillation import prediction
    mask=np.ones(data.e.length,bool) if mask is None else np.asarray(mask,bool)
    missing=[];evidence=[];profiles={}
    for f in features:
        band=np.asarray(f['channels']); w=1/data.var[band]
        key=tuple(f['channel_bins'])
        if key not in profiles:
            profile=np.zeros(data.e.length)
            for start in range(0,len(band),16):
                ii=band[start:start+16]
                signal=prediction(data,row,ii) if pixels is None else pixels[ii]
                profile+=(signal/data.var[ii,None]).sum(axis=0)
            profiles[key]=profile/w.sum()
        profile=profiles[key]
        p=_smooth(profile,mask,f['smooth_sigma'],bool(getattr(data, "c", {}).get('periodic')))
        peak=f['time_bin'];lo,hi=f['time_bins'];hi-=1
        # Compare the same local peak/trough contrast; amplitude mismatch in a
        # correctly shaped bright pulse does not automatically create a pulse.
        contrast=float(p[peak]-max(p[lo % len(p)],p[hi % len(p)]))
        omission=f['contrast']-contrast
        failed=(contrast<POLICY['missing_fraction']*f['contrast'] and
                omission/f['noise']>=POLICY['discovery_snr'])
        item={k:v for k,v in f.items() if k!='channels'}
        item.update(model_contrast=contrast,missing_contrast_snr=omission/f['noise'],missing=bool(failed))
        evidence.append(item)
        if failed:missing.append(item)
    return dict(passed=not missing,missing=missing,evidence=evidence,policy=POLICY,
                interpretation='conditional replicated peak coverage; not physical pulse certification')


def assess_pixels(data,pixels):
    """Check the actual stored native reconstruction, not a surrogate renderer."""
    pixels=np.asarray(pixels)
    if pixels.shape!=data.e.raw.shape or not np.isfinite(pixels[data.indices]).all():
        raise ValueError('Native coverage requires finite predictions on the exact observation grid')
    return assess(data,None,catalogue(data),pixels=pixels)


def residual_degradation(data,parent,candidate):
    """Veto simplifications that introduce/worsen a replicated residual island.

    Reuse the package's independent residual discovery/check-channel diagnostic
    in addition to raw-profile prominence. Parent/candidate may be stored pixels
    or fitted rows; a tiled view avoids observation-sized surrogate allocation.
    """
    from .residuals import CHECK_FLOOR, discover, evidence
    from .scintillation import prediction
    class View:
        def __init__(self,row):self.row=row
        def __getitem__(self,ii):return prediction(data,self.row,ii)
    def model(value):return value if isinstance(value,np.ndarray) else View(value)
    left, right = _folds(data.indices, _blocked(data))
    if min(len(left),len(right))<6:
        return dict(passed=True,status='insufficient_channels_for_residual_comparison')
    proposed=model(candidate);previous=model(parent)
    packet=discover(data, left, proposed)
    if packet is None:return dict(passed=True,status='no_positive_residual_proposal')
    check=evidence(data, right, proposed, packet)
    old=evidence(data, right, previous, packet)
    worsening=(check is not None and old is not None and check>=CHECK_FLOOR and check-old>=CHECK_FLOOR)
    return dict(passed=not worsening,status='worsened_replicated_residual' if worsening else 'not_materially_worsened',
                time_bins=packet['time_bins'],channel_bins=packet['channel_bins'],
                parent_check_score=old,candidate_check_score=check,check_score_increase=check-old if old is not None and check is not None else None)
