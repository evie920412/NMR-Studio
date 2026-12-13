"""Numerical routines for one-dimensional complex NMR data."""
import numpy as np
from scipy.signal import find_peaks
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.integrate import trapezoid


def demo():
    """Synthetic 300 MHz proton spectrum; areas approximately 3:2:1."""
    sw, obs, carrier = 3000., 300.13, 5.
    t = np.arange(8192)/sw
    rng = np.random.default_rng(534)
    fid = sum(a*np.exp(-np.pi*2*t)*np.exp(2j*np.pi*(p-carrier)*obs*t)
              for p,a in [(1.25,3),(3.5,2),(7.26,1)])
    fid = fid*np.exp(1j*np.deg2rad(25)) + .008*(rng.normal(size=t.size)+1j*rng.normal(size=t.size))
    return fid, sw, obs, carrier


def process(fid, sw, obs, carrier, lb=0., factor=2, p0=0., p1=0., reference=0., reverse=False):
    """Exponential window, zero fill, FFT, linear phase, chemical shift axis.

    p0 is the phase at the spectral center; p1 is the total phase change
    across the spectral width. Positive reference shifts every ppm value up.
    """
    fid = np.asarray(fid, dtype=complex)
    if fid.ndim != 1 or not len(fid) or not np.isfinite(fid).all() or sw <= 0 or obs <= 0:
        raise ValueError('Expected a finite 1D FID and positive SW and frequency.')
    n = int(2**np.ceil(np.log2(len(fid)*factor)))
    t = np.arange(len(fid))/sw
    windowed = fid*np.exp(-np.pi*lb*t)
    windowed[0] *= .5  # trapezoidal weighting of first time sample
    spec = np.fft.fftshift(np.fft.fft(windowed, n=n))
    f = np.fft.fftshift(np.fft.fftfreq(n, d=1/sw))
    spec *= np.exp(1j*np.deg2rad(p0+p1*f/sw))
    ppm = carrier + (-f if reverse else f)/obs + reference
    order = np.argsort(ppm)
    return ppm[order], spec[order]


def baseline(y, smoothness=1e7, asymmetry=.01, iterations=10):
    """Asymmetric least squares baseline for predominantly positive peaks."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    d = sparse.diags([1,-2,1],[0,1,2],shape=(n-2,n),format='csc',dtype=float)
    penalty = smoothness*(d.T@d)
    w = np.ones(n)
    for _ in range(iterations):
        z = spsolve(sparse.diags(w,format='csc')+penalty,w*y)
        w = np.where(y>z,asymmetry,1-asymmetry)
    return z


def peaks(ppm,y,prominence_percent=2.,distance_ppm=.01):
    step = abs(ppm[1]-ppm[0])
    ids, props = find_peaks(y, prominence=max(np.ptp(y)*prominence_percent/100,1e-15),distance=max(1,int(np.ceil(distance_ppm/step))))
    return sorted([(float(ppm[i]),float(y[i]),float(p)) for i,p in zip(ids,props['prominences'])],reverse=True)


def integrate(ppm,y,lo,hi):
    """Signed trapezoidal area, including interpolated interval endpoints."""
    lo,hi = sorted((float(lo),float(hi)))
    if lo==hi or lo<ppm[0] or hi>ppm[-1]:
        raise ValueError('Integration limits must be distinct and within the spectrum.')
    mask=(ppm>lo)&(ppm<hi)
    x=np.r_[lo,ppm[mask],hi]
    return float(trapezoid(np.interp(x,ppm,y),x))


def region_peaks(ppm,y,lo,hi,low,high):
    """Manual box selection: local maxima, no global amplitude or spacing cutoff."""
    ids,_=find_peaks(y)
    ids=ids[(ppm[ids]>=lo)&(ppm[ids]<=hi)&(y[ids]>=low)&(y[ids]<=high)]
    if hi-lo>0.5 and len(ids):
        from scipy.signal import peak_prominences
        prom=peak_prominences(y,ids)[0]
        local=y[(ppm>=lo)&(ppm<=hi)]
        ids=ids[prom>=max(np.ptp(local)*.005,1e-15)]
    return [float(ppm[i]) for i in ids]
