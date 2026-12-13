import numpy as np
from scipy.signal import find_peaks


def fid_envelope(fid, sw, limit=12000):
    y=np.asarray(fid).real
    if len(y)>limit:
        ids=[]
        for block in np.array_split(np.arange(len(y)),limit//2):
            ids.extend(sorted({int(block[np.argmin(y[block])]),int(block[np.argmax(y[block])])}))
        ids=np.unique([0,*ids,len(y)-1])
    else: ids=np.arange(len(y))
    lo,hi=float(y.min()),float(y.max()); pad=.05*max(hi-lo,abs(hi)*.01,1e-12)
    return ids/sw,y[ids],[lo-pad,hi+pad]


def signal_lines(ppm,y,lo,hi,picked):
    mask=(ppm>=lo)&(ppm<=hi); x=ppm[mask]; v=y[mask]
    if len(x)<3: return []
    span=np.ptp(v)
    ids,_=find_peaks(v,prominence=max(.04*span,1e-15),distance=2)
    lines=list(x[ids]); step=abs(ppm[1]-ppm[0])
    for p in picked:
        if lo<=p<=hi and not any(abs(p-q)<=2*step for q in lines): lines.append(p)
    return sorted(lines)


def eligible_signal(row):
    return bool(row.get('HasPeak',False) and not row.get('Solvent',False) and np.isfinite(row.get('Integral_H',np.nan)) and row['Integral_H']>0)


def classify(lines, obs, heights=None):
    if not len(lines): return 'unknown',''
    order=np.argsort(lines); x=np.asarray(lines)[order]; n=len(x)
    if n==1: return 's',''
    d=np.diff(x)*obs
    h=None if heights is None else np.asarray(heights)[order]
    if n<=4 and np.allclose(d,d.mean(),rtol=.12,atol=.15):
        expected=np.array({2:[1,1],3:[1,2,1],4:[1,3,3,1]}[n])
        if h is None or (max(h)>0 and np.max(abs(h/max(h)-expected/max(expected)))<=.30):
            return {2:'d',3:'t',4:'q'}[n],f'{d.mean():.2f}'
    if n==4 and abs(d[0]-d[2])<max(.15,.12*d[0]) and not np.allclose(d,d.mean(),rtol=.12,atol=.15):
        if h is None or (max(h)>0 and min(h)/max(h)>.55): return 'dd',f'{d[0]+d[1]:.2f}, {d[0]:.2f}'
    return 'm',''
