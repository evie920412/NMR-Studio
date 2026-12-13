import numpy as np
import re

def assess(signals,pred,pairs,tol,carbon=False,h_tol=10.,j_tol=1.):
    ratios=[]
    for i,j in pairs:
        try:
            a=float(signals[i]['Integral_H']); b=float(pred[j]['count'])
            if np.isfinite(a) and a>0 and b>0: ratios.append((a,b))
        except (KeyError,TypeError,ValueError): pass
    scale=sum(b for a,b in ratios)/sum(a for a,b in ratios) if ratios and not carbon else None
    def numeric(v):
        try:
            x=float(v); return x if np.isfinite(x) else None
        except (TypeError,ValueError): return None
    def js(v):
        if v is None or str(v).lower() in ('nan','none','unknown','—',''): return []
        return sorted(set(float(x) for x in re.findall(r'\d+(?:\.\d+)?',str(v))))
    def status(ok): return 'Consistent' if ok else 'Review required'
    rows=[]
    for i,j in pairs:
        e,p=signals[i],pred[j]; d=e['ppm']-p['ppm']
        r={'Experimental ppm':e['ppm'],'Predicted ppm':p['ppm'],'Δ ppm':d,'Status':status(abs(d)<=tol)}
        if not carbon:
            a=numeric(e.get('Integral_H')); b=numeric(p.get('count')); h=a*scale if a is not None and scale is not None else None
            em=str(e.get('Multiplicity','')).strip().lower(); pm=str(p.get('multiplicity','')).strip().lower(); unknown={'','unknown','nan','none','—','?'}
            ej,pj=js(e.get('J_Hz')),js(p.get('J_Hz'))
            r.update({'Experimental H':a,'Normalized H':h,'Predicted H':b,'H status':status(abs(h-b)/b*100<=h_tol) if h is not None and b and len(ratios)>=2 else 'N/A','Experimental multiplicity':em,'Predicted multiplicity':pm,'Multiplicity status':status(em==pm) if em not in unknown and pm not in unknown else 'N/A','Experimental J':e.get('J_Hz'),'Predicted J':p.get('J_Hz'),'J status':status(len(ej)==len(pj) and all(abs(x-y)<=j_tol for x,y in zip(ej,pj))) if ej and pj else 'N/A'})
        rows.append(r)
    for i,e in enumerate(signals):
        if i not in {a for a,b in pairs}: rows.append({'Experimental ppm':e['ppm'],'Status':'Unmatched experimental'})
    for j,p in enumerate(pred):
        if j not in {b for a,b in pairs}: rows.append({'Predicted ppm':p['ppm'],'Status':'Unmatched prediction'})
    return rows,scale
