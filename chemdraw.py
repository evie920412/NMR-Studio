"""Parse ChemNMR protocols and reconstruct approximate first-order spectra."""
import re
from collections import Counter, defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment

NUM=r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)'

def parse(text):
    text=text.replace('−','-').replace('₂','2').replace('₃','3')
    header=re.search(r'Protocol of the ([HC])\s*-\s*(1|13) NMR Prediction',text,re.I)
    if not header: raise ValueError('No ChemDraw H-1 or C-13 prediction protocol found.')
    carbon=header[1].upper()=='C'
    body=text[header.end():]; parts=re.split(r'1H NMR Coupling Constant Prediction',body,maxsplit=1,flags=re.I)
    atoms=[(m[1],float(m[2])) for m in re.finditer(r'^\s*(C(?:H[123]?)?|[NOSH](?:H[123]?)?)\s+('+NUM+r')\s+',parts[0],re.M)]
    if not atoms: raise ValueError('No atom/shift rows found.')
    groups=defaultdict(list)
    for node,p in atoms: groups[p].append(node)
    couplings={}; shifts={}; current=None; warnings=[]
    if len(parts)>1 and not carbon:
        for line in parts[1].splitlines():
            # A decimal shift identifies an atom header, possibly with a partner on the same PDF line.
            m=re.match(r'^\s*([+-]?\d+\.\d+)\s+(\d+)\b(.*)$',line)
            if m:
                current=int(m[2]); shifts[current]=float(m[1]); couplings.setdefault(current,{}); line=m[3]
            m=re.match(r'^\s*(\d+)\s+('+NUM+r')(?:\s|$)',line)
            if m and current is not None: couplings[current][int(m[1])]=float(m[2])
    rows=[]
    for p,nodes in sorted(groups.items(),reverse=True):
        count=len(nodes) if carbon else sum(int(n[-1]) if n[-1].isdigit() else int('H' in n) for n in nodes)
        if not count: continue
        ids=[i for i,v in shifts.items() if abs(v-p)<1e-6]; patterns=[]
        for i in ids:
            js=[]
            for partner,j in couplings[i].items():
                if partner not in shifts: warnings.append(f'Unknown coupling partner {partner}; omitted.'); continue
                if abs(shifts[partner]-p)<1e-6: continue
                # ChemDraw rows identify atom sites, not necessarily individual H.
                other=groups[shifts[partner]]
                n=1
                if len(other)==1 and other[0][-1].isdigit(): n=int(other[0][-1])
                js.extend([abs(j)]*n)
            patterns.append(tuple(sorted(js,reverse=True)))
        js=list(patterns[0]) if patterns else []
        known=bool(ids) and len(ids)==len(nodes) and len(set(patterns))==1
        mult='—' if carbon else ('unknown' if not known else (''.join({1:'d',2:'t',3:'q',4:'quint',5:'sext',6:'sept'}.get(n,'m') for j,n in sorted(Counter(js).items(),reverse=True)) or 's'))
        if not carbon and not known: warnings.append(f'{p:g} ppm: incomplete or differing coupling patterns; splitting is uncertain.')
        rows.append(dict(ppm=p,count=count,atom_type='/'.join(sorted(set(nodes))),multiplicity=mult,J_Hz=', '.join(f'{j:g}' for j in sorted(set(js),reverse=True)),splitting=', '.join(f'{j:g}' for j in js) if known else ''))
    return carbon,rows,list(dict.fromkeys(warnings))

def simulate(grid,rows,mhz,carbon):
    y=np.zeros_like(grid,dtype=float)
    for r in rows:
        lines={0.:1.}
        js=[float(j.strip()) for j in str(r.get('splitting','')).split(',') if j.strip()] if not carbon else []
        if len(js)>12: raise ValueError('At most 12 first-order couplings per signal.')
        for j in js:
            new=defaultdict(float)
            for x,w in lines.items():
                for sign in [-1,1]: new[round(x+sign*j/(2*mhz),12)]+=w/2
            lines=new
        width=1.5/(2*mhz)
        for x,w in lines.items(): y+=(1 if carbon else float(r['count']))*w/(1+((grid-float(r['ppm'])-x)/width)**2)
    return y

def match(ex,pred,tol):
    if not ex or not pred: return []
    cost=np.abs(np.array([r['ppm'] for r in ex])[:,None]-np.array([r['ppm'] for r in pred])[None,:]); n,m=cost.shape
    # Dummy columns allow unmatched rows; penalty prioritizes maximum valid matches.
    penalty=(n+m+1)*tol
    aug=np.concatenate([np.where(cost<=tol,cost,3*penalty),np.full((n,n),penalty)],axis=1)
    a,b=linear_sum_assignment(aug)
    return [(int(i),int(j)) for i,j in zip(a,b) if j<m and cost[i,j]<=tol]
