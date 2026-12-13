"""Printable A4 analysis report, independent of Streamlit."""
import io, math
from datetime import datetime, timezone
import uuid
from xml.sax.saxutils import escape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from matplotlib.figure import Figure
import numpy as np
NAVY=colors.HexColor('#18344b'); GREY=colors.HexColor('#64748b')

def build_report(sample,obs,nucleus,solvent,ppm,y,picked,regions,signals,comparison=None,metadata=None,parameters=None):
    buf=io.BytesIO(); doc=SimpleDocTemplate(buf,pagesize=A4,rightMargin=36,leftMargin=36,topMargin=38,bottomMargin=42)
    styles=getSampleStyleSheet(); styles.add(ParagraphStyle(name='SectionNMR',fontName='Helvetica-Bold',fontSize=13,leading=17,textColor=NAVY,spaceBefore=14,spaceAfter=8,keepWithNext=True)); styles.add(ParagraphStyle(name='CellNMR',fontName='Helvetica',fontSize=8.5,leading=11)); styles.add(ParagraphStyle(name='HeadNMR',parent=styles['CellNMR'],fontName='Helvetica-Bold',textColor=NAVY)); styles['Normal'].leading=14
    story=[]
    def p(t,style='Normal'): return Paragraph(escape(str(t)),styles[style])
    def section(t): story.append(p(t,'SectionNMR'))
    def fmt(v,key):
        if v is None or str(v) in ('nan','None',''): return '—'
        try:
            n=float(v)
            if not math.isfinite(n): return '—'
            if 'ppm' in key.lower(): return f'{n:.4f}'
            if key in ('Experimental H','Normalized H','Predicted H','Experimental J','Predicted J','Integral_H'): return f'{n:.2f}'
        except (ValueError,TypeError): pass
        return str(v)
    def table(rows,cols,labels=None):
        if not rows: story.append(p('No signals available.')); return
        data=[[p(x,'HeadNMR') for x in (labels or cols)]]
        for r in rows:
            cells=[]
            for k in cols:
                v=fmt(r.get(k),k); col={'Consistent':'#18783e','Review required':'#a65c00'}.get(v,'#c62828' if v.startswith('Unmatched') else '#243444')
                cells.append(Paragraph(f'<font color="{col}">{escape(v)}</font>',styles['CellNMR']))
            data.append(cells)
        t=Table(data,colWidths=[doc.width/len(cols)]*len(cols),repeatRows=1,hAlign='LEFT'); t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#edf2f6')),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,0),(-1,-1),.35,colors.HexColor('#dce3e9'))])); story.append(t)
    carbon=nucleus.replace(' ','').upper() in ('13C','C13')
    def plot(stacked=None):
        points=list(picked)+[r['ppm'] for r in signals if 'ppm' in r]+[v for r in regions for v in (r['Low'],r['High'])]
        if stacked is not None:
            points += [float(r['Predicted ppm']) for r in stacked['rows'] if r.get('Predicted ppm') is not None and str(r.get('Predicted ppm')) not in ('nan','')]
        lo=min([0]+points); hi=max([225 if carbon else 10]+points); step=5 if carbon else 1
        if lo<0: lo=math.floor((lo-.02)/step)*step
        if hi>(225 if carbon else 10): hi=math.ceil((hi+.02)/step)*step
        f=Figure(figsize=(7.2,3.1 if stacked is None else 3.5)); ax=f.subplots(); m=(ppm>=lo)&(ppm<=hi)
        def norm(v,mask): return v/max(np.max(np.abs(v[mask])) if np.any(mask) else 0,1e-12)
        if stacked is None:
            v=norm(y,m); ax.plot(ppm,v,color='#17212b',lw=.65)
            for r in regions:
                q=(ppm>=r['Low'])&(ppm<=r['High']); ax.fill_between(ppm[q],v[q],0,color='#23834c',alpha=.16)
                if np.count_nonzero(q)>1:
                    from scipy.integrate import cumulative_trapezoid
                    c=cumulative_trapezoid(v[q][::-1],ppm[q][::-1],initial=0); c=-c; c=c/max(np.max(abs(c)),1e-12)
                    ax.plot(ppm[q][::-1],1.03+.12*c,color='#23834c',lw=.65); ax.text(r['ppm'],.99,f"{r.get('Integral_H',0):.2f} H",ha='center',va='top',fontsize=6,color='#23834c')
            qs=sorted(set(q for q in picked if lo<=q<=hi),reverse=True)
            if qs:
                pos=np.array([(hi-q)/(hi-lo) for q in qs]); gap=min(.023,.94/max(len(qs),1)); slots=pos.copy(); slots[0]=max(.015,slots[0])
                for i in range(1,len(slots)): slots[i]=max(slots[i],slots[i-1]+gap)
                slots[-1]=min(.985,slots[-1])
                for i in range(len(slots)-2,-1,-1): slots[i]=min(slots[i],slots[i+1]-gap)
                for q,t in zip(qs,slots):
                    ax.plot([q,hi-t*(hi-lo)],[1.18,1.29],color='#64748b',lw=.45); ax.text(hi-t*(hi-lo),1.30,f'{q:.3f}',rotation=90,fontsize=6,ha='center',va='bottom')
            ax.set_ylim(min(-.05,float(np.min(v[m])) if np.any(m) else 0),1.65)
        else:
            g=stacked['grid']; gm=(g>=lo)&(g<=hi); ax.plot(ppm,norm(stacked['exp'],m)+1.35,color='#17212b',lw=.65); ax.plot(g,norm(stacked['sim'],gm),color='#18344b',lw=.7); ax.text(.01,.95,'Experimental',transform=ax.transAxes,fontsize=8,va='top'); ax.text(.01,.46,'Predicted',transform=ax.transAxes,fontsize=8,va='top')
        ax.set_xlim(hi,lo); ax.set_xticks(np.arange(math.ceil(lo/(25 if carbon else 1))*(25 if carbon else 1),hi+1e-8,25 if carbon else 1)); ax.set_xlabel('Chemical shift (ppm)'); ax.set_yticks([]); ax.spines[['top','right','left']].set_visible(False); ax.tick_params(axis='x',labelsize=8); f.tight_layout(pad=1.2); b=io.BytesIO(); f.savefig(b,format='png',dpi=300); b.seek(0); story.append(Image(b,width=doc.width,height=doc.width*(3.1 if stacked is None else 3.5)/7.2))
    now=datetime.now(timezone.utc); report_id='NMR-'+now.strftime('%Y%m%d')+'-'+uuid.uuid4().hex[:8].upper(); metadata=metadata or {}
    story.append(Paragraph('<font color="#18344b">NMR STUDIO</font>',styles['Title'])); story.append(p('SPECTRAL ANALYSIS REPORT')); story.append(p(f'{report_id} | Generated {now:%Y-%m-%d %H:%M UTC}')); section('01 / Sample & acquisition information'); table([{'Field':k,'Value':v} for k,v in [('Sample ID',sample),('Nucleus',nucleus),('Frequency',f'{obs:.2f} MHz'),('Reference solvent',solvent),('Acquisition date',metadata.get('Acquisition date','Not available')),('Instrument',metadata.get('Instrument','Not available')),('Software version','NMR Studio V34')]],['Field','Value']); section('02 / Experimental spectrum'); plot(); section('03 / Experimental signal assignment'); table(signals,['ppm'] if carbon else ['ppm','Integral_H','Multiplicity','J_Hz'],['Chemical shift (ppm)'] if carbon else ['Chemical shift (ppm)','Integral (H)','Multiplicity','J (Hz)'])
    if comparison:
        section('04 / Experimental vs. predicted spectrum'); plot(comparison); section('05 / Structure validation'); story.append(p(comparison['summary'])); rows=comparison['rows']; table(rows,['Experimental ppm','Predicted ppm','Δ ppm','Status']);
        if any('H status' in r for r in rows):
            section('Integration ratio'); table(rows,['Experimental ppm','Experimental H','Normalized H','Predicted H','H status']); section('Multiplicity'); table(rows,['Experimental ppm','Experimental multiplicity','Predicted multiplicity','Multiplicity status']); section('Coupling constants (Hz)'); table(rows,['Experimental ppm','Experimental J','Predicted J','J status'])
        section('06 / Interpretation'); story.extend(p(x) for x in comparison['interpretation'])
    if parameters:
        section("Processing parameters"); table([{"Parameter":k,"Value":v} for k,v in parameters.items()],["Parameter","Value"])
    def footer(c,d):
        c.setStrokeColor(colors.HexColor('#dce3e9')); c.line(36,32,A4[0]-36,32); c.setFont('Helvetica',8); c.setFillColor(GREY); c.drawString(36,20,f'NMR Studio  |  {now.date().isoformat()}'); c.drawRightString(A4[0]-36,20,str(d.page))
    doc.build(story,onFirstPage=footer,onLaterPages=footer); return buf.getvalue()
