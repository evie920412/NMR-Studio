import copy
import uuid
import io,json,hashlib,zipfile,re
from pathlib import Path, PurePosixPath
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from matplotlib.figure import Figure
from scipy.integrate import cumulative_trapezoid
from processing import demo,process,baseline,peaks,integrate,region_peaks
from analysis import classify, signal_lines, eligible_signal, fid_envelope
from bruker import read_zip, read_uploads, read_processed_zip, acquisition_metadata
st.set_page_config(page_title='NMR Studio V34',layout='wide',initial_sidebar_state='collapsed')
st.markdown('''<style> #Processing{scroll-margin-top:59px} .st-key-export_primary button{background:#193B60!important;color:white!important;border-color:#193B60!important;min-height:3.25rem;font-size:1.05rem;font-weight:600} .st-key-export_primary button:hover{background:#254e78!important} .block-container{max-width:100%;padding-left:2rem;padding-right:2rem;padding-top:2.5rem;padding-bottom:1rem} [data-testid="stHeaderActionElements"]{display:none!important}</style>''',unsafe_allow_html=True)
st.markdown('<div id="Upload"></div>',unsafe_allow_html=True)
st.markdown('### NMR Studio V34')
S=st.session_state
if 'stage' not in S: S.stage='Upload'
def go_stage(stage):
    S.stage=stage
    S.scroll_target=stage
    st.rerun()

# Restore model state before any widgets are instantiated.
if 'pending_history' in S:
    state=S.pop('pending_history')
    S.update(state)
    for k in list(S.keys()):
        if k.startswith(('lo_','hi_')): del S[k]
    S.pop('edit_idx',None)
    S.pop('observed_ref',None)
    S.pending_observed_ref=S.get('solvent_peak')

for k in ["p0","p1","lb","factor","base","lam","reverse","solvent","prom","dist","ref_idx","ref_h"]:
    if k in S: S[k]=S[k]
def reset_uploads(clear=False):
    S.upload_generation=S.get('upload_generation',0)+1
    S.dataset=None
    S.pop('loaded',None)
    S.pop('cd_import',None)
    S.pop('cd_raw_saved',None)
    S.empty_data=clear
    S.source_choice='ZIP'
    S.comparison_signals=[]
    for k in list(S.keys()):
        if k.startswith(('target_','results_','lo_','hi_','workspace_')): del S[k]
if True:
    if S.get('loaded') is not None and S.get('dataset') is not None:
        pass
    with st.container():
        generation=S.get('upload_generation',0)
        source=st.radio('Open data',['Folder','ZIP','Demo'],index=1,horizontal=True,key='source_choice')
        upload=None; uploads=[]; correct=True
        use_saved=st.checkbox('Use saved TopSpin spectrum (pdata/1)',value=False,help='ZIP only; use the processed spectrum instead of raw FFT.') if source=='ZIP' else False
        if source=='Folder':
            uploads=st.file_uploader('Select Bruker experiment folder',accept_multiple_files='directory',key=f'folder_{generation}') or []
        elif source=='ZIP':
            upload=st.file_uploader('Select Bruker ZIP',type='zip',key=f'zip_{generation}')
        st.button('Clear data',on_click=reset_uploads,args=(True,))
    try:
        sample_name='Demo'; saved=None
        if upload:
            sample_name=upload.name
            fid,sw,obs,carrier,nucleus=read_zip(upload,correct); dataset=hashlib.sha256(upload.getvalue()).hexdigest()+str(correct)
            if use_saved:
                saved=read_processed_zip(upload); dataset+='-processed'; obs=saved[2]; sw=saved[3]; carrier=float((saved[0][0]+saved[0][-1])/2)
        elif uploads:
            fid,sw,obs,carrier,nucleus,dataset=read_uploads(uploads,correct)
            path=next((PurePosixPath(f.name.replace(chr(92),'/')) for f in uploads if PurePosixPath(f.name.replace(chr(92),'/')).name=='fid'),PurePosixPath('fid'))
            sample_name=str(path.parent) if str(path.parent)!='.' else 'Bruker experiment'
        elif source=='Demo': fid,sw,obs,carrier=demo(); dataset='demo'; nucleus='1H'
        else:
            if S.get('loaded') is None: st.stop()
            dataset=None
    except Exception as e: st.error(str(e)); st.stop()
    if dataset is not None and (S.get('loaded') is None or S.loaded[5]!=dataset):
        S.loaded=(fid,sw,obs,carrier,nucleus,dataset,sample_name,saved)
        S.acquisition=acquisition_metadata(upload,uploads)
        S.pop('comparison_cache',None)
        go_stage('Processing')
fid,sw,obs,carrier,nucleus,dataset,sample_name,saved=S.loaded
carbon=nucleus.replace(' ','').upper() in ('13C','C13')
if S.get('dataset')!=dataset:
    S.undo_stack=[]; S.redo_stack=[]; S.pop('focus_region',None); S.pop('focus_request',None); S.pop("edit_region_id",None)
    S.empty_data=False
    S.pop("observed_ref",None)
    S.plot_generation=S.get('plot_generation',0)+1
    for k in list(S.keys()):
        if k.startswith(('target_','results_','lo_','hi_')): del S[k]
    S.update(dataset=dataset,regions=[],region_ids=[],picked=[],ref=0.,p0=-25. if dataset=='demo' else 0.,p1=0.,lb=0.,factor=2,base=False,lam=7.,reverse=False,last_event='',solvent='CDCl3',solvent_peak=None,overrides={},ref_idx=0,ref_h=1.)
st.markdown('<div id="Processing"></div>',unsafe_allow_html=True)
target_scroll=S.pop('scroll_target',None)
if target_scroll: S.scroll_request=dict(target=target_scroll,id=uuid.uuid4().hex)
scroll_request=S.get('scroll_request',{})

mode=st.radio('Workspace tools',['Spectrum','Phase','Reference','Peak pick']+([] if carbon else ['Integrate']),horizontal=True,label_visibility='collapsed',key='workspace_mode')
solvents={'CDCl3':7.26,'DMSO-d6':2.50,'CD3OD':3.31,'Acetone-d6':2.05,'CD3CN':1.94,'C6D6':7.16,'TMS':0.,'Custom':0.}
if carbon: solvents={'CDCl3':77.16,'DMSO-d6':39.52,'CD3OD':49.00,'Acetone-d6':29.84,'CD3CN':1.32,'C6D6':128.06,'TMS':0.,'Custom':0.}
fid_slot=st.container()
if mode in ('Spectrum','Phase'):
    workspace=st.container(); tools=st.container()
else:
    workspace, tools = st.columns([4,1], gap='medium')
with tools:
    if mode=='Reference':
        a=b=st; a.selectbox('Solvent / standard',list(solvents),key='solvent'); target=b.number_input('Target ppm',value=solvents[S.solvent],format='%.4f',key='target_'+S.solvent); st.caption('Zoom → Select peak → Apply reference')
if saved is None:
    ppm,spec=process(fid,sw,obs,carrier,S.lb,S.factor,S.p0,S.p1,S.ref,S.reverse)
else:
    ppm=saved[0]+S.ref
    spec=saved[1]*np.exp(1j*np.deg2rad(S.p0+S.p1*(saved[0]-carrier)*obs/sw*(-1 if S.reverse else 1)))
    if True: st.caption('Saved TopSpin spectrum')
y=spec.real.copy()
if S.base: y-=baseline(y,10**S.lam)
found=peaks(ppm,y,S.get('prom',2.),S.get('dist',.01))
def snap(x):
    nearby=[p for p,_,_ in found if abs(p-x)<=.08]
    return min(nearby,key=lambda p:abs(p-x)) if nearby else float(ppm[np.argmin(abs(ppm-x))])
history_keys=('regions','region_ids','picked','ref','p0','p1','reverse','solvent_peak','ref_idx','ref_h','overrides')
def snapshot(): return {k:copy.deepcopy(S[k]) for k in history_keys}
def checkpoint():
    S.undo_stack=(S.get('undo_stack',[])+[snapshot()])[-100:]; S.redo_stack=[]
def restore_history(kind):
    src,dst=('undo_stack','redo_stack') if kind=='undo' else ('redo_stack','undo_stack')
    if S.get(src):
        S[dst]=S.get(dst,[])+[snapshot()]; S.pending_history=copy.deepcopy(S[src][-1]); S[src]=S[src][:-1]
        st.rerun()
def shift_reference(delta, solvent_peak):
    checkpoint()
    S.ref+=delta
    for k in list(S.keys()):
        if k.startswith(("lo_","hi_")): del S[k]
    S.regions=[(a+delta,b+delta) for a,b in S.regions]
    S.picked=[p+delta for p in S.picked]
    S.solvent_peak=solvent_peak
    S.ref_view_delta=delta
    S.pending_observed_ref=None if solvent_peak is None else float(solvent_peak)
    st.rerun()
def reference(x):
    shift_reference(target-x,target)
def add_region(a,b):
    a,b=sorted((max(ppm[0],min(ppm[-1],a)),max(ppm[0],min(ppm[-1],b))))
    if b-a<=abs(ppm[1]-ppm[0]): return
    try: integrate(ppm,y,a,b)
    except ValueError: return
    checkpoint()
    region=(float(a),float(b))
    matches=[i for i,(l,h) in enumerate(S.regions) if max(0.,min(b,h)-max(a,l)) >= .5*min(b-a,h-l)]
    if matches:
        S.regions[matches[0]]=region
        for prefix in ("lo_","hi_"): S.pop(prefix+S.region_ids[matches[0]],None)
    else: S.regions.append(region); S.region_ids.append(uuid.uuid4().hex)
with tools:
    if mode=='Reference':
        if 'pending_observed_ref' in S: S.observed_ref=S.pop('pending_observed_ref')
        x=st.number_input('Observed ppm',value=None,format='%.4f',key='observed_ref',placeholder='Click a peak or enter ppm')
        if x is not None: st.caption(f'Shift correction: {target-x:+.4f} ppm')
        if st.button('Apply reference',disabled=x is None or not float(ppm[0])<=x<=float(ppm[-1])): reference(x)
        if st.button('Reset reference'): shift_reference(-S.ref,None)
    if mode=='Peak pick':
        a=b=c=st
        if b.button('Clear peaks'): checkpoint(); S.picked=[]
        regional=True

    if mode=='Integrate':

        if st.button('Clear integrals'): checkpoint(); S.regions=[]; S.region_ids=[]; S.overrides={}; S.ref_idx=0
if True:
    with fid_slot:
        st.markdown('**'+sample_name.replace('*','')+'**')
        st.caption('Raw FID')
        fx,fy,yr=fid_envelope(fid,sw)
        f=go.Figure(go.Scatter(x=fx.tolist(),y=fy.tolist(),mode='lines',line=dict(width=1)))
        f.update_layout(height=120,margin=dict(t=4,b=32,l=65,r=10),xaxis=dict(title='Time (s)',range=[0,max((len(fid)-1)/sw,1/sw)]),yaxis=dict(range=yr,nticks=5))
        st.plotly_chart(f,key='fid',config={'displaylogo':False,'displayModeBar':False})
rows=[]
for i,(lo,hi) in enumerate(S.regions):
    try: area=integrate(ppm,y,lo,hi)
    except ValueError: continue
    lines=signal_lines(ppm,y,lo,hi,S.picked); mult,j=classify(lines,obs,[float(np.interp(p,ppm,y)) for p in lines])
    center=float(np.mean(lines)) if lines else (lo+hi)/2
    rows.append(dict(ID=i,ppm=center,Low=lo,High=hi,Area=area,Lines=len(lines),HasPeak=any(lo<=p<=hi for p in S.picked),Multiplicity=mult,J_Hz=j,Solvent= S.solvent_peak is not None and lo<=S.solvent_peak<=hi))
if rows:
    if S.ref_idx>=len(rows): S.ref_idx=0
    with tools:
        if mode=='Integrate':
            a=b=st
            a.selectbox('Set integral — select signal',range(len(rows)),format_func=lambda i:f"{rows[i]['ppm']:.3f} ppm ({rows[i]['High']:.3f}–{rows[i]['Low']:.3f})",key='ref_idx')
            b.number_input('Set integral to (H)',.01,100.,key='ref_h',step=1.)
    refarea=rows[S.ref_idx]['Area']; scale=S.ref_h/refarea if refarea>0 else float('nan')
    for r in rows: r['Integral_H']=r['Area']*scale
with tools:
    if mode=='Peak pick' and S.picked:
        p=st.selectbox('Peak to remove',sorted(S.picked,reverse=True),format_func=lambda p:f'{p:.4f} ppm')
        if st.button('Delete peak'): checkpoint(); S.picked.remove(p); st.rerun()
    if mode=='Integrate' and rows:
        with st.expander('Edit or delete integration regions'):
            by_id={S.region_ids[r['ID']]:r for r in rows}
            ids=list(by_id)
            if S.get('edit_region_id') not in ids: S.edit_region_id=ids[0]
            # Stable widget options and labels, independent of edited bounds.
            labels={rid:f"Signal {S.region_ids.index(rid)+1}" for rid in ids}
            rid=st.selectbox('Edit / delete interval',ids,key='edit_region_id',format_func=lambda v:labels[v],on_change=lambda: S.update(focus_region=S.edit_region_id))
            r=by_id[rid]
            if S.pop('focus_region',None)==rid:
                pad=max((r['High']-r['Low'])*.65,.025)
                low=max(float(ppm[0]),r['Low']-pad); high=min(float(ppm[-1]),r['High']+pad)
                local=y[(ppm>=low)&(ppm<=high)]
                if local.size:
                    ymin=min(0.,float(local.min())); ymax=max(0.,float(local.max())); margin=max((ymax-ymin)*.12,1e-9)
                    S.focus_request=dict(id=uuid.uuid4().hex,x=[high,low],y=[ymin-margin,ymax+margin])
            st.caption(f"{r['ppm']:.4f} ppm")
            l=st.number_input('New low',value=r['Low'],format='%.4f',step=.001,key=f'lo_{rid}')
            h=st.number_input('New high',value=r['High'],format='%.4f',step=.001,key=f'hi_{rid}')
            if (l,h)!=(r['Low'],r['High']):
                try:
                    if not ppm[0]<=l<h<=ppm[-1]: raise ValueError('Enter valid low and high bounds within the spectrum.')
                    integrate(ppm,y,l,h); checkpoint(); S.regions[r['ID']]=(l,h); S.overrides={}; st.rerun()
                except ValueError as e: st.warning(str(e))
            if st.button('Delete interval'):
                checkpoint(); S.regions.pop(r['ID']); S.region_ids.pop(r['ID']); S.overrides={}; st.rerun()

f=go.Figure(go.Scatter(x=ppm.tolist(),y=y.tolist(),mode='lines',marker=dict(size=3,opacity=.12),line=dict(width=1),name='Spectrum'))
height=max(float(np.max(y)),1e-9)
for r in rows:
    lo,hi=r['Low'],r['High']; mask=(ppm>lo)&(ppm<hi); x=np.r_[lo,ppm[mask],hi]; v=np.interp(x,ppm,y)
    f.add_scatter(x=x.tolist(),y=v.tolist(),fill='tozeroy',mode='lines',line=dict(width=0),fillcolor='rgba(30,160,90,.2)',showlegend=False,hoverinfo='skip')
    if mode=='Integrate' and S.region_ids[r['ID']]==S.get('edit_region_id'):
        f.add_vrect(x0=lo,x1=hi,fillcolor='seagreen',opacity=.10,line_width=1,line_color='seagreen',layer='below')
    c=np.cumsum(v[::-1])[::-1]; c=(c-c[-1])/max(np.max(abs(c-c[-1])),1e-12)
    f.add_scatter(x=x.tolist(),y=(height*(.76+.15*c)).tolist(),mode='lines',line=dict(color='green'),showlegend=False,hoverinfo='skip')
    f.add_annotation(x=r['ppm'],y=0,text=f"{r['Integral_H']:.2f} H",showarrow=False,yshift=-12,font=dict(color='green'))
if S.picked:
    f.add_scatter(x=S.picked,y=np.interp(S.picked,ppm,y).tolist(),mode='markers+text',text=[f'{p:.3f}' for p in S.picked],textposition='top center',textfont=dict(color='#111111',size=12),marker=dict(color='orange',size=6),name='Picked peaks')
if mode=='Reference' and S.get('observed_ref') is not None:
    q=float(S.observed_ref)
    if ppm[0]<=q<=ppm[-1]:
        f.add_vline(x=q,line_color='#d97706',line_dash='dash')
        f.add_scatter(x=[q],y=[float(np.interp(q,ppm,y))],mode='markers+text',text=[f'{q:.4f} ppm'],textposition='top center',marker=dict(color='#d97706',size=8),showlegend=False)
select=mode in ('Integrate','Reference','Peak pick'); box=mode=='Integrate' or (mode=='Peak pick' and regional)
full_range=[float(ppm[-1]),float(ppm[0])]
f.update_layout(height=350,margin=dict(t=12,b=45,l=72,r=38),xaxis=dict(title='Chemical shift (ppm)',zeroline=False,range=full_range,minallowed=float(ppm[0]),maxallowed=float(ppm[-1])),yaxis=dict(title='Intensity',range=[float(min(0,np.min(y))-.08*max(np.ptp(y),1e-12)),float(max(0,np.max(y))+.08*max(np.ptp(y),1e-12))]),dragmode='select' if box else 'zoom',selectdirection='h' if mode=='Integrate' else 'any',clickmode='event+select',uirevision=dataset+str(S.get('plot_generation',0)),showlegend=False)
if mode=='Integrate': f.add_scatter(x=ppm[::16].tolist(),y=np.zeros_like(ppm[::16]).tolist(),mode='markers',marker=dict(size=3,opacity=.03),showlegend=False,hoverinfo='skip')
widget=components.declare_component('nmr_spectrum',path=str(Path(__file__).parent/'spectrum_widget'))
interaction='integrate' if mode=='Integrate' else ('region' if mode=='Peak pick' and regional else ('single' if mode=='Peak pick' else ('reference' if mode=='Reference' else ('phase' if mode=='Phase' else 'view'))))
revision=dataset+str(S.get('plot_generation',0))
if True:
    with workspace:
        event=widget(figure=f.to_json(),mode=interaction,revision=revision,reference_offset=S.ref, scroll_request=scroll_request, focus=S.get('focus_request'), can_undo=bool(S.get('undo_stack')),can_redo=bool(S.get('redo_stack')), candidates=[[p,h] for p,h,_ in found],key='spectrum_widget',default=None,phase=dict(can_reverse=saved is None,p0=S.p0,p1=S.p1,real=spec.real.tolist(),imag=spec.imag.tolist(),fraction=((ppm-carrier-S.ref)*obs/sw*(-1 if S.reverse else 1)).tolist(),baseline=(spec.real-y).tolist()) if mode=='Phase' else None)
    if event and event.get('revision')==revision and event.get('mode')==interaction and event.get('id')!=S.last_event:
        S.last_event=event['id']; data=event.get('data',{})
        if event.get('kind') in ('undo','redo'): restore_history(event['kind'])
        if event.get('kind')=='reverse' and interaction=='phase' and saved is None:
            checkpoint(); S.pop('observed_ref',None); S.reverse=not S.reverse; S.ref=0.; S.picked=[]; S.regions=[]; S.region_ids=[]; S.solvent_peak=None; S.overrides={}; S.ref_idx=0; S.plot_generation+=1; st.rerun()
        if event.get('kind')=='phase' and interaction=='phase':
            checkpoint(); S.p0=float(np.clip(data['p0'],-180,180)); S.p1=float(np.clip(data['p1'],-720,720)); st.rerun()
        if event.get('kind')=='box' and interaction in ('integrate','region') and len(data.get('x',[]))==2:
            a,b=sorted(data['x'])
            if interaction=='integrate': add_region(a,b)
            elif len(data.get('y',[]))==2:
                checkpoint(); low,high=sorted(data['y']); S.picked=sorted(set(S.picked+region_peaks(ppm,y,a,b,low,high)),reverse=True)
            st.rerun()
        elif event.get('kind')=='click' and interaction in ('single','reference'):
            p=float(data['peak']) if 'peak' in data else snap(float(data['x']))
            if interaction=='reference':
                S.pending_observed_ref=p; st.rerun()
            if p not in S.picked: checkpoint(); S.picked.append(p); st.rerun()
st.caption(f'{obs:.2f} MHz')
with st.sidebar:
    st.header('Acquisition parameters',anchor=False); st.write(dict(nucleus=nucleus,points=len(fid),SW_Hz=sw,frequency_MHz=obs,carrier_ppm=carrier))
if True:
    with st.container():
        st.markdown('<div id="Review"></div>',unsafe_allow_html=True)
        st.subheader('Review your product signals',anchor=False)
        st.caption('Exclude solvent or impurity signals and review multiplicity and coupling before comparison.')
        if carbon:
            cdf=pd.DataFrame({'ppm':sorted(S.picked,reverse=True)})
            cdf['Solvent']=[S.solvent_peak is not None and abs(p-S.solvent_peak)<.5 for p in cdf.ppm]
            cdf=st.data_editor(cdf,disabled=['ppm'],hide_index=True,column_config={'ppm':st.column_config.NumberColumn('δ (ppm)',format='%.3f')},key='carbon_'+str(S.picked))
            S.comparison_signals=cdf.loc[~cdf.Solvent.astype(bool)].to_dict('records')
            if S.comparison_signals: st.code(f'¹³C NMR ({obs:.0f} MHz, {S.solvent}) δ '+', '.join(f"{r['ppm']:.2f}" for r in S.comparison_signals)+'.',language=None)
        
        # Only integrated, picked proton signals belong in the results.
        result_rows=[dict(r) for r in rows if r['HasPeak'] and np.isfinite(r['Integral_H']) and r['Integral_H']>0]
        peak_df=pd.DataFrame({'ppm':sorted(S.picked,reverse=True)})
        if carbon:
            edited=cdf
        else:
            if result_rows:
                df=pd.DataFrame(result_rows).sort_values('ppm',ascending=False).reset_index(drop=True)
                cols=['ppm','Integral_H','Multiplicity','J_Hz','Solvent']
                view=df[cols].copy()
                view['J_Hz']=view['J_Hz'].fillna('').astype(str)
                edited=st.data_editor(view,disabled=['ppm','Integral_H'],hide_index=True,key='results_'+str(S.regions)+str(S.picked),column_config={
                    'ppm':st.column_config.NumberColumn('δ (ppm)',format='%.3f'),
                    'Integral_H':st.column_config.NumberColumn('Integral (H)',format='%.2f'),
                    'Multiplicity':st.column_config.SelectboxColumn('Multiplicity',options=['s','d','t','q','dd','dt','td','m','br s','unknown'],help='Tentative peak-spacing estimate; confirm or edit.'),
                    'J_Hz':st.column_config.TextColumn('J (Hz)'),
                    'Solvent':st.column_config.CheckboxColumn('Exclude',help='Solvent or impurity: exclude from comparison')})
                valid=edited.loc[[eligible_signal({**r, 'HasPeak': bool(df.iloc[i].get('HasPeak',False)) if pd.notna(df.iloc[i].get('HasPeak',False)) else False}) for i,r in enumerate(edited.to_dict('records'))]]
                S.comparison_signals=valid.to_dict('records')
                if not valid.empty:
                    text=f'¹H NMR ({obs:.0f} MHz, {S.solvent}) δ '+', '.join(f"{r.ppm:.2f} ({r.Multiplicity}, "+(f'J = {r.J_Hz} Hz, ' if r.J_Hz else '')+f'{r.Integral_H:.2f}H)' for r in valid.itertuples())+'.'
                    st.caption('Publication format')
                    st.code(text,language=None)
                for col in cols: df[col]=edited[col].values
                edited=df
            else:
                S.comparison_signals=[]
                edited=pd.DataFrame(columns=['ppm','Integral_H','Multiplicity','J_Hz','Solvent'])
                st.info('Pick peaks and integrate signals to generate analysis results.')
    S.analysis_cache=(rows,peak_df,edited,S.comparison_signals)
rows,peak_df,edited,S.comparison_signals=S.analysis_cache
from comparison_ui import comparison_panel
st.markdown('<div id="Comparison"></div>',unsafe_allow_html=True)
if True:
    comparison = comparison_panel(ppm,y,obs,carbon,S.comparison_signals)
    if comparison: S.comparison_cache=comparison
    if not comparison: S.pop('comparison_cache',None)
comparison=S.get('comparison_cache')
if True:
    st.markdown('<div id="Export"></div>',unsafe_allow_html=True)
    st.header('Export',anchor=False)
    from report import build_report
    combined=build_report(sample_name,obs,nucleus,S.solvent if S.solvent_peak is not None else 'Not assigned',ppm,y,S.picked,rows,S.comparison_signals,comparison[1] if comparison else None,metadata=S.get("acquisition",{}),parameters=dict(PH0=S.p0,PH1=S.p1,Reference_ppm=S.ref,LB_Hz=S.lb,FFT_size=len(ppm),Reverse=S.reverse))
    _,a,_=st.columns([3,2,3])
    with a:
        with st.container(key='export_primary'):
            st.download_button('Export PDF',combined,'NMR_report.pdf',mime='application/pdf',type='primary',icon=':material/download:',use_container_width=True)
    _,b,_=st.columns([3,2,3])
    with b:
        if st.button('New analysis',on_click=reset_uploads,use_container_width=True): go_stage('Upload')
