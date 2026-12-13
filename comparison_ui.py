import io, hashlib
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from matplotlib.figure import Figure
from chemdraw import parse,simulate,match
from validation import assess

def comparison_panel(ppm,y,obs,carbon,signals):
    st.header('ChemDraw comparison',anchor=False)
    
    method=st.radio('Prediction input',['Paste text','Upload PDF'],horizontal=True)
    raw=''
    with st.form('cd_import_form'):
        if method=='Paste text': raw=st.text_area('ChemDraw prediction protocol',value=st.session_state.get('cd_raw_saved',''),height=180)
        else:
            f=st.file_uploader('ChemDraw PDF',type=['pdf'],key='cd_pdf')
            if f:
                try:
                    from pypdf import PdfReader
                    raw='\n'.join(p.extract_text(extraction_mode='layout') or '' for p in PdfReader(io.BytesIO(f.getvalue())).pages)
                except Exception as e: st.error(f'PDF extraction failed: {e}')
        submitted=st.form_submit_button('Import & Compare')
    if submitted:
        if not raw.strip(): st.warning('Enter prediction text or upload a PDF.'); return
        st.session_state.cd_raw_saved=raw
        st.session_state.cd_import=hashlib.sha256(raw.encode()).hexdigest()[:16]
    raw=st.session_state.get('cd_raw_saved','')
    token=hashlib.sha256(raw.encode()).hexdigest()[:16]
    if not raw.strip() or st.session_state.get('cd_import')!=token: return
    try:
        c,rows,warnings=parse(raw)
        if c!=carbon: st.error('Prediction nucleus does not match the experimental spectrum.'); return
        for w in warnings: st.warning(w)
        st.caption('Identical predicted shifts are grouped provisionally. Splitting is a first-order approximation; equal-shift partners are omitted. Carbon peak heights are illustrative.')
        df=pd.DataFrame(rows)
        if carbon: df=df[['ppm','count','atom_type']]
        df=st.data_editor(df,hide_index=True,key='cd_edit_'+token,column_config={'ppm':st.column_config.NumberColumn('δ (ppm)'), 'count':st.column_config.NumberColumn('C count' if carbon else 'H count',min_value=1,step=1),'splitting':st.column_config.TextColumn('Couplings used (Hz, repeated per H)',help='Edit repeated J values to change simulated splitting.')})
        pred=df.to_dict('records')
        grid=np.linspace(min(min(ppm),df.ppm.min()-.5),max(max(ppm),df.ppm.max()+.5),max(32000,len(ppm)))
        sim=simulate(grid,pred,obs,carbon)
        offset=1.2
        exp=y/max(np.max(abs(y)),1e-12); sim=sim/max(np.max(abs(sim)),1e-12)
        fig=go.Figure(); fig.add_scatter(x=ppm,y=exp+offset,name='Experimental'); fig.add_scatter(x=grid,y=sim,name='ChemDraw'); fig.update_layout(xaxis=dict(autorange='reversed',title='δ (ppm)'),yaxis_title='Normalized intensity',height=440); st.plotly_chart(fig,key='cd_plot')
        with st.expander('Advanced comparison settings'):
            tol=st.number_input('Maximum matching difference (ppm)',min_value=.01,value=5. if carbon else .5,key='cd_tol_'+str(carbon))
            auto=dict(match(signals,pred,tol)); pairs=[]; used=set()
            if signals:
                for i,e in enumerate(signals):
                    opts=[-1]+list(range(len(pred))); j=st.selectbox(f"Experimental {e['ppm']:.3f} ppm",opts,index=opts.index(auto.get(i,-1)),format_func=lambda j:'Unmatched' if j==-1 else f"{pred[j]['ppm']:.3f} ppm",key=f'cd_match_{token}_{i}_{e["ppm"]}_{tol}')
                    if j>=0:
                        if j in used: st.warning('Duplicate prediction assignment ignored.'); continue
                        pairs.append((i,j)); used.add(j)
        with st.expander('Validation tolerances'):
            ht=st.number_input('Relative H error (%)',min_value=0.,value=10.,disabled=carbon)
            jt=st.number_input('J difference (Hz)',min_value=0.,value=1.,disabled=carbon)
        results,scale=assess(signals,pred,pairs,tol,carbon,ht,jt)
        report=pd.DataFrame(results)
        def color(v):
            return 'color: #18783e' if v=='Consistent' else 'color: #b76b00' if v=='Review required' else 'color: #c62828' if str(v).startswith('Unmatched') else ''
        status_cols=[c for c in report if c.endswith('status') or c=='Status']
        st.dataframe((report.style.map(color,subset=status_cols) if hasattr(report.style,"map") else report.style.applymap(color,subset=status_cols)) if status_cols else report,hide_index=True)
        errors=np.array([r['Δ ppm'] for r in results if 'Δ ppm' in r]); summary=f'Assigned {len(pairs)} / {len(pred)} predicted; {len(signals)-len(pairs)} unmatched experimental; {len(pred)-len(pairs)} unmatched predicted.'
        if len(errors): summary+=f' MAE {np.mean(abs(errors)):.3f} ppm; RMSE {np.sqrt(np.mean(errors**2)):.3f} ppm.'
        st.caption(summary)
        if scale is not None: st.caption(f'Integration normalization factor: {scale:.4g}. Original integrals retained; based on assigned signals only.')
        interpretation=[]
        for col in status_cols:
            vals=report[col].tolist(); good=vals.count('Consistent'); review=vals.count('Review required')
            interpretation.append(f'{col}: {good} consistent, {review} require review.' if good+review else f'{col}: insufficient comparable data.')
        interpretation.append('Agreement supports but does not establish structural identity. Review unmatched signals and prediction uncertainty.')
        st.subheader('Interpretation',anchor=False)
        for line in interpretation: st.write(line)
        if not signals: st.info('Pick experimental peaks'+(' and integrate them' if not carbon else '')+' to enable matching.')
        return report,dict(rows=results,summary=summary,interpretation=interpretation,exp=exp,grid=grid,sim=sim)
    except Exception as e: st.error(f'Comparison failed: {e}')
    return False
