from pathlib import Path
import json, calendar
import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb

st.set_page_config(page_title="Road Safety | UPNM", layout="wide")
root = Path(__file__).parent
def read(name):
    return json.loads((root/name).read_text())
def csv(name, **kw):
    return pd.read_csv(root/name, **kw)
@st.cache_resource
def load():
    model = xgb.XGBClassifier()
    model.load_model(str(root/'model.json'))
    model.set_params(device='cpu')
    return model
model=load()
m=read('metrics.json')
labels=['Fatal','Serious','Slight']
options=read('labels.json')
def cards(items):
    for col,(name,value) in zip(st.columns(len(items)),items):
        col.metric(name,value,border=True)
st.sidebar.title('Road Safety')
st.sidebar.caption('UPNM  /  TPD3753  /  Track A')
page=st.sidebar.radio('Explore',['Live prediction','Overview','Evaluation','Error analysis','CPU vs GPU','Scalability'])
st.sidebar.divider()
st.sidebar.write('**Weighted XGBoost**')
st.sidebar.caption('Great Britain • 2021–2025 • Police-reported injury collisions')
st.title(page)
if page=='Live prediction':
    st.caption('Estimate severity for a reported collision. Change the conditions and run the model.')
    a,b=st.columns([1.45,1])
    with a, st.form('inputs'):
        l,r=st.columns(2)
        def pick(col,i,title,index):
            return col.selectbox(title,options[i],index=index)
        vals=[pick(l,0,'Road type',3),pick(l,1,'Weather',1),pick(l,2,'Lighting',1),pick(l,3,'Surface',1),pick(r,4,'Day',1)]
        junction=pick(l,6,'Junction',1)
        vals.extend([options[5][[0,1,1,1,2,1,3,4,5,6,0][options[6].index(junction)]],junction])
        speed=r.selectbox('Speed limit (mph)',[10,20,30,40,50,60,70],index=2)
        hour=r.slider('Hour',0,23,12)
        month=r.selectbox('Month',range(1,13),format_func=lambda i:calendar.month_name[i],index=5)
        run=st.form_submit_button('Predict severity',type='primary')
    with b:
        if run:
            # Same one-hot order as the fitted encoder, then three numerical fields.
            x=[int(v==c) for v,cs in zip(vals,options) for c in cs]+[speed,hour,month]
            assert len(x)==57
            p=model.predict_proba(np.array([x],dtype=np.float32))[0]
            st.metric('Predicted severity',labels[p.argmax()],border=True)
            for name,s in zip(labels,p):
                st.progress(float(s),text=f'{name}  {s:.1%}')
        else:
            st.info('Select Predict severity to score this scenario.')
        st.caption('Class-weighted scores are uncalibrated. For classroom use only. This model cannot estimate whether a collision will occur.')
elif page=='Overview':
    cards([('Collisions',f"{m['total_records']:,}"),('Inputs',10),('Encoded features',57)])
    st.subheader('Severity distribution')
    st.bar_chart(pd.Series(m['class_counts'],name='Records'))
    st.table(pd.DataFrame({'Period':['2021–2023','2024','2025'],'Purpose':['Training','Validation','Testing'],'Records':[m[k] for k in ['train','validation','test']]}))
elif page=='Evaluation':
    st.caption('CPU Histogram • 2025 test set • 101,525 collisions')
    cards([('Accuracy',f"{m['accuracy']:.2%}"),('Macro F1',f"{m['macro_f1']:.4f}"),('Macro ROC AUC',f"{m['roc_auc']:.4f}")])
    report=csv('classification_report.csv',index_col=0).loc[labels]
    st.table(report.round(4))
    st.bar_chart(report.drop(columns='support'),stack=False)
elif page=='Error analysis':
    cm=csv('confusion_matrix.csv',index_col=0)
    st.subheader('Confusion matrix')
    st.caption('Rows show actual severity. Columns show predicted severity.')
    st.table(cm)
    st.warning(f"{cm.loc['Serious','Slight']:,} of {cm.loc['Serious'].sum():,} serious collisions were classified as slight.")
    st.write('Of all predictions labelled fatal, only 3.62% were correct. The model identified 50.10% of actual fatal cases.')
elif page=='CPU vs GPU':
    st.caption('Weighted Histogram on both devices • median of three runs • Intel Xeon and Tesla T4')
    df=csv('benchmark_summary.csv')
    df=df[df.model!='GPU Stress']
    full=df[df.rows==311349].set_index('model')
    c,g=full.loc['CPU Histogram'],full.loc['GPU Histogram']
    cards([('CPU training',f'{c.training_s:.2f} s'),('GPU training',f'{g.training_s:.2f} s'),('Speedup',f'{c.training_s/g.training_s:.2f}×')])
    st.table(full[['accuracy','macro_f1','training_s','inference_s','peak_ram_mib','peak_vram_mib']].T.round(4))
    metric=st.selectbox('Compare by training size',['training_s','inference_s','macro_f1','peak_ram_mib'])
    st.line_chart(df.pivot(index='rows',columns='model',values=metric))
    st.caption('CPU Exact results were unavailable for this comparison.')
else:
    st.caption('GPU stress test • one run per size • repeated training records')
    df=csv('benchmark_summary.csv')
    df=df[df.model=='GPU Stress'].set_index('rows')
    metric=st.selectbox('Measure',['training_s','peak_vram_mib','training_rows_per_s','peak_ram_mib'])
    st.line_chart(df[metric])
    st.table(df[['training_s','peak_vram_mib','training_rows_per_s']].round(2))
    st.caption('The largest run used 10 million rows created by repeating training data. It measures computing capacity only.')
st.divider()
st.caption('Source • UK Department for Transport, Road Safety Open Data • UPNM academic demonstration')
