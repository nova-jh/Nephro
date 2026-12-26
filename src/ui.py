import streamlit as st
from src.core import *
s=st.session_state

@st.cache_data
def load(data=None,sep=','):
    return read(data if data is not None else (ROOT/'data/ckd.csv').read_bytes(),sep)

def reset():
    s.results={}
    s.pop('final',None)

def install(raw):
    if 'classification' not in raw and 'class' not in raw:
        raise ValueError("Cible absente. Nom attendu : classification ou class.")
    target='classification' if 'classification' in raw else 'class'
    df,diag=clean(raw,NUM)
    if not set(df[target].dropna()).issubset({'ckd','notckd'}) or df[target].nunique()!=2:
        raise ValueError("La cible doit contenir ckd et notckd.")
    s.update(raw=raw,df=df,diag=diag,target=target,pos='ckd',nums=[k for k in NUM if k in df],
             drop=[k for k in ['id'] if k in df],dedup=True,cfg=('median',True),pct=20)
    reset()

def xy():
    frame=s.df.drop(columns=[k for k in s.drop if k!=s.target]).dropna(subset=[s.target])
    if s.dedup:
        frame=frame.drop_duplicates()
    x=frame.drop(columns=s.target)
    if not len(x.columns):
        raise ValueError('Conserver au moins une variable.')
    return x,frame[s.target].eq(s.pos).astype(int)

def parts():
    return split(*xy(),s.pct)

def download(df,name,label):
    st.download_button(label,df.to_csv(index=False).encode('utf-8-sig'),name,'text/csv')

def table(df):
    st.dataframe(df,width='stretch')
