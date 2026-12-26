from src.ui import *
st.write("Insuffisance rénale chronique · [Source UCI](https://doi.org/10.24432/C5G020)")
with st.expander("Changer de fichier"):
    f=st.file_uploader("CSV avec cible classification ou class",type="csv")
    sep=st.radio("Séparateur",[",",";","\\t"],horizontal=True)
    if st.button("Importer"):
        if not f:
            st.warning("Sélectionnez un CSV.")
        else:
            install(load(f.getvalue(),sep.replace('\\t','\t')))
            st.rerun()
    if st.button("Restaurer les données UCI"):
        install(load())
        st.rerun()
df=s.df
opts=[k for k in df if df[k].nunique()==2]
a,b,c=st.columns(3)
a.metric('Patients',len(df))
b.metric('Colonnes',len(df.columns))
c.metric('Cellules manquantes',int(df.isna().sum().sum()))
t=st.selectbox("Cible binaire",opts,index=opts.index(s.target))
vals=list(df[t].dropna().unique())
p=st.selectbox('Classe positive',vals,index=vals.index(s.pos) if s.pos in vals else 0)
if (t,p)!=(s.target,s.pos):
    s.target,s.pos=t,p
    s.drop=[k for k in ['id','classification','class'] if k in df and k!=t]
    reset()
    st.rerun()
counts=df[t].value_counts(dropna=False)
table(pd.DataFrame({'Effectif':counts,'%':100*counts/len(df)}))
st.subheader('Extrait brut')
table(s.raw.head(10))
st.subheader('Profil après harmonisation des formats')
table(pd.DataFrame({'Type':['Numérique' if k in s.nums else 'Catégorielle' for k in df]},index=df.columns).join(df.describe(include='all').T.astype(str)))
