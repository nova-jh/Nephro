from src.ui import *
st.caption('Les blancs, ?, N/A et valeurs impossibles sont traités comme absents. Les extrêmes hors de Q1 − 1,5 EIQ à Q3 + 1,5 EIQ restent visibles.')
table(s.diag)
st.write("Doublons hors colonnes exclues",int(s.df.drop(columns=s.drop).duplicated().sum()))
with st.form('options'):
    opts=[k for k in s.df if k!=s.target]
    drop=st.multiselect("Colonnes à retirer",opts,s.drop)
    nums=st.multiselect("Convertir en nombres • les autres champs seront catégoriels",opts,[k for k in s.nums if k in opts])
    dedup=st.checkbox('Supprimer les doublons',s.dedup)
    choices={'median':'Médiane','mean':'Moyenne','most_frequent':'Mode'}
    imp=st.selectbox('Imputation numérique',list(choices),index=list(choices).index(s.cfg[0]),format_func=choices.get)
    scale=st.checkbox('Standardiser les nombres (recommandé pour le MLP)',s.cfg[1])
    st.caption('Catégories • imputation par le mode puis encodage one-hot. Les lignes sans cible sont exclues.')
    if st.form_submit_button("Appliquer et réinitialiser les modèles"):
        if set(drop)==set(opts):
            st.error("Gardez au moins une variable.")
        else:
            s.nums=nums+([s.target] if s.target in s.nums else [])
            s.df,s.diag=clean(s.raw,s.nums)
            s.drop,s.dedup,s.cfg=drop,dedup,(imp,scale)
            reset()
            st.rerun()
a,b,c,d=parts()
tr=prep(a,*s.cfg).fit(a)
x,y=xy()
out=pd.DataFrame(tr.transform(x),columns=tr.get_feature_names_out(),index=x.index)
out[s.target]=s.df.loc[x.index,s.target]
st.subheader("Avant")
table(s.raw.head())
st.subheader("Après")
st.caption(f"Paramètres estimés sur les {len(a)} patients d’apprentissage uniquement. Test réservé • {s.pct} %.")
table(out)
download(out,'nettoye.csv','Télécharger le CSV nettoyé')
