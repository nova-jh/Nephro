from src.ui import *
from sklearn.metrics import roc_curve,precision_recall_curve
from sklearn.inspection import permutation_importance
import joblib,altair as alt
if not s.results:
    st.info("Entraînez un modèle dans Modélisation.")
    st.stop()
a,b,c,d=parts()
t=st.slider("Seuil positif",0.,1.,.5,.01)
st.caption('Le seuil modifie les décisions. Les courbes et l’AUC utilisent toutes les probabilités. Évitez de choisir le seuil en maximisant les résultats du test.')
table(pd.DataFrame({k:{**metrics(d,v['p'],t),'AUC CV':f"{v['cv']:.3f} ± {v['std']:.3f}"} for k,v in s.results.items()}).T)
name=st.selectbox('Modèle à examiner',list(s.results))
r=s.results[name]
pipe=r['pipe']
p=r['p']
st.subheader('Matrice de confusion')
table(pd.DataFrame(confusion_matrix(d,p>=t,labels=[0,1]),index=['Réel −','Réel +'],columns=['Prédit −','Prédit +']))
left,right=st.columns(2)
f,h,_=roc_curve(d,p)
pr,re,_=precision_recall_curve(d,p)
for col,title,x,y,u,v in [(left,'ROC','Taux de faux positifs','Sensibilité',f,h),(right,'Précision-rappel','Rappel','Précision',re,pr)]:
    curve=pd.DataFrame({x:u,y:v,'ordre':range(len(u))})
    col.altair_chart(alt.Chart(curve,title=title).mark_line(point=True).encode(x=alt.X(x+':Q',scale=alt.Scale(domain=[0,1])),y=alt.Y(y+':Q',scale=alt.Scale(domain=[0,1])),order='ordre:Q',tooltip=[x+':Q',y+':Q']),width='stretch')
st.subheader('Importance des variables')
if hasattr(pipe[-1],'feature_importances_'):
    st.caption('Réduction d’impureté après encodage • 12 premières')
    st.bar_chart(pd.Series(pipe[-1].feature_importances_,index=pipe[0].get_feature_names_out(),name='Importance').nlargest(12),horizontal=True)
if st.button("Calculer par permutation • 5 répétitions"):
    with st.spinner('Permutation sur le test'):
        imp=permutation_importance(pipe,b,d,n_repeats=5,random_state=42,scoring='accuracy')
        table(pd.DataFrame({'Perte moyenne d’exactitude':imp.importances_mean,'Écart-type':imp.importances_std},index=b.columns).sort_values('Perte moyenne d’exactitude',ascending=False))
if st.button("Retenir et enregistrer ce modèle",type='primary'):
    x,y=xy()
    bundle=dict(pipe=pipe,threshold=t,positive=s.pos,negative=s.df.loc[y[y==0].index[0],s.target],fields=schema(x),name=name)
    joblib.dump(bundle,ROOT/'models/final.joblib',compress=3)
    s.final=bundle
if 'final' in s:
    st.success(f"Enregistré • {s.final['name']} · seuil {s.final['threshold']:.2f}")
    st.download_button('Télécharger le modèle et son prétraitement',(ROOT/'models/final.joblib').read_bytes(),'final.joblib')
