from src.ui import *
import joblib
choices=(['Session'] if 'final' in s else [])+[f.name for f in (ROOT/'models').glob('*.joblib')]
if not choices:
    st.info("Enregistrez un modèle dans Évaluation.")
    st.stop()
source=st.selectbox('Modèle',choices)
st.caption('Seuls les fichiers locaux de confiance du dossier models doivent être utilisés. Un fichier joblib inconnu peut exécuter du code.')
bundle=s.final if source=='Session' else joblib.load(ROOT/'models'/source)
fields=bundle['fields']
st.write(f"{bundle['name']} · classe positive {bundle['positive']} · seuil {bundle['threshold']:.2f}")
labels=dict(age='Âge',bp='Pression artérielle',sg='Densité urinaire',al='Albumine',su='Sucre',rbc='Globules rouges (urines)',pc='Cellules de pus',pcc='Amas de pus',ba='Bactéries',bgr='Glycémie',bu='Urée sanguine',sc='Créatinine sérique',sod='Sodium',pot='Potassium',hemo='Hémoglobine',pcv='Hématocrite',wc='Globules blancs',rc='Globules rouges',htn='Hypertension',dm='Diabète',cad='Maladie coronarienne',appet='Appétit',pe='Œdème des pieds',ane='Anémie')
nums=[k for k,v in fields.items() if isinstance(v,tuple)]
with st.form('patient'):
    cols=st.columns(3)
    row={}
    for i,(k,v) in enumerate(fields.items()):
        label=labels.get(k,k)+' · '+k
        col=cols[i%3]
        row[k]=col.number_input(label,v[0],v[1],v[2],format='%.3f') if k in nums else col.selectbox(label,v)
    submit=st.form_submit_button("Prédire",type="primary")
if submit:
    if None in row.values():
        st.warning("Complétez tous les champs.")
    else:
        prob=predict(bundle,pd.DataFrame([row])).probabilité.iloc[0]
        if prob>=bundle['threshold']:
            st.error(f"🔴 POSITIF · probabilité de la classe positive {prob:.1%}")
        else:
            st.success(f"🟢 NÉGATIF · probabilité de la classe positive {prob:.1%}")
st.subheader("Prédiction par lot")
download(pd.DataFrame([row]),"format.csv","Télécharger le format attendu")
f=st.file_uploader("CSV sans cible",type="csv")
sep=st.radio('Séparateur',[',',';','Tabulation'],horizontal=True)
if f:
    raw=load(f.getvalue(),'\t' if sep=='Tabulation' else sep)
    missing=set(fields)-set(raw)
    if missing:
        st.error("Colonnes absentes • "+', '.join(sorted(missing)))
        st.stop()
    x,_=clean(raw[list(fields)],nums)
    if x.isna().all(axis=1).any():
        st.error('Une ligne ne contient aucune mesure exploitable.')
        st.stop()
    if x.isna().any().any():
        st.warning("Champs vides ou invalides • imputation avec les paramètres d’apprentissage.")
    for k in set(fields)-set(nums):
        if not x[k].dropna().isin(fields[k]).all():
            st.error(f"Modalité inconnue dans {k}. Valeurs admises • {fields[k]}")
            st.stop()
    result=predict(bundle,x)
    out=raw.assign(prédiction=result.prédiction,probabilité=result.probabilité)
    table(out)
    download(out,"predictions.csv","Télécharger les prédictions")
