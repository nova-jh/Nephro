from src.ui import *
st.set_page_config(page_title="Néphro • Atelier ML",layout="wide")
titles=['Données','Visualisation','Nettoyage','Modélisation','Évaluation','Prédiction']
files=['Donnees','Visualisation','Nettoyage','Modelisation','Evaluation','Prediction']
if 'raw' not in s:
    install(load())
st.sidebar.title('Néphro · ML')
pg=st.navigation([st.Page(f'pages/{i}_{files[i-1]}.py',title=t) for i,t in enumerate(titles,1)])
st.sidebar.divider()
st.sidebar.caption(f"{len(s.df)} patients  ·  {len(s.results)} modèles")
st.sidebar.caption(f"Classe positive  ·  {s.pos}")
st.caption('OUTIL PÉDAGOGIQUE   /   Ne remplace pas un avis médical.')
st.title(pg.title)
try:
    pg.run()
except Exception as exc:
    st.error(f"Opération impossible. Vérifiez le fichier et les paramètres. {exc}")
