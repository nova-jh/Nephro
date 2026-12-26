from src.ui import *
pct=st.slider("Part de test (%)",10,40,s.pct,5)
if pct!=s.pct:
    s.pct=pct
    reset()
    st.rerun()
a,b,c,d=parts()
st.caption(f"Découpage stratifié fixe · {len(a)} apprentissage / {len(b)} test · graine 42. Changer la proportion efface les résultats.")
name=st.selectbox("Algorithme",list(ALG))
defaults=[dict(max_depth=5,min_samples_leaf=1),dict(n_estimators=100,max_features='sqrt'),
          dict(n_estimators=50,learning_rate=1.),dict(n_estimators=100,learning_rate=.1),
          dict(hidden_layer_sizes=(32,),activation='relu',learning_rate_init=.001,alpha=.0001,max_iter=800)]
grids=[dict(max_depth=[3,6,None],min_samples_leaf=[1,4]),dict(n_estimators=[50,100],max_features=['sqrt',.5]),
       dict(n_estimators=[30,80],learning_rate=[.1,1.]),dict(n_estimators=[50,100],learning_rate=[.05,.1]),
       dict(hidden_layer_sizes=[(32,),(32,16)],alpha=[.0001,.01])]
idx=list(ALG).index(name)
p=defaults[idx]
# Évite des paramètres différents entre l'interface et l'évaluation reproductible.
if idx==0:
    p.update(max_depth=st.slider("Profondeur maximale",1,40,5),min_samples_leaf=st.slider("Minimum par feuille",1,30,1))
elif idx==1:
    m=a.shape[1]
    # Une borne conservatrice, sans ajuster le prétraitement avant la CV.
    p.update(n_estimators=st.slider("Arbres",10,400,100,10),max_features=st.selectbox("Variables par nœud",['sqrt','log2']+list(range(1,m+1))))
elif idx in [2,3]:
    p.update(n_estimators=st.slider("Itérations",10,300,p['n_estimators'],10),learning_rate=st.number_input("Taux",.001,2.,p['learning_rate'],format="%.3f"))
else:
    layers=st.slider("Couches cachées",1,4,1)
    p.update(hidden_layer_sizes=tuple(st.slider(f"Neurones • couche {i+1}",2,128,32) for i in range(layers)),
             activation=st.selectbox("Activation",['relu','tanh','logistic']),
             learning_rate_init=st.number_input('Taux initial',.00001,.1,.001,format='%.5f'),
             alpha=st.number_input('Régularisation α',0.,1.,.0001,format='%.5f'))
st.caption('Grille automatique • les paramètres ci-dessous remplacent les réglages manuels correspondants. Critère AUC, 5 plis stratifiés.')
st.code(str(grids[idx]))
left,mid,right=st.columns(3)
one=left.button("Entraîner",type="primary")
auto=mid.button("Optimiser par grille")
allfive=right.button("Comparer les cinq")
if one or auto or allfive:
    for i,k in enumerate(ALG):
        if not allfive and k!=name:
            continue
        with st.spinner('Validation • '+k):
            r=train(s.cfg,(a,b,c,d),k,defaults[i],grids[i] if auto else None)
            s.results[k]=r
            s.pop('final',None)
            if i<2:
                params={**defaults[i],**r['best'],'class_weight':'balanced'}
                s.results[k+' pondéré']=train(s.cfg,(a,b,c,d),k,params)
if s.results:
    table(pd.DataFrame({k:{'Exactitude train':v['fit'],'Exactitude test':v['test'],'Rappel test':metrics(d,v['p'],.5)['Rappel'],'AUC CV':f"{v['cv']:.3f} ± {v['std']:.3f}"} for k,v in s.results.items()}).T)
    st.caption("Un score d’apprentissage nettement supérieur au test suggère un surapprentissage. Deux scores faibles peuvent indiquer un sous-apprentissage.")
    for k,v in s.results.items():
        st.write(k+' · '+('Meilleur réglage' if v['grid'] else 'Réglage manuel'),str(v['best']))
