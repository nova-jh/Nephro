import json, platform, hashlib, argparse
from importlib.metadata import version
from src.core import *
from sklearn.inspection import permutation_importance
import joblib

raw=read((ROOT/'data/ckd.csv').read_bytes(),',')
df,q=clean(raw,NUM)
frame=df.drop(columns='id').dropna(subset=['classification']).drop_duplicates()
x=frame.drop(columns='classification')
y=frame.classification.eq('ckd').astype(int)
parts=split(x,y,20)
a,b,c,d=parts
defaults=[dict(max_depth=5,min_samples_leaf=1),dict(n_estimators=100,max_features='sqrt'),
          dict(n_estimators=50,learning_rate=1.),dict(n_estimators=100,learning_rate=.1),
          dict(hidden_layer_sizes=(32,),activation='relu',learning_rate_init=.001,alpha=.0001,max_iter=800)]
grids=[dict(max_depth=[3,6,None],min_samples_leaf=[1,4]),dict(n_estimators=[50,100],max_features=['sqrt',.5]),
       dict(n_estimators=[30,80],learning_rate=[.1,1.]),dict(n_estimators=[50,100],learning_rate=[.05,.1]),
       dict(hidden_layer_sizes=[(32,),(32,16)],alpha=[.0001,.01])]
out={
 'source':'https://doi.org/10.24432/C5G020','dataset_sha256':hashlib.sha256((ROOT/'data/ckd.csv').read_bytes()).hexdigest(),
 'dataset_shape':list(raw.shape),'feature_count':x.shape[1],'class_counts':df.classification.value_counts().to_dict(),
 'class_percentages':(df.classification.value_counts(normalize=True)*100).to_dict(),
 'missing_cells_after_cleaning':int(df.isna().sum().sum()),'diagnostics':q.to_dict('records'),
 'missing_by_field':df.isna().sum().to_dict(),'duplicates_excluding_id':int(df.drop(columns='id').duplicated().sum()),
 'numerical':NUM,'categorical':CAT,
 'class_medians':df.groupby('classification')[NUM].median().to_dict('index'),
 'numeric_summary':df[NUM].describe().to_dict(),
 'correlations':df[NUM].corr().to_dict(),
 'split':{'seed':42,'train_size':len(a),'test_size':len(b),'train_labels':c.value_counts().to_dict(),'test_labels':d.value_counts().to_dict(),'cv_folds':5,'cv_scoring':'roc_auc'},
 'preprocessing':{'numerical_imputation':'median','scale':True,'categorical_imputation':'most_frequent','encoding':'one-hot','transformed_features':list(prep(a,'median',True).fit(a).get_feature_names_out())},
 'versions':{k:version(k) for k in ['pandas','numpy','scikit-learn','scipy','streamlit','altair','joblib']},
 'python':platform.python_version(),
 'models':{},'grids':dict(zip(ALG,grids)),
}
def result(r):
 return {'manual_or_best_params':r['best'],'accuracy_train':r['fit'],'accuracy_test':r['test'],'cv_mean_auc':r['cv'],'cv_std_auc':r['std'],
 'metrics':metrics(d,r['p'],.5),'confusion_matrix_tn_fp_fn_tp':confusion_matrix(d,r['p']>=.5,labels=[0,1]).ravel().tolist()}
for i,k in enumerate(ALG):
 r=train(('median', True),parts,k,defaults[i])
 out['models'][k]=result(r)
 print(k,out['models'][k],flush=True)
 if i<2:
  rr=train(('median',True),parts,k,{**defaults[i],'class_weight':'balanced'})
  out['models'][k+' pondéré']=result(rr)
 if k=='Forêt':
  out['final']={'name':k,'threshold':.5,'reason':'Forest retained for continuity with presentation and demonstration; good CV and AUC, no false positives and one false negative. Not necessarily objectively strongest; no test-optimized threshold.',
  'impurity_importance':dict(zip(r['pipe'][0].get_feature_names_out(),r['pipe'][-1].feature_importances_.tolist())),
  'permutation_importance':dict(zip(b.columns,permutation_importance(r['pipe'],b,d,random_state=42,n_repeats=5,scoring='accuracy').importances_mean.tolist()))}
  bundle=dict(pipe=r['pipe'],threshold=.5,positive='ckd',negative='notckd',fields=schema(x),name=k)
  joblib.dump(bundle,ROOT/'models/exemple.joblib',compress=3)
  sample=read((ROOT/'data/patients.csv').read_bytes(),',')
  p=predict(bundle,clean(sample,NUM)[0])
  out['batch_examples']=p[['prédiction','probabilité']].to_dict('records')
  # Actual complete examples from the dataset, selected only for showing how the form works.
  valid=x.dropna()
  p=predict(bundle,valid)
  out['form_examples']={}
  for lab in ['ckd','notckd']:
   sub=p[p.prédiction==lab].iloc[0]
   out['form_examples'][lab]={'row':{k:sub[k] for k in x.columns},'probability':sub.probabilité}
# Demonstrate one actual grid search; test is reserved throughout.
r=train(('median', True),parts,'Arbre',defaults[0],grids[0])
out['tree_grid_demo']=result(r)
# Use actual verify and screenshot evidence otherwise.
import pathlib
parser=argparse.ArgumentParser(description='Réexécuter les mesures sur le jeu intégré.')
parser.add_argument('--output', type=pathlib.Path, default=ROOT/'reports/metrics.json')
dest=parser.parse_args().output
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out,ensure_ascii=False,indent=2,default=lambda obj: obj.item() if isinstance(obj,np.generic) else str(obj)))
print('Written',dest,flush=True)
