from pathlib import Path
from io import BytesIO
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
NUM = 'age bp bgr bu sc sod pot hemo pcv wc rc'.split()
CAT = 'sg al su rbc pc pcc ba htn dm cad appet pe ane'.split()
ALG = dict(zip(['Arbre','Forêt','AdaBoost','Gradient boosting','MLP'],
               [DecisionTreeClassifier,RandomForestClassifier,AdaBoostClassifier,GradientBoostingClassifier,MLPClassifier]))
CV = StratifiedKFold(5,shuffle=True,random_state=42)

def read(data,sep):
    df = pd.read_csv(BytesIO(data),sep=sep,dtype=str,keep_default_na=False)
    df.columns = df.columns.str.strip().str.lower()
    if df.empty or df.shape[1]<2 or not df.columns.is_unique:
        raise ValueError("CSV vide ou séparateur incorrect.")
    return df

def clean(df,nums):
    out = pd.DataFrame(index=df.index)
    rows = []
    for c,s in df.items():
        v = s.str.strip().str.lower()
        fmt = (v!=s).sum()
        v = v.replace(['','?','na','n/a','nan','null'],np.nan)
        missing = v.isna().sum()
        bad = extreme = 0
        if c in nums or c in ('sg','al','su'):
            x = pd.to_numeric(v.str.replace(',','.',regex=False),errors='coerce').astype(float)
            fmt += (x.isna() & v.notna()).sum()
            invalid = x.isin([np.inf,-np.inf]) | (x<0)
            if c in NUM+['sg']:
                invalid |= x.eq(0)
            if c=='age':
                invalid |= x.gt(125)
            if c in ('al','su'):
                invalid |= x.gt(5)
            bad = invalid.sum()
            x = x.mask(invalid)
            q,r = x.quantile([.25,.75])
            extreme = ((x<q-1.5*(r-q))|(x>r+1.5*(r-q))).sum() if c in nums else 0
            v = x if c in nums else x.map(lambda a:format(a,'g'),na_action='ignore')
        out[c] = v
        rows.append([c,missing,round(100*missing/len(df),2),fmt,bad,extreme])
    return out,pd.DataFrame(rows,columns=['Champ','Absents','%','Format','Impossibles','Hors EIQ'])

def split(x,y,pct):
    a,b,c,d = train_test_split(x,y,test_size=pct/100,stratify=y,random_state=42)
    if c.value_counts().min()<5 or d.nunique()!=2:
        raise ValueError("Il faut au moins cinq exemples de chaque classe en apprentissage et les deux classes en test.")
    return a,b,c,d

def prep(x,strategy,scale):
    n = list(x.select_dtypes('number'))
    cat = [k for k in x if k not in n]
    return ColumnTransformer([
        ('num',make_pipeline(SimpleImputer(strategy=strategy,keep_empty_features=True),
                             StandardScaler() if scale else 'passthrough'),n),
        ('cat',make_pipeline(SimpleImputer(strategy='most_frequent',keep_empty_features=True),
                             OneHotEncoder(handle_unknown='ignore',sparse_output=False)),cat)
    ],verbose_feature_names_out=False)

def train(cfg,parts,name,params,grid=None):
    a,b,c,d = parts
    pipe = make_pipeline(prep(a,*cfg),ALG[name](random_state=42,**params))
    details = None
    if grid:
        prefix = pipe.steps[-1][0]+'__'
        search = GridSearchCV(pipe,{prefix+k:v for k,v in grid.items()},cv=CV,scoring='roc_auc',error_score='raise').fit(a,c)
        pipe = search.best_estimator_
        i = search.best_index_
        res = search.cv_results_
        mean,std = res['mean_test_score'][i],res['std_test_score'][i]
        details = {k.removeprefix(prefix):v for k,v in search.best_params_.items()}
    else:
        scores = cross_val_score(pipe,a,c,cv=CV,scoring='roc_auc',error_score='raise')
        mean,std = scores.mean(),scores.std()
        pipe.fit(a,c)
    # Les mêmes décisions au seuil 0,50 sont utilisées pour toutes les métriques.
    # predict() choisit parfois la classe 0 en cas d’égalité exacte de probabilités.
    p_train=pipe.predict_proba(a)[:,1]
    p_test=pipe.predict_proba(b)[:,1]
    return dict(pipe=pipe,p=p_test,fit=float(np.mean((p_train>=.5)==c)),
                test=float(np.mean((p_test>=.5)==d)),cv=mean,std=std,best=details or params,grid=grid)

def metrics(y,p,t):
    tn,fp,fn,tp = confusion_matrix(y,p>=t,labels=[0,1]).ravel()
    return {'Exactitude':(tn+tp)/len(y),'Précision':tp/max(1,tp+fp),'Rappel':tp/(tp+fn),
            'Spécificité':tn/(tn+fp),'F1':2*tp/(2*tp+fp+fn),'AUC':roc_auc_score(y,p)}

def schema(x):
    fields = {}
    for k,v in x.items():
        if v.dropna().empty:
            raise ValueError(f"Supprimer la colonne vide {k}.")
        fields[k] = (float(v.min()),float(v.max()),float(v.median())) if pd.api.types.is_numeric_dtype(v) else v.dropna().value_counts().index.tolist()
    return fields

def predict(bundle,x):
    p = bundle['pipe'].predict_proba(x)[:,1]
    return x.assign(prédiction=np.where(p>=bundle['threshold'],bundle['positive'],bundle['negative']),probabilité=p)
