from src.core import *
import joblib
raw=read((ROOT/'data/ckd.csv').read_bytes(),',')
df,q=clean(raw,NUM)
x=df.drop(columns=['classification','id'])
y=df.classification.eq('ckd').astype(int)
assert x.shape==(400,24) and y.sum()==250
parts=split(x,y,20)
for name in ALG:
    r=train(('median',True),parts,name,{'max_iter':600} if name=='MLP' else {},{'max_depth':[3,6]} if name=='Arbre' else None)
    print(name,metrics(parts[-1],r['p'],.5),flush=True)
    if name=='Forêt':
        bundle=dict(pipe=r['pipe'],threshold=.5,positive='ckd',negative='notckd',fields=schema(x),name=name)
        path=ROOT/'models/exemple.joblib'
        joblib.dump(bundle,path,compress=3)
        test=read((ROOT/'data/patients.csv').read_bytes(),',')
        print(predict(joblib.load(path),clean(test,NUM)[0]).iloc[:,-2:])
