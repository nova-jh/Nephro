"""Tests d'intégration via l'interface Streamlit, avec le jeu public fourni."""
from streamlit.testing.v1 import AppTest
from src.core import *
import joblib

def test_core():
    raw=read((ROOT/'data/ckd.csv').read_bytes(),',')
    df,q=clean(raw,NUM)
    assert df.shape==(400,26)
    assert df.classification.value_counts().to_dict()=={'ckd':250,'notckd':150}
    assert df.isna().sum().sum()==1012
    x=df.drop(columns=['id','classification'])
    y=df.classification.eq('ckd').astype(int)
    a,b,c,d=split(x,y,20)
    assert len(a)==320 and len(b)==80 and set(a.index).isdisjoint(b.index)
    assert c.sum()==200 and d.sum()==50
    bundle=joblib.load(ROOT/'models/exemple.joblib')
    rows=read((ROOT/'data/patients.csv').read_bytes(),',')
    pred=predict(bundle,clean(rows,NUM)[0])
    assert pred.prédiction.tolist()==['ckd','notckd']
    assert np.allclose(pred.probabilité,[.94,.01])
    try:
        read(b'bad\nrow',',')
    except ValueError:
        pass
    else:
        raise AssertionError('CSV invalide accepté')
    return d

def test_pages(d):
    at=AppTest.from_file('app.py',default_timeout=150).run()
    files=['Donnees','Visualisation','Nettoyage','Modelisation','Evaluation','Prediction']
    def check(i):
        errors=[e.value for e in at.error]
        exceptions=[e.message for e in at.exception]
        assert not exceptions and all('🔴 POSITIF' in e for e in errors),(i,errors,exceptions)
        print(f'Page {i}: OK',flush=True)
    check(1)
    path=ROOT/'models/final.joblib'
    original=path.read_bytes() if path.exists() else None
    try:
        for i in range(2,7):
            at.switch_page(f'pages/{i}_{files[i-1]}.py').run()
            check(i)
            if i==4:
                next(b for b in at.button if b.label=='Comparer les cinq').click().run()
                check(i)
                assert len(at.session_state.results)==7
                assert all(np.isclose(r['test'],metrics(d,r['p'],.5)['Exactitude'])
                           for r in at.session_state.results.values())
            elif i==5:
                next(s for s in at.selectbox if s.label=='Modèle à examiner').select('Forêt').run()
                next(b for b in at.button if b.label=='Retenir et enregistrer ce modèle').click().run()
                check(i)
                assert at.session_state.final['name']=='Forêt'
            elif i==6:
                next(b for b in at.button if b.label=='Prédire').click().run()
                check(i)
                assert at.success or at.error
    finally:
        if original is None:
            path.unlink(missing_ok=True)
        else:
            path.write_bytes(original)

if __name__=='__main__':
    test_pages(test_core())
