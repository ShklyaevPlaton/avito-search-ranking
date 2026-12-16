from learning import *
import json,subprocess,os
from run_ranking import evaluate_ndcg_at_k
def load(d):
    v=pd.read_pickle(path/('test_keys.pkl' if d==5 else 'train_keys.pkl'))
    if d!=5:v=v[v.day==d].reset_index(drop=True)
    m=Metric(v,d==5)
    raw=[np.load(path/f'net{d}.npy'),np.load(path/f'cat{d}.npy'),corpus(v,d)]
    if d!=5: print('individual net cat corpus',d,[m.val(s) for s in raw])
    assert all(len(s)==len(v) and np.isfinite(s).all() for s in raw)
    return v,m,np.column_stack([m.z(s) for s in raw])
def compare(d,weights=None):
    v,m,z=load(d)
    if weights is None:
        options=[(1,1,1),(2,1,1),(1,2,1),(1,1,2),(1,1,0),(1,0,1),(0,1,1),(1,0,0),(0,1,0),(0,0,1)]
        vals=[m.val(z@w) for w in options]
        print('selection',list(zip(options,vals)))
        weights=(2,1,1) if os.environ.get("AVITO_REPRODUCE_FROZEN")=="1" else options[np.argmax(vals)]
        print('frozen net cat corpus',weights,flush=True)
        (path/'weights.json').write_text(json.dumps(weights))
    score=(z@weights)/sum(weights)
    v['score']=score
    if d==5:
        assert len(v)==979632 and np.isfinite(score).all()
        file=path/'test_ensemble.csv'
        v[keys+['score']].to_csv(file,index=False)
        subprocess.run([sys.executable,'data/pack_submission.py',str(file),'--candidates','data/test.csv.gz','--output','submission-top10-neural.txt'],check=True)
    else:
        delta=(m.dcg(score)-m.dcg(z[:,2]))/m.ideal
        rng=np.random.default_rng(42)
        samples=np.concatenate([rng.choice(delta,(100,len(delta)),replace=True).mean(axis=1) for _ in range(25)])
        print('ensemble',d,m.val(score),evaluate_ndcg_at_k(v,'score'),'delta',delta.mean(),'CI',np.quantile(samples,[.025,.975]),flush=True)
        v[keys+['target','score']].to_csv(path/f'val{d}_ensemble.csv',index=False)
    return weights
if __name__=='__main__':
    d=int(sys.argv[1])
    compare(d,None if d==3 else json.loads((path/'weights.json').read_text()))
