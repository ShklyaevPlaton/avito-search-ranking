from pathlib import Path
import numpy as np,pandas as pd,sys,time,os
path=Path('.final')
keys=['search_id','item_id']
def layout(df):
    g=df.search_id.to_numpy()
    starts=np.r_[0,np.flatnonzero(g[:-1]!=g[1:])+1]
    sizes=np.diff(np.r_[starts,len(g)])
    return starts,sizes,np.repeat(np.arange(len(starts)),sizes)
class Metric:
    def __init__(self,f,testing=False):
        self.st,self.sizes,self.g=layout(f)
        self.ties=pd.factorize(f.item_id,sort=True)[0]
        self.dc=1/np.log2(2+np.arange(max(self.sizes)))
        self.dc[10:]=0
        self.discount=self.dc[np.arange(len(f))-self.st[self.g]]
        if not testing:
            self.y=f.target.to_numpy(float)
            self.ideal=self.dcg(self.y)
            assert np.all(self.ideal>0)
    def dcg(self,x):
        idx=np.lexsort((self.ties,-x,self.g))
        return np.add.reduceat(self.y[idx]*self.discount,self.st)
    def val(self,x):
        return (self.dcg(x)/self.ideal).mean()
    def z(self,x):
        a=np.asarray(x,float)
        a=a-(np.add.reduceat(a,self.st)/self.sizes)[self.g]
        return a/(np.sqrt(np.add.reduceat(a*a,self.st)/self.sizes)[self.g]+1e-8)
def data(d):
    train=pd.read_pickle(path/'train_keys.pkl')
    x=pd.read_pickle(path/'train_features.pkl')
    if d==5:
        v=pd.read_pickle(path/'test_keys.pkl')
        y=pd.read_pickle(path/'test_features.pkl')
    else:
        mask=train.day.eq(d)
        v=train[mask].reset_index(drop=True)
        y=x[mask].reset_index(drop=True)
    mask=train.day.lt(d)
    return train[mask].reset_index(drop=True),x[mask].reset_index(drop=True),v,y
def corpus(v,d):
    f=pd.read_csv('.rank_experiment/'+('corpus_submission.csv' if d==5 else f'corpus_val{d}.csv'),float_precision='round_trip')
    ref=v[keys].merge(f,how='left',on=keys,validate='one_to_one')['score' if d==5 else 'corpus'].to_numpy()
    assert len(ref)==len(v) and np.isfinite(ref).all()
    return np.log(np.maximum(1e-8,ref))
def cats(d,iterations=400):
    from catboost import CatBoost,Pool
    train,x,v,y=data(d)
    m=Metric(v,d==5)
    params=dict(loss_function='CrossEntropy',iterations=iterations,depth=7,learning_rate=.07,random_seed=42,thread_count=3,verbose=100,l2_leaf_reg=6,allow_writing_files=False,border_count=96)
    model=CatBoost(params)
    model.fit(Pool(x,label=train.gain.to_numpy()))
    best=None
    for it in ([100,200,300,400] if d==3 else [iterations]):
        out=model.predict(y,ntree_end=it,prediction_type='RawFormulaVal')
        nd=m.val(out) if d!=5 else 0
        print('cat',d,it,nd,flush=True)
        if best is None or nd>best[0]:best=nd,it,out
    if d==3 and os.environ.get("AVITO_REPRODUCE_FROZEN")=="1":
        out=model.predict(y,ntree_end=400,prediction_type="RawFormulaVal")
        best=m.val(out),400,out
    np.save(path/f'cat{d}.npy',best[2])
    if d==5:model.save_model(str(path/'cat.cbm'))
    return best[1]
if __name__=='__main__':
    it=cats(3)
    print('chosen',it)
    for d in [4,5]:cats(d,it)
