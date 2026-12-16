from learning import *
import torch as t
from torch import nn
import torch.nn.functional as F
import gc
import os
t.set_num_threads(2)
t.set_num_interop_threads(1)
class RankNet(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(n,80),nn.SiLU(),nn.Dropout(.15),nn.Linear(80,48),nn.SiLU())
        self.mix=nn.Sequential(nn.Linear(48*3,48),nn.SiLU(),nn.Dropout(.1),nn.Linear(48,1))
        self.base=nn.Linear(48,1)
    def forward(self,x,ix,length):
        h=self.encode(x)
        ctx=h.new_zeros((len(length),h.shape[1])).index_add_(0,ix,h)/length[:,None]
        ctx=ctx[ix]
        return (self.mix(t.cat([h,h-ctx,h*ctx],1))+self.base(h)).view(-1)
def batches(frame):
    st,sz,g=layout(frame)
    return [(slice(st[b],st[b+128] if b+128<len(st) else len(g)),t.from_numpy(g[st[b]:st[b+128] if b+128<len(st) else len(g)]-b),t.from_numpy(sz[b:b+128])) for b in range(0,len(st),128)]
def transform(x,y):
    types=np.unique(x.category.to_numpy())
    a=x.drop(columns='category').to_numpy(dtype='f',copy=True)
    b=y.drop(columns='category').to_numpy(dtype='f',copy=True)
    mean=np.nanmean(a,axis=0)
    std=np.nanstd(a,axis=0).clip(.04)
    def tx(w,f):
        w-=mean
        w/=std
        np.nan_to_num(w,copy=False)
        np.clip(w,-4,4,out=w)
        return t.from_numpy(np.ascontiguousarray(np.column_stack([w,(f.category.values[:,None]==types[None,:]).astype('f')*2.])))
    return tx(a,x),tx(b,y)
def fit(d,epochs=12,seeds=(42,123)):
    tr,x,v,y=data(d)
    m=Metric(v,d==5)
    X,Y=transform(x,y)
    del x,y
    gc.collect()
    g=t.tensor(tr.gain.to_numpy(),dtype=t.float32)
    train_batches=batches(tr)
    valid_batches=batches(v)
    print('data',d,X.shape,Y.shape,flush=True)
    outputs={}
    for seed in seeds:
        t.manual_seed(seed)
        rng=np.random.default_rng(seed)
        model=RankNet(X.shape[1])
        opt=t.optim.AdamW(model.parameters(),lr=.003,weight_decay=.03)
        for ep in range(1,epochs+1):
            model.train()
            if ep in (6,10):opt.param_groups[0]['lr']*=.5
            for b in rng.permutation(len(train_batches)):
                sl,ix,sz=train_batches[b]
                z=model(X[sl],ix,sz)
                z=z.clamp(-16,16)
                lse=t.zeros(len(sz)).index_add_(0,ix,z.exp()).log()
                loss=(g[sl]*(lse[ix]-z)).sum()/len(sz)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2)
                opt.step()
            if ep==epochs or (d==3 and ep in [2,4,6,8,10]):
                model.eval()
                with t.no_grad():
                    pred=t.cat([model(Y[sl],ix,sz) for sl,ix,sz in valid_batches]).numpy()
                assert np.isfinite(pred).all()
                outputs[ep]=outputs.get(ep,0)+pred/len(seeds)
                print(d,seed,ep,m.val(pred) if d!=5 else '-',flush=True)
            if d==5 and ep==epochs:t.save(model.state_dict(),path/f'net{seed}.pt')
    if d==3:
        vals={e:m.val(p) for e,p in outputs.items()}
        print('frozen',vals,flush=True)
        epochs=8 if os.environ.get("AVITO_REPRODUCE_FROZEN")=="1" else max(vals,key=vals.get)
    np.save(path/f'net{d}.npy',outputs[epochs])
    if d!=5:print('neural',d,epochs,m.val(outputs[epochs]),flush=True)
    return epochs
if __name__=='__main__':
    e=fit(3)
    fit(4,e)
    fit(5,e)
