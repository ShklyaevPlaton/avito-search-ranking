import pandas as pd,numpy as np,re,sys,time
from run_ranking_v2 import *
from collections import Counter
from corpus_text import normalize_text,stem_text
from rapidfuzz import fuzz
from functools import lru_cache
import gc
@lru_cache(maxsize=16384)
def text(s):
    v=normalize_text(s)
    t=set(stem_text(v).split())
    w=set(v.split())
    n=set(re.findall(r'\d+',v))
    c=set((v+' ')[j:j+3] for j in range(len(v)-1))
    return v,t,w,n,c
def lexical(f):
    n=len(f)
    titles=f.title.fillna('').to_numpy()
    queries=f['query'].fillna('').to_numpy()
    out=np.zeros((n,25),dtype=np.float32)
    starts=np.r_[0,np.flatnonzero(f.search_id.values[:-1]!=f.search_id.values[1:])+1,n]
    for i,j in zip(starts[:-1],starts[1:]):
        q,qs,qw,qn,qc=text(queries[i])
        ts=[text(s) for s in titles[i:j]]
        freq=Counter(t for _,tw,*_ in ts for t in tw)
        dl=max(1,j-i-1)
        idf={t:np.log((j-i+1)/(freq[t]+1))+.25 for t in qs}
        nw=sum(idf.values()) or 1
        for k,(v,t,w,num,c) in enumerate(ts,i):
            s=titles[k]
            both=t&qs
            rem=t-qs
            cc=len(qc&c)
            m=[(freq[x]-1)/dl for x in t]
            out[k]=[len(both)/max(1,len(qs)),len(both)/max(1,len(t)),sum(idf[x] for x in both)/nw,
                  sum(m)/max(1,len(m)),sum((freq[x]-1)/dl for x in rem)/max(1,len(rem)),
                  max(m,default=0),sum(m)/max(1,len(m))**.5, len(t),len(s),len(s)/max(1,len(t)),
                  len(qn&num)/max(1,len(qn)),len(num-qn),len(qn-num),len(qn), len(q),
                  cc/max(1,len(qc)),cc/max(1,len(qc)*len(c))**.5,fuzz.ratio(q,v)/100,fuzz.partial_ratio(q,v)/100,
                  (v.startswith(q) and len(q)>0),sum(map(str.isupper,s))/max(1,len(s)),
                  sum(map(str.isdigit,s))/max(1,len(s)),len(s)-len(v),int('скрыто' in v),len(qs-t)]
    return pd.DataFrame(out,columns='s_cov s_prec rare_cov typical typical_rem peak typical_weighted nw length mean_word num_cov num_extra num_miss numq nq tr_cov tr_cos ratio partial prefix caps digits punctuation hidden missing'.split())
def make(kind):
    f=pd.read_pickle('.final/'+kind+'.pkl')
    print(kind,'start',flush=True)
    words=lexical(f)
    print(kind,'words',flush=True)
    x=f.drop(columns=['query','title','day','target','search_id','item_id','location_id'],errors='ignore').astype(np.float32)
    x=pd.concat([x,words],axis=1)
    g=f.search_id
    by=lambda a:a.groupby(g,sort=False)
    x['seen']=(f.user_item_views_7d>0).astype('f')
    x['price_null']=(f.price==0).astype('f')
    x['price_round']=(f.price%100==0).astype('f')
    x['price_thousand']=(f.price%1000==0).astype('f')
    x['pctr_log']=np.log(.001+x.pctr)
    x['pctr_frac']=x.pctr/(.01+x.pctr_group_median)
    x['pctr_top']=np.log1p(x.search_size*(1-x.pctr_rank))
    x['price_abs']=x.price_vs_median.abs()
    x['pref_abs']=x.price_vs_user_logcat_median_7d.abs()
    x['pref_present']=x.pref_abs.notna().astype('f')
    x['cat_pref_rank']=by(x.user_logcat_views_7d).rank(pct=True)
    for k in ['price','item_age_days','user_views_7d','user_item_views_7d','user_logcat_views_7d','user_item_hours_since_view','user_logcat_hours_since_view','user_logcat_median_view_price_7d']:
        x[k]=np.log1p(x[k])
    for k in ['tr_cos','rare_cov','typical_weighted','length','pref_abs','partial','price','pctr_log','item_age_days','s_cov','num_miss']:
        a=by(x[k])
        x[k+'_z']=(x[k]-a.transform('mean'))/(.001+a.transform('std'))
    x['price_scale']=by(x.price).transform('std')
    x['age_center']=by(x.item_age_days).transform('median')
    x['price_center']=by(x.price).transform('median')
    x['pctr_scale']=by(x.pctr_log).transform('std')
    x['share_seen']=by(x.seen).transform('mean')
    x['same_price']=x.groupby([g,x.price],sort=False).price.transform('size')/x.search_size
    x['title_copies']=f.groupby([g,f.title],sort=False).price.transform('size')/x.search_size
    keep=f[KEYS+['day']+(['target'] if kind=='train' else [])].copy()
    if kind=='train':keep['gain']=normalized_gain(f)
    keep.to_pickle('.final/'+kind+'_keys.pkl')
    x.astype('f').to_pickle('.final/'+kind+'_features.pkl')
    print(kind,x.shape,flush=True)
for k in sys.argv[1:]:make(k)
