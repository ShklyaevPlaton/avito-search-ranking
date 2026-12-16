from run_ranking_v2 import *
import gc
for kind in ['train','test']:
    path=Path('data')/(kind+'.csv.gz')
    if kind=='train':
        tmp=pd.read_csv(path,usecols=['search_id','target'])
        yes=tmp.loc[tmp.target>0,'search_id'].unique()
        del tmp
    parts=[]
    for chunk in pd.read_csv(path,chunksize=200000,dtype={'day':'i1','category':'i2'}):
        if kind=='train':chunk=chunk[chunk.search_id.isin(yes)].copy()
        vals=baseline.compute_text_features_chunk(chunk['query'],chunk['title'])
        for i,k in enumerate(baseline.TEXT_FEATURES):chunk[k]=vals[:,i]
        parts.append(chunk)
    f=pd.concat(parts,ignore_index=True)
    del parts
    if not f.search_id.is_monotonic_increasing:f.sort_values('search_id',kind='stable',inplace=True,ignore_index=True)
    add_relative_features(f)
    print(kind,f.shape, f.category.nunique(),f.title.nunique(),f['query'].nunique(),flush=True)
    f.to_pickle('.final/'+kind+'.pkl')
    del f
    gc.collect()
