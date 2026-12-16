import pandas as pd,numpy as np,base64,zlib,hashlib
from pathlib import Path
src=Path('submission-top10-neural.txt')
raw=src.read_bytes()
header,fingerprint,data=raw.decode('ascii').splitlines()
assert header=='BOOTCAMP-TOP10-1' and fingerprint=='e67d5baccf816b64fcfcd41adbb07da8ddbd851b570cc7ddff737dcf96ea066c'
pos=np.frombuffer(zlib.decompress(base64.b64decode(data,validate=True)),np.uint8)
cols=['search_id','item_id']
test=pd.read_csv('data/test.csv.gz',usecols=cols,dtype=str,keep_default_na=False).sort_values(cols,ignore_index=True)
pred=pd.read_csv('.final/test_ensemble.csv',dtype=dict.fromkeys(cols,str),float_precision='round_trip').sort_values(cols,ignore_index=True)
assert len(test)==979632 and test.equals(pred[cols]) and np.isfinite(pred.score.values).all() and not test.duplicated().any()
offset=0
for i,grp in pred.groupby('search_id',sort=False):
    a=grp.score.values
    take=np.argsort(-a,kind='stable')[:10]
    assert np.array_equal(take,pos[offset:offset+len(take)])
    offset+=len(take)
print(len(test),pred.search_id.nunique(),len(pos),offset,len(raw),hashlib.sha256(raw).hexdigest())
assert len(pos)==offset==287393
