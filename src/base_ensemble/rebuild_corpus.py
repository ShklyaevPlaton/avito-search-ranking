from corpus_text import *
import gc
text=CorpusText().fit(Path('data/train.csv.gz'))
train,features=get_features(Path('data/train.csv.gz'),training=True,extra_text=text,extra_rank_columns=RANKED_COLUMNS)
train=train.loc[active_searches(train)].copy()
gc.collect()
for d in [3,4,5]:
    if d!=5:
        v=train.loc[train.day.eq(d)]
    else:
        v,names=get_features(Path('data/test.csv.gz'),training=False,extra_text=text,extra_rank_columns=RANKED_COLUMNS)
        assert names==features
    result=v[KEYS].copy()
    result['score' if d==5 else 'corpus']=fit_expected_gain(train[train.day.lt(d)],v,features,threads=6)
    result.to_csv(Path('.rank_experiment')/('corpus_submission.csv' if d==5 else f'corpus_val{d}.csv'),index=False)
    del v,result
    gc.collect()
