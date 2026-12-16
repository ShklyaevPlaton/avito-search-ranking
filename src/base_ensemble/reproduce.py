"""Rebuild predictions in a fresh directory, given the unmodified organizer data."""
import os,sys,subprocess
from pathlib import Path
src=Path(__file__).resolve().parent
os.chdir(src.parent)
for name in ['train.csv.gz','test.csv.gz','pack_submission.py']:
    if not Path('data',name).is_file():raise FileNotFoundError('data/'+name)
if Path('submission-top10-neural.txt').exists():raise FileExistsError('Start from a clean working directory.')
Path('.final').mkdir(exist_ok=True)
Path('.rank_experiment').mkdir(exist_ok=True)
os.environ.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='5',PYTHONPATH=str(src))
def run(name,*args):
    subprocess.run([sys.executable,'-u',str(src/name),*args],check=True)
run('cache.py')
run('prepare.py','train','test')
run('rebuild_corpus.py')
run('learning.py')
run('neural.py')
for d in '345':run('ensemble.py',d)
run('verify.py')
