"""Reconstruct the submitted ranking recipe in a clean, separate workspace."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'src'
EMB = '20261216_1415_emb_rerank'
CE = '20261216_1700_gpu_cross_enc'
HYB = '20261216_1748_hybrid_trf'
FINAL = '20261216_1900_final_ensemble'
DATA_FILES = ('train.csv.gz', 'test.csv.gz', 'sample_submission.csv', 'packed_sample_submission.csv')
PRED_FILES = ('val3_ensemble.csv', 'val4_ensemble.csv', 'test_ensemble.csv')

def link_or_copy(src, dst):
    try:
        dst.symlink_to(src, target_is_directory=src.is_dir())
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def prepare(data, work):
    for name in DATA_FILES:
        if not (data / name).is_file():
            raise FileNotFoundError(data / name)
    if work.exists():
        raise FileExistsError(f'Use a new workspace: {work}')
    work.mkdir(parents=True)
    (work / 'data').mkdir()
    for name in DATA_FILES:
        link_or_copy(data / name, work / 'data' / name)
    shutil.copy2(SRC / 'pack_submission.py', work / 'data' / 'pack_submission.py')
    for name in ('run_ranking.py', 'run_ranking_v2.py'):
        shutil.copy2(SRC / name, work / name)
    base = work / 'base_ensemble'
    shutil.copytree(SRC / 'base_ensemble', base / 'src')
    link_or_copy(work / 'data', base / 'data')
    for rid, names in ((EMB, ('prep_cache.py', 'run_emb_ranker.py', 'pilot_emb.py')),
                       (CE, ('run_stage1_ce.py',)),
                       (HYB, ('prep_hybrid_cache.py', 'run_stage2_hybrid.py')),
                       (FINAL, ('final_0_4_submit.py',))):
        run = work / 'runs' / rid
        for folder in ('src', 'artifacts', 'cache', 'logs', 'checkpoints'):
            (run / folder).mkdir(parents=True, exist_ok=True)
        for name in names:
            source = SRC / ('emb_rerank' if rid == EMB else '') / name
            shutil.copy2(source, run / 'src' / name)
    return base


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    ap.add_argument('--work-dir', type=Path, default=ROOT / 'work')
    ap.add_argument('--validate-gpu', action='store_true', help='Repeat GPU Day 3/4 validation in addition to reconstructing the final test recipe.')
    ap.add_argument('--prepare-only', action='store_true', help='Check inputs and create layout without starting training.')
    args = ap.parse_args()
    data, work = args.data_dir.resolve(), args.work_dir.resolve()
    for name in DATA_FILES:
        if not (data / name).is_file():
            ap.error(f'Missing organizer file: {data / name}')
    if not args.prepare_only:
        import torch
        if not torch.cuda.is_available():
            ap.error('CUDA GPU required for final Cross-Encoder and HybridSetRanker.')
    base = prepare(data, work)
    if args.prepare_only:
        print(f'Workspace prepared (no training): {work}')
        return
    env = os.environ.copy()
    env.update(AVITO_WORK_ROOT=str(work), AVITO_BACKUP_ROOT=str(work / 'backup'),
               AVITO_REPRODUCE_FROZEN='1', PYTHONPATH=str(work), PYTHONUNBUFFERED='1')
    def run(script):
        print(f'\n=== {script.relative_to(work)} ===', flush=True)
        subprocess.run([sys.executable, '-u', str(script)], cwd=work, env=env, check=True)
    def run_stage(rid, name):
        run(work / 'runs' / rid / 'src' / name)
    # Base: RankNet + CatBoost + corpus LightGBM, using the recorded settings.
    run(base / 'src' / 'reproduce.py')
    (base / 'predictions').mkdir()
    for name in PRED_FILES:
        shutil.copy2(base / '.final' / name, base / 'predictions' / name)
    # Earlier EmbListwiseRanker uses the historical neural_ensemble path.
    legacy = work / 'neural_ensemble'
    legacy.mkdir()
    link_or_copy(base / 'predictions', legacy / 'predictions')
    run_stage(EMB, 'prep_cache.py')
    run_stage(EMB, 'run_emb_ranker.py')
    if args.validate_gpu:
        run_stage(CE, 'run_stage1_ce.py')
    # Creates both train and test token caches if not already present.
    run_stage(HYB, 'prep_hybrid_cache.py')
    if args.validate_gpu:
        run_stage(HYB, 'run_stage2_hybrid.py')
    # Frozen final recipe (CE 0.5 epoch, Hybrid 1 epoch, seeds 42/123).
    run_stage(FINAL, 'final_0_4_submit.py')
    output = work / 'runs' / FINAL / 'best_hybrid_ensemble' / 'submission-top10.txt'
    if not output.is_file():
        raise FileNotFoundError(output)
    print(f'\nFinal submission: {output}')

if __name__ == '__main__':
    main()
