"""Reproduce the headline numbers from the released data only.

  python src/reproduce.py --data data --out results/reproduced [--rep dense|sae] [--grid wide|narrow]

Writes pooled_leave_one_out.csv (train on 8 datasets, test on the 9th),
single_source.csv (train on 1, test on each of 9) and summary.json.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
from probes import DATASETS, NARROW_GRID, WIDE_GRID, Data, tune_fit

ap = argparse.ArgumentParser()
ap.add_argument('--data', default='data'); ap.add_argument('--out', default='results/reproduced')
ap.add_argument('--rep', default='dense', choices=['dense', 'sae'])
ap.add_argument('--grid', default='wide', choices=['wide', 'narrow'])
a = ap.parse_args()
grid = WIDE_GRID if a.grid == 'wide' else NARROW_GRID
d, out = Data(a.data), Path(a.out); out.mkdir(parents=True, exist_ok=True)

pooled = []
for t in DATASETS:
    src = [s for s in DATASETS if s != t]
    x, y, _ = d.get(src, 'train', a.rep); v, vy, vg = d.get(src, 'val', a.rep); tx, ty, _ = d.get(t, 'test', a.rep)
    score, c = tune_fit(x, y, v, vy, vg, grid, a.rep)
    pooled.append(dict(target=t, C=c, auroc=roc_auc_score(ty, score(tx))))
    print('pooled ->', t, round(pooled[-1]['auroc'], 4), 'C =', c, flush=True)
pooled = pd.DataFrame(pooled); pooled.to_csv(out / 'pooled_leave_one_out.csv', index=False)

single = []
for s in DATASETS:
    x, y, _ = d.get(s, 'train', a.rep); v, vy, vg = d.get(s, 'val', a.rep)
    score, c = tune_fit(x, y, v, vy, vg, grid, a.rep)
    for t in DATASETS:
        tx, ty, _ = d.get(t, 'test', a.rep)
        single.append(dict(source=s, target=t, C=c, auroc=roc_auc_score(ty, score(tx))))
    print('single', s, 'done', flush=True)
single = pd.DataFrame(single); single.to_csv(out / 'single_source.csv', index=False)

same = single.source == single.target
summary = dict(rep=a.rep, grid=a.grid,
               pooled_mean_auroc=pooled.auroc.mean(),
               target_trained_mean_auroc=single[same].auroc.mean(),
               single_source_transfer_mean_auroc=single[~same].auroc.mean())
(out / 'summary.json').write_text(json.dumps(summary, indent=2)); print(json.dumps(summary, indent=2))
