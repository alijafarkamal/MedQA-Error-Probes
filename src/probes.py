"""Linear probes that predict, from frozen activations, whether Gemma-3-4B-IT will answer wrongly.

Self-contained: needs only the files in data/ (no question text). Protocol matches the paper:
logistic regression (liblinear, class_weight='balanced'), features standardized on training rows,
C chosen by mean per-source validation AUROC, then refit on train+validation.
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

DATASETS = ['MedQuAD', 'MedicationQA', 'MedRedQA', 'AfriMed-QA', 'OpenMedQA',
            'MedQA-open', 'HealthCareMagic', 'AskD-English', 'iCliniq']
NARROW_GRID = [0.01, 0.1, 1.0, 10.0]
WIDE_GRID = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
SEED = 42


class Data:
    """Row-aligned per-question table plus dense (2,560) and SAE (16,384) layer-17 features."""

    def __init__(self, folder='data'):
        folder = Path(folder)
        self.table = pd.read_parquet(folder / 'per_question.parquet')
        # One float32 file per dataset; the table lists rows grouped by dataset in the same order.
        order = list(dict.fromkeys(self.table.dataset))
        self.dense = np.concatenate([np.load(folder / 'dense_layer17' / f'{d}.npy') for d in order])
        self.sae = sparse.load_npz(folder / 'sae_layer17.npz').tocsr()
        assert len(self.table) == self.dense.shape[0] == self.sae.shape[0]

    def rows(self, datasets, split):
        datasets = [datasets] if isinstance(datasets, str) else list(datasets)
        mask = self.table.dataset.isin(datasets).to_numpy() & (self.table.split == split).to_numpy()
        return np.flatnonzero(mask)

    def get(self, datasets, split, rep='dense'):
        i = self.rows(datasets, split)
        x = np.asarray(self.dense[i]) if rep == 'dense' else self.sae[i]
        return x, self.table.answer_incorrect.to_numpy()[i], self.table.dataset.to_numpy()[i]


def _fit(c, x, y):
    for it in (5000, 20000):
        m = LogisticRegression(C=c, solver='liblinear', class_weight='balanced',
                               max_iter=it, tol=1e-4, random_state=SEED)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); m.fit(x, y)
        if not any(issubclass(a.category, ConvergenceWarning) for a in w):
            return m
    return None


def tune_fit(x, y, v, vy, vgroups, grid=WIDE_GRID, rep='dense'):
    """Pick C by mean per-source validation AUROC, then refit on train+validation."""
    sc = StandardScaler(with_mean=(rep == 'dense'))
    a, b = sc.fit_transform(x), sc.transform(v)
    best, chosen = -np.inf, None
    for c in grid:
        m = _fit(c, a, y)
        if m is None:
            continue
        s = m.decision_function(b)
        score = np.mean([roc_auc_score(vy[vgroups == g], s[vgroups == g]) for g in np.unique(vgroups)])
        if score > best + 1e-12:
            best, chosen = score, c
    both = sparse.vstack([x, v], format='csr') if sparse.issparse(x) else np.concatenate([x, v])
    sc = StandardScaler(with_mean=(rep == 'dense'))
    model = _fit(chosen, sc.fit_transform(both), np.concatenate([y, vy]))
    return lambda z: model.decision_function(sc.transform(z)), chosen


def bootstrap_auc(y, s, n=2000, seed=SEED):
    """Stratified bootstrap AUROC draws (resample errors and non-errors separately)."""
    rng = np.random.default_rng(seed)
    neg, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    idx = np.concatenate([rng.choice(neg, (n, len(neg))), rng.choice(pos, (n, len(pos)))], axis=1)
    r = rankdata(np.asarray(s)[idx], axis=1)
    return (r[:, len(neg):].sum(1) - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos))
