"""Build the per-question release table from the private FYP working repo.

Output (no question text, no reference answers, no generated answers):
  per_question.parquet  one row per judged question used in the study
  dense_layer17/<dataset>.npy  float32 [rows of that dataset, 2560], in table order
  sae_layer17.npz       scipy CSR [n, 16384], row-aligned
Usage: python build_release_data.py <private_repo_root> <out_dir>
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
NPZ = ROOT / 'raw_material/lodo_pca_tensors/fyp_lodo_master_data_v2.npz'
SHA = 'e45357b473145a23aa63fa62a81b59cb948041e5a949162c63b1ea138c1f3b2c'
DOMAINS = ['MedQuAD', 'MedicationQA', 'MedRedQA', 'AfriMed-QA', 'OpenMedQA',
           'MedQA-open', 'HealthCareMagic', 'AskD-English', 'iCliniq']
SLUGS = dict(zip(DOMAINS, ['medquad', 'medicationqa', 'medredqa', 'afrimed_saq', 'openmedqa',
                           'medqa_open', 'healthcaremagic', 'askd_en', 'icliniq']))
KEEP = ['example_id', 'group_id', 'split', 'original_question_tokens', 'prompt_tokens',
        'generated_tokens', 'question_was_truncated', 'hit_generation_cap']

h = hashlib.sha256(NPZ.read_bytes()).hexdigest()
assert h == SHA, 'unexpected feature archive'
with np.load(NPZ, allow_pickle=True) as z:  # team's own audited archive, hash-checked above
    folds = {f['fold_name']: f for f in z['folds']}
assert set(folds) == set(DOMAINS)

def block(domain, split):
    if split == 'test':
        f = folds[domain]; m = slice(None)
    else:
        f = next(folds[d] for d in DOMAINS if d != domain); m = f['domains_' + split] == domain
    return (np.asarray(f[f'X_{split}_dense'][m], np.float32), np.asarray(f[f'X_{split}_sae'][m], np.float32),
            np.asarray(f['y_' + split][m]))

rows, dense, sae = [], [], []
raw = ROOT / 'raw_material/med_qa_raw'
for domain in DOMAINS:
    slug = SLUGS[domain]
    meta_p, = [p for p in raw.rglob(f'{slug}_metadata.parquet')]
    judge_p, = [p for p in raw.rglob(f'{slug}_judged.parquet')]
    x_all = np.load(meta_p.with_name(f'{slug}_dense.npy'))
    meta = pd.read_parquet(meta_p, columns=KEEP + ['question'])
    # Join key that needs no text: SHA-256 of the lower-cased, whitespace-collapsed question.
    meta['question_sha256'] = [hashlib.sha256(' '.join(q.lower().split()).encode()).hexdigest() for q in meta.pop('question')]
    judge = pd.read_parquet(judge_p, columns=['example_id', 'judge_label'])
    judge['y_incorrect'] = judge.judge_label.map({'correct': 0, 'incorrect': 1})
    meta = meta.merge(judge, on='example_id', how='left', validate='one_to_one', sort=False)
    assert len(meta) == len(x_all) and meta.example_id.is_unique
    index = {hashlib.sha256(r.tobytes()).digest(): i for i, r in enumerate(x_all)}
    assert len(index) == len(x_all)
    for split in ('train', 'val', 'test'):
        xd, xs, y = block(domain, split)
        ids = [index[hashlib.sha256(r.tobytes()).digest()] for r in xd]
        m = meta.iloc[ids].copy()
        assert (m.split == ('validation' if split == 'val' else split)).all()
        assert (m.y_incorrect.to_numpy() == y).all()
        assert (m.judge_label.map({'correct': 0, 'incorrect': 1}).to_numpy() == y).all()
        m.insert(0, 'dataset', domain); m['split'] = split
        rows.append(m); dense.append(xd); sae.append(sparse.csr_matrix(xs))

table = pd.concat(rows, ignore_index=True)
table = table.rename(columns={'y_incorrect': 'answer_incorrect'})
table['answer_incorrect'] = table.answer_incorrect.astype('int8')
table['source_example_id'] = table.example_id.str.split('::', n=1).str[1]
cols = ['dataset', 'example_id', 'source_example_id', 'question_sha256', 'group_id', 'split', 'answer_incorrect', 'judge_label',
        'original_question_tokens', 'prompt_tokens', 'generated_tokens',
        'question_was_truncated', 'hit_generation_cap']
table = table[cols]
OUT.mkdir(parents=True, exist_ok=True)
table.to_parquet(OUT / 'per_question.parquet', index=False)
table.to_csv(OUT / 'per_question.csv', index=False)
D = np.concatenate(dense); (OUT / 'dense_layer17').mkdir(exist_ok=True)
for ds in DOMAINS:
    np.save(OUT / 'dense_layer17' / f'{ds}.npy', D[(table.dataset == ds).to_numpy()])
S = sparse.vstack(sae, format='csr'); sparse.save_npz(OUT / 'sae_layer17.npz', S)
summary = table.groupby(['dataset', 'split']).answer_incorrect.agg(['size', 'sum']).rename(
    columns={'size': 'questions', 'sum': 'incorrect'}).reset_index()
summary.to_csv(OUT / 'label_summary.csv', index=False)
print(summary.to_string(index=False)); print(D.shape, S.shape, S.nnz)
print(json.dumps({str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.rglob('*')) if p.is_file()}, indent=1))
