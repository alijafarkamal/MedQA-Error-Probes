# How Well Do Pre-Generation Answer Error Probes Transfer? Controlled Evidence in Gemma-3

[![arXiv](https://img.shields.io/badge/arXiv-2611.39575-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.39575)
[![dataset](https://img.shields.io/badge/dataset-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/aliJafar/gemma3-medqa-error-probes)
[![Dataset downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fdatasets%2FaliJafar%2Fgemma3-medqa-error-probes%3Fexpand%255B%255D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=dataset%20downloads&logo=huggingface&color=FFD21E)](https://huggingface.co/datasets/aliJafar/gemma3-medqa-error-probes)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](./LICENSE)

Code, result tables and data pointers for a study of linear probes that read Gemma-3-4B-IT's internal state *before* it answers a medical question and predict whether the answer will be judged wrong. We test how well such probes transfer across 9 English open-ended medical QA datasets, from exam questions to patient forum posts.

**[Paper](https://arxiv.org/abs/2611.39575)** · **[Dataset](https://huggingface.co/datasets/aliJafar/gemma3-medqa-error-probes)** · **[Results](#results)** · **[Quick start](#quick-start)** · **[Cite](#citation)**

## What you can use it for

- Train and test answer-error probes on Gemma-3-4B-IT activations without a GPU or running the model.
- Study probe transfer across medical QA datasets with the same train / validation / test splits as the paper.
- Compare dense residual-stream features with Gemma Scope SAE latents (layer 17, last prompt token).
- Reuse the leave-one-dataset-out protocol and the feature-selection controls (random subsets, PCA, text baselines) for other models.

## Results

Mean test AUROC over the 9 datasets (dense layer-17 features; 0.5 is chance). "Narrow" uses C in {0.01, 0.1, 1, 10}; "wide" adds C down to 1e-7. Source: `results/headline_numbers.json`.

| Probe | Narrow C grid | Wide C grid |
|---|---:|---:|
| Trained on one dataset, tested on the other 8 | 0.558 | 0.613 |
| Trained and tested on the same dataset | 0.637 | 0.675 |
| Trained on 8 datasets, tested on the 9th (pooled) | 0.627 | 0.705 |
| Pooled, 250 features selected for cross-dataset stability | 0.689 | 0.696 |
| Pooled, 250 random features (mean of 10 draws) | 0.677 | 0.693 |
| Question text only (TF-IDF) | 0.582 | 0.581 |

- Probes trained on a single dataset transfer poorly to other datasets.
- Pooling 8 datasets is on par with training on the target dataset itself.
- The C grid decides whether feature selection seems to help: with the narrow grid the stable features beat all features, with the wide grid they do not, and random subsets do about as well.

arXiv v2 reports the narrow-grid setting; `results/` also holds the SAE results, per-dataset scores, paired bootstrap intervals and related-dataset holdouts.

## Quick start

The labels and activations are on Hugging Face.

```bash
pip install -r requirements.txt
hf download aliJafar/gemma3-medqa-error-probes --repo-type dataset --local-dir data
python src/reproduce.py --data data --out results/reproduced              # dense, wide grid
python src/reproduce.py --data data --out results/reproduced_sae --rep sae
```

On CPU each run takes about 10 minutes. The dense run reproduces the wide-grid pooled (0.705), same-dataset (0.675) and transfer (0.613) numbers above exactly.

Load the labels only:

```python
from datasets import load_dataset
labels = load_dataset("aliJafar/gemma3-medqa-error-probes", "labels", split="train")
```

## Data and licences

| Path | Contents |
|---|---|
| `per_question.parquet` | 4,973 rows: dataset, source id, question SHA-256, split, `answer_incorrect` label, judge label, token counts. question, reference answers, Gemma's answer and the judge's reason (text omitted for MedRedQA, whose source requires an ethics agreement). |
| `dense_layer17/<dataset>.npy` | float32 [rows, 2560], row order as in the table |
| `sae_layer17.npz` | SciPy CSR [4973, 16384] Gemma Scope SAE latents, row-aligned with the table |

| Dataset | Source | Licence of source |
|---|---|---|
| MedQuAD | NIH MedQuAD | CC BY 4.0 |
| MedicationQA | MedInfo 2019 | CC BY 4.0 |
| OpenMedQA | HPAI-BSC/OpenMedQA | Apache 2.0 |
| MedQA-open | MedQA-USMLE, open-ended | MIT (MedQA) |
| AskD-English | ju-resplande/askD | LGPL-3.0 |
| AfriMed-QA (SAQ, English) | intronhealth/afrimedqa_v2 | CC BY-SA 4.0 |
| MedRedQA | CSIRO data portal | CC BY-NC-SA 4.0 |
| HealthCareMagic | lavita/ChatDoctor-HealthCareMagic-100k | not stated |
| iCliniq | lavita/ChatDoctor-iCliniq | not stated |

- Code (`src/`): MIT.
- Result tables (`results/`): CC BY 4.0.
- Labels and activations: CC BY-NC-SA 4.0 (AfriMed-QA subset: CC BY-SA 4.0), and each subset remains subject to its source dataset's terms. Activations come from Gemma-3-4B-IT and Gemma Scope and are subject to the Gemma Terms of Use.

This is not a medical tool. Labels come from an LLM judge (Qwen2.5-7B-Instruct), not clinicians, and the probes must not be used to decide whether to trust medical advice.

## Citation

```bibtex
@misc{jafar2026probes,
  title         = {How Well Do Pre-Generation Answer Error Probes Transfer? Controlled Evidence in Gemma-3},
  author        = {Jafar, Ali and Ghani, Abdul and Tayyab, Muhammad and Bashir, Maryam},
  year          = {2026},
  eprint        = {2611.39575},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.48550/arXiv.2611.39575},
  url           = {https://arxiv.org/abs/2611.39575}
}
```
