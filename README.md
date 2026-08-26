# CAFE-FND

Code, split indices and result files for **CAFE-FND**, a calibrated stacking ensemble of four
traditional views for fake news detection:

| view | features | learner |
|---|---|---|
| character | character n-grams (3–5) | logistic regression (SGD) |
| stylometric | 25 dense style and affect statistics | histogram gradient boosting |
| log-odds | supervised log-odds term weighting (NBSVM style) | calibrated linear SVM |
| generative | word TF-IDF | complement naive Bayes |

A logistic-regression meta-learner combines the four out-of-fold probabilities. Everything is
classical machine learning and trains in minutes on one CPU core.

```python
import sys; sys.path.insert(0, "src")
from cafe_fnd import CafeFnd
model = CafeFnd().fit(train_texts, train_labels)   # 1 = fake, 0 = real
model.predict(test_texts)
```

## Layout

```
src/cafe_fnd.py             the estimator (views, meta-learner, stylometric features)
src/run.py                  baselines, views and meta-learner for one corpus, resumable
src/prep_data.py            build data/<corpus>.pkl from the public sources
src/prep_megafake.py        rebuild the MegaFake sample from the released document identifiers
src/clean_artifacts.py      artifact-controlled copies of WELFake, ISOT and Kaggle
src/*.py                    analyses (see below)
src/neural/                 transformer and BiLSTM baselines (GPU)
scripts/run_all.sh          run src/run.py until every unit is cached
results/                    split indices, per-model metrics and predictions, analysis tables
```

`results/<corpus>/split.npz` holds the train/test indices of the canonical split (seed 42);
`results/<corpus>_s<seed>/` the four other splits; `results/<corpus>_clean*/` the artifact-controlled
runs. Every table in the paper is generated from these files.

## Environment

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

The reported numbers were produced with Python 3.14.2, scikit-learn 1.9.0, NumPy 2.5.0, SciPy 1.18.0 and
pandas 3.0.3 on one core of an Apple M4 Pro. Stochastic components (SGD, gradient boosting, random forest,
bagging and AdaBoost) move by a few tenths of a point across scikit-learn versions.

## Data

The corpora are not redistributed. `src/prep_data.py` builds them from the public sources:

- ISOT: `True.csv` and `Fake.csv` (Ahmed et al., 2017)
- Kaggle fake-news competition: `train.csv`
- McIntire: `fake_and_real_news_dataset.csv`
- LIAR-PLUS: `dataset/tsv/{train2,val2,test2}.tsv`
- WELFake is reconstructed from Kaggle, McIntire and ISOT
- MegaFake: `src/prep_megafake.py --archive <OSF archive>` rebuilds the 24,000-document sample from
  `results/megafake/ids.csv`, which maps every row to its archive file and record key

```bash
python src/prep_data.py --isot ISOT_DIR --kaggle train.csv --mcintire fake_and_real_news_dataset.csv --liar LIAR_PLUS/dataset/tsv
python src/prep_megafake.py --archive osfstorage-archive
python src/clean_artifacts.py
```

Labels: 1 = fake, 0 = real. Documents are truncated to their first 3000 characters in every model.

## Experiments

```bash
scripts/run_all.sh liar kaggle megafake isot welfake_recon                    # canonical split
scripts/run_all.sh welfake_recon_clean isot_clean kaggle_clean                # artifact-controlled
for s in 1 2 3 4; do scripts/run_all.sh --seed $s liar kaggle megafake isot welfake_recon; done
```

`src/run.py` caches each unit of work under `results/<corpus>/` and can be re-invoked until it prints
`ALL_DONE`. `--cap` limits the random forest to 20k and the voting ensemble to 12k training documents;
`--dispersion` adds mean, standard deviation and entropy of the view probabilities to the meta-learner.

Analyses, each reading the cached results:

```bash
python src/fusion_controls.py         # combination rules, meta-learner weights, leave-one-view-out
python src/multisplit.py              # mean, SD, confidence intervals and effect sizes over the splits
python src/artifact_audit.py          # prevalence of source cues per class
python src/artifact_only.py           # accuracy reachable from source cues alone
python src/weighting_equivalence.py   # signed / absolute / Delta-IDF / NBSVM weightings in one pipeline
python src/calibration.py             # ECE, Brier score and reliability diagrams
python src/megafake_breakdown.py      # MegaFake by generator, domain and strategy
python src/top_terms.py               # most class-indicative terms of the log-odds view
python src/liar_metadata.py --liar LIAR_PLUS/dataset/tsv   # speaker metadata with and without leakage
python src/dataset_stats.py           # corpus statistics
python src/hyperparams.py             # configuration of every model, read from the code
python src/cost.py                    # training time, energy and inference throughput
python src/fig_architecture.py; python src/fig_results.py
```

## Neural baselines

`src/neural/run_transformers.py` (DistilBERT, BERT, RoBERTa, DeBERTa) and `src/neural/run_hybrid.py`
(attention-BiLSTM) train on the same split indices and write `pred_*.npy`, `prob_*.npy` and `base_*.json`
in the same layout; `src/merge_neural_results.py` merges them into `results/` and builds the comparison
table. They were run on an NVIDIA A100. Protocol: 3000-character truncation before tokenisation, 512 tokens,
lr 2e-5, 3 epochs, batch 16, 6% warm-up, fp16, last epoch, no model selection on the test set.

## License

MIT, see `LICENSE`.
