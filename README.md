# ScamShield | Explainable job posting classifier

**[Download the offline demo](https://github.com/ryannakula/ScamShield/archive/refs/heads/main.zip)**, extract it and open **index.html**. Paste a job description or try the fee disclaimer example. All predictions run locally in your browser.

## Did the trees catch more scams?

On 3,904 held-out job descriptions, **XGBoost caught seven more scams and raised nine fewer false alarms** than the previous linear SVM. Random Forest raised the fewest false alarms but missed the most scams.

| Model | Scams caught / 161 | False alarms | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Previous linear SVM | 60 | 62 | 95.82% | 49.18% | 37.27% | 42.40% |
| Random Forest | 53 | **49** | 95.98% | 51.96% | 32.92% | 40.30% |
| **XGBoost** | **67** | 53 | **96.23%** | **55.83%** | **41.61%** | **47.69%** |

The selected model still missed **94 scams**. Predicting every job as ordinary would score 95.88% accuracy. A below-threshold result cannot verify an employer. With only 161 positive test examples and a previously used test set, treat the improvement as descriptive. Confirm on newer independent data before deployment.

## What changed?

- **Text features.** Extract binary word and two-word phrase indicators from descriptions. Require ten training documents per candidate, then retain 1,200 features by chi-squared association with the training labels.
- **Writing style.** Add 20 numeric features for word counts, diversity, mean length, punctuation, uppercase text, links, currency and language about payments, contact and urgency. Keyword patterns count substring matches and can misread negation.
- **Models.** Compare 100 balanced bootstrap trees (depth 14) with 180 boosted trees (depth 5, positive weight 5). Both receive the same 1,220 features. The archived SVM uses TF-IDF and its original F1 cutoff, so this comparison measures the whole pipeline.
- **Selection.** For each tree model, maximize validation F2 among thresholds reaching 45% precision. F2 emphasizes recall. XGBoost won with 34.46% versus 29.41% for Random Forest. Its cutoff was 0.35662. Precision on future data can be lower.
- **Explanations.** The demo computes a score minus the cutoff. Each split contributes the change from an equal-weight average of its child nodes to the chosen child. The four strongest changes per direction are displayed in raw log-odds units. These are path-based heuristics, not calibrated probabilities or causal effects.

## Data and evaluation

[EMSCAD on Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) contains 17,880 historical ads including 866 marked fraudulent. Only the description is used. Neither raw postings nor per-post predictions are included.

The original split groups ads by their first 40 normalized English words, keeping identical openings together across five stratified group folds (seed 42). Training has 10,471 rows (547 scams), validation 3,505 (158) and test 3,904 (161). This reduces repeated-template leakage but cannot rule out shared employers or reworded duplicates.

See [tree results](results.json) and [earlier baselines](baseline.json) for validation scores, test confusion counts and the CSV checksum.

## Reproduce with Python 3.12

Download the Kaggle archive as jobs.zip. In a fresh virtual environment run

~~~sh
python -m pip install -r requirements.txt
python benchmark.py jobs.zip
python trees.py jobs.zip check.jsonl
python -m unittest -v
node verify.cjs check.jsonl
~~~

The first training command regenerates baseline.json. The second trains both tree models and builds results.json and the self-contained index.html from template.html. The optional check.jsonl contains job text and Python margins. Keep it local. Omit that argument to skip exporting examples. The Node.js check compares 3,904 JavaScript predictions and rounded margins with Python. Without a file argument it runs quick demo checks.

The original synthetic Naive Bayes implementation remains in model.py with train.csv and test.csv for study.
