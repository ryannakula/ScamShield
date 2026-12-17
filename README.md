# ScamShield | Explainable job posting classifier

Paste a job description to see which words influence a linear SVM. The model runs in your browser, without sending text to a server.

**[Download the demo and source](https://github.com/ryannakula/ScamShield/archive/refs/heads/main.zip)**, unzip and open **index.html**. Try editing an example to see how the margin changes. Zero is the review threshold. The margin is not a probability.

## What improved?

On 3,904 held-out postings the new model caught **60 of 161 scams** versus 36 for the original synthetic classifier. False alarms fell from 126 to 62. It still missed 101 scams. Use this as an NLP experiment, never as proof that an employer is genuine.

| Model | Accuracy | Precision | Recall | F1 | False alarms | Misses |
|---|---:|---:|---:|---:|---:|---:|
| Always ordinary | 95.88% | 0% | 0% | 0% | 0 | 161 |
| Original synthetic NB | 93.57% | 22.22% | 22.36% | 22.29% | 126 | 125 |
| Complement NB | 95.62% | 45.19% | 29.19% | 35.47% | 57 | 114 |
| Logistic regression | **95.95%** | **51.40%** | 34.16% | 41.04% | **52** | 106 |
| Linear SVM | 95.82% | 49.18% | **37.27%** | **42.40%** | 62 | **101** |

Accuracy alone rewards ignoring rare scams. We selected the model and its cutoff by fraud-class F1 on validation data. The SVM narrowly led logistic regression there (45.28% vs 45.04%). On test data logistic regression made five fewer total errors, but the SVM identified five additional scams. These small differences may change across splits.

## Data and experiment design

[Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction), shared by Shivam Bansal on Kaggle, contains 17,880 historical postings from the Employment Scam Aegean Dataset (EMSCAD), including 866 labeled fraudulent. Only descriptions enter the model. The archive is excluded from GitHub.

- Group by the first 40 lowercase ASCII word tokens (12,335 groups). Keep groups together with five stratified group folds, seed 42. Different openings can still hide similar ads. This is not a chronological or employer-disjoint test.
- Train on 10,471 descriptions (547 fraud), tune on 3,505 (158), then evaluate on 3,904 (161). Fit the 6,000-term TF-IDF vocabulary and IDF on training only.
- Use sublinear term frequency and L2 normalization. Multiply each normalized feature by its coefficient to explain the score. The cutoff absorbs the intercept. Unrecognized inputs abstain in the demo. The original model's seven abstentions count as unflagged. Undefined precision is reported as zero.
- See [results.json](results.json) for counts, validation metrics and CSV checksum. Short messages, negation and emerging fraud tactics remain challenges. A future test should use newer independently labeled postings.

## Reproduce with Python 3.12

Download the ZIP from Kaggle as jobs.zip. From the repository root in a fresh virtual environment run

~~~sh
python -m pip install -r requirements.txt
python benchmark.py jobs.zip check.jsonl
python -m unittest -v
node verify.cjs check.jsonl
~~~

The optional last step uses Node.js to compare the demo's JavaScript decisions and rounded margins with Python on all held-out descriptions. Omit check.jsonl from the training command to skip exporting raw examples. Keep this file local. Training rebuilds results.json and index.html from template.html. Small floating-point differences are possible across platforms.

The original from-scratch Naive Bayes baseline remains in model.py with synthetic train.csv and test.csv. Running it separately will not overwrite the real-data demo.
