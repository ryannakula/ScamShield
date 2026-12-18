# ScamShield | Explainable job posting classifier

**[Launch the live Streamlit dashboard](https://scamshield-ryannakula.streamlit.app/)** · Try a posting, inspect TreeSHAP contributions or compare model thresholds.

**[Download the offline demo](https://github.com/ryannakula/ScamShield/archive/refs/heads/main.zip)**, extract it and open **index.html**. Paste a job description or try the fee disclaimer example. All predictions run locally in your browser.

## External evaluation

In the [live app](https://scamshield-ryannakula.streamlit.app/), choose **Outreach check** for unsolicited recruiting messages. **Fresh data** compares it with the default. The offline demo still runs the original XGBoost model.

| December 2026 follow-up | Scams caught | Missed | False alarms | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Tree + full text | 2 / 13 | 11 | 2 / 208 | 50.0% | 15.4% |
| Outreach check | 8 / 13 | 5 | 1 / 208 | 88.9% | 61.5% |

**Why keep both?** On the historical EMSCAD test the two methods caught 97 of 161 scams each, but outreach raised 57 false alarms versus 51. Tree + full text stays the default for ordinary vacancies.

**What changed.** This is a rule adjustment on top of existing scores. It checks combinations of pay promises, direct solicitation, personal details, contact requests and money transfers. It ignores locally negated phrases and avoids counting a phone number twice. Strong combinations can raise the score to 0.8. For structured vacancies with weak scores below 0.5, the rule multiplies the score by 0.6 unless the higher-priority rule fires. Neither adjustment is a probability. The review cutoff remains 0.3122. TreeSHAP explains only the tree component.

### Where the examples came from

- Development used [VCU Phishing Net](https://blogs.vcu.edu/phishing/) and Zoox. An exploratory check against [UVic Phish Bowl](https://onlineacademiccommunity.uvic.ca/phishbowl/), Palantir and Duolingo revealed that warning language triggered false alarms. Remote OK posts had unknown labels and were excluded from the labeled comparison.
- The first [Arizona alert](https://security.arizona.edu/phishing_alerts) batch used the job title query. The initial approach caught 18 of 28 with two false alarms on 134 employer posts. After inspecting errors, the revised rules caught 22 with zero false alarms on that same batch. Treat it as development evidence.
- The follow-up searched Arizona alerts for assistant, employment and opportunity. It used different postings from nine boards spanning Blue Bottle Coffee, Figma, Glossier, GoodLeap, Job&Talent, Robinhood, Sweetgreen, The Black Tux and Twitch. [Source counts and hashed manifest](followup.json) list retained examples. Source arrays give total, baseline flags and outreach flags.
- We removed email headers and security commentary where identifiable, filtered short texts, screened for word-trigram overlap at Jaccard 0.45 and excluded high TF-IDF similarity (0.85 or higher) to prior corpora. This reduces duplication without guaranteeing unique campaigns.

**Limits.** These are newly collected examples including historical alerts. University phishing alerts are positive proxies and employer postings are presumed genuine. Source and class are confounded. The follow-up shares the Arizona archive with the pilot, and one board accounts for half the controls. One additional scam changes recall by 7.7 points. These results cannot establish a general improvement across job boards.

### Repeat the evaluation

After running the training pipeline below, run the following in order. Public feeds change, so exact reproduction needs the original local snapshots. Codes, source IDs, hashes and aggregate counts are included instead of private message text. The [initial experiment](external_results.json) and [first Arizona comparison](field_results.json) preserve earlier failures.

~~~sh
python external_data.py data
python audit.py data --final
python field_test.py data --final
python followup.py data
python verify_outreach.py
~~~

## Fine-tuning and model selection

**The new dashboard default catches 26 more scams with 12 fewer false alarms** than the former Blend on the same 3,904 historical test ads. It combines 60% XGBoost with 40% logistic regression on full-description hashed word unigrams and bigrams. The tuned transformer remains selectable. The best result came from the full-description features.

| Model | Caught / 161 | False alarms | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Previous Blend | 71 | 63 | 52.99% | 44.10% | 48.14% |
| Frozen control, 32 tokens | 24 | 60 | 28.57% | 14.91% | 19.59% |
| Tuned DistilBERT | 38 | 62 | 38.00% | 23.60% | 29.12% |
| Tree + tuned | 73 | 58 | 55.73% | 45.34% | 50.00% |
| Hybrid with all three | 69 | 32 | 68.32% | 42.86% | 52.67% |
| Full text | 94 | 58 | 61.84% | 58.39% | 60.06% |
| **Tree + full text** | **97** | **51** | **65.54%** | **60.25%** | **62.78%** |

The default still missed 64 scams. Select Hybrid for a more conservative alternative. TreeSHAP explains only XGBoost, including when shown alongside a separate model.

**Fine-tuning.** The last encoder LayerNorm scale and bias (1,536 parameters) and a tanh classification head train jointly with Adam. All earlier weights stay frozen. Mean pooling commutes with the shared affine scale and bias, so cached normalized states give the same gradients. Inputs use the first 768 characters truncated to 32 tokens including special tokens. A paired frozen control trains only the head. Both used 12 epochs, choosing by validation average precision. Each model has its own cutoff.

**Selection and limits.** After an initial F1 experiment, we changed to maximizing validation recall under 66 false alarms, one below the previous validation count. Ties favor fewer false alarms. The winning configuration caught 66 validation scams with 63 false alarms. We expanded the candidate set after reviewing exploratory results. This test split has been reused, so the reported gain is exploratory and needs confirmation on fresh data. Batched and single-post quantization may differ slightly. See [all metrics and cutoffs](tuning.json).

## Streamlit dashboard

### Earlier frozen-model experiment

**Four additional scams detected, ten additional false alarms.** The blend led on validation F2 (37.70% versus 34.46% for XGBoost), so it was the previous dashboard default. It trades precision and accuracy for recall. The standalone short-context model caught only two scams at its validation cutoff and should be treated as experimental.

| Model | Scams caught / 161 | False alarms | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | 67 | 53 | 96.23% | 55.83% | 41.61% | 47.69% |
| Frozen DistilBERT + logistic head | 2 | 4 | 95.82% | 33.33% | 1.24% | 2.40% |
| Blend | 71 | 63 | 96.08% | 52.99% | 44.10% | 48.14% |

[Validation and test results](comparison.json) · [Dashboard source](app.py) · [Training pipeline](contextual.py)

The blend missed 90 scams. The small gain on this reused test split needs independent confirmation. The offline HTML demo still uses XGBoost only.

Run the dashboard locally with Python 3.12 from the repository root.

~~~sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
~~~

- **Review a posting** compares nine model configurations. TreeSHAP explains the XGBoost component only. Its signed feature contributions plus the base value reproduce the raw margin. The original HTML demo instead uses branch averages.
- **Compare models** lets you change the cutoff and explore false alarms versus missed scams on the same 3,904 test descriptions. The slider uses aggregated counts. It never changes the deployed threshold.
- **How it works** summarizes model inputs, validation and limitations. The Streamlit server receives submitted text. Use public examples without personal data.

### Contextual model

The frozen [DistilBERT checkpoint](https://huggingface.co/Xenova/distilbert-base-uncased/tree/5d73105e39e322b779ff7a8fcd11530fa579165b) runs through quantized ONNX Runtime. On first use the app downloads the tokenizer and encoder, checking both SHA-256 digests. No job text goes to Hugging Face. To limit CPU costs, the tokenizer reads the first 512 characters and retains up to 24 tokens including special tokens. A balanced logistic classifier learns from 954 mean-pooled vocabulary logits (every 32nd coordinate of 30,522). Training-only standardization is folded into the classifier weights. Only the classifier is trained. The blend uses 75% XGBoost and 25% contextual score. Scores are uncalibrated.

The benchmark uses batches of 32 distinct token sequences. Live single-example quantization can produce small score differences. The short context misses evidence later in a posting. For fresh evidence of generalization, evaluate on recent job ads from new sources.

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

Download the Kaggle archive as data/emscad.zip in a local data folder. In a fresh virtual environment run

~~~sh
python -m pip install -r requirements.txt
python benchmark.py data/emscad.zip
python trees.py data/emscad.zip check.jsonl
python contextual.py data
python encoder.py data
python lexical.py data
python tune.py data
python verify_tuning.py
python verify_export.py data
python verify_shap.py check.jsonl
python verify_app.py
python -m unittest -v
node verify.cjs check.jsonl
~~~

The contextual training command exports head.json, comparison.json and the threshold counts in curves.json. Keep the data folder private. Run verify_app.py with network access for the first encoder download or set SCAMSHIELD_CACHE to the data folder.

The first training command regenerates baseline.json. The second trains both tree models and builds results.json and the self-contained index.html from template.html. The optional check.jsonl contains job text and Python margins. Keep it local. Omit that argument to skip exporting examples. The Node.js check compares 3,904 JavaScript predictions and rounded margins with Python. Without a file argument it runs quick demo checks.

The original synthetic Naive Bayes implementation remains in model.py with train.csv and test.csv for study.
