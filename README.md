# ScamShield | Explainable job posting classifier

Can a model tell the difference between **“pay a registration fee”** and **“no registration fee”**? This one struggles. Explore why by changing individual words and inspecting the evidence behind each prediction.

**[Download the project](https://github.com/ryannakula/ScamShield/archive/refs/heads/main.zip)**, extract it and open **index.html** in a modern browser. No packages, network calls or API keys. Try the three examples or paste a job description.

## Reproduce the experiment

With Python 3.10+ in the project directory, run

~~~sh
python model.py
python -m unittest -v
~~~

The first command trains the model, prints errors on the test set and embeds its weights in a standalone HTML page. The second checks example predictions, missing vocabulary, split overlap, regression counts and whether the demo matches the Python export.

## Inside the model

1. Extract lowercase English words. Label 1 represents a suspicious message and 0 an ordinary one.
2. Count words separately in each class. Add one to every count and normalize by the class token count plus vocabulary size.
3. Compute each word's weight as log P(word | suspicious) minus log P(word | ordinary).
4. Add the log class prior odds and all known word weights. Flag positive totals and abstain when no words are recognized. The browser groups repeated terms to show their combined influence.

## Evaluation

I used 32 synthetic training snippets and 12 separate synthetic test snippets, evenly balanced across classes. All examples were written for this project. They do not measure performance on real job boards.

| Actual class | Flagged | Below threshold |
| --- | ---: | ---: |
| Suspicious | 5 | 1 |
| Ordinary | 3 | 3 |

Precision **62.5%** · Recall **83.3%** · F1 **71.4%** · Accuracy **66.7%**. Always predicting ordinary gives 50% accuracy here. Each additional missed suspicious example changes recall by 16.7 percentage points.

### Error analysis

- **False alarm** — “No registration fee is charged to candidates” contains fee-related words. The bag-of-words representation discards word order.
- **Miss** — A request to purchase vouchers and forward their numbers uses vocabulary absent from training. Familiar connecting words dominate the result.
- **Next experiment** — Compare word bigrams against this baseline on a larger licensed corpus, grouping near-duplicate postings before splitting. Choose a review threshold on validation data and evaluate once on a fresh test set.

This is a learning project. A low score cannot establish that a job is genuine. The model does not verify companies, salaries or links.
