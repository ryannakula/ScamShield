# ScamShield | Explainable job posting classifier

**[Launch the live Streamlit dashboard](https://scamshield-ryannakula.streamlit.app/)** · Try a posting, inspect TreeSHAP contributions or compare model thresholds.

**[Download the full project](https://github.com/ryannakula/ScamShield/archive/refs/heads/main.zip)** and extract it. On Windows with Python 3.12 and the Python launcher installed, open **Start-ScamShield.cmd**. It sets up a virtual environment and starts Streamlit locally. Other platforms can use the commands below. Internet access is needed for installation and the first DistilBERT download. Use app.py for all nine scoring options.

## Ask ScamShield

Open the **Ask ScamShield** tab to ask about recruiter messages, payment requests, documents, scores and reporting options. Choose **Explain my review** to discuss the current posting, or type `Check: Pay a joining fee via UPI to confirm your job.` to run Outreach check in chat. Ask `Why?` for the latest result.

Open-ended questions use [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) via [llama.cpp](https://github.com/abetlen/llama-cpp-python) on the Streamlit server. Try *A recruiter offered me a remote job without an interview. What should I ask them?* Then ask *Draft a short reply.* The model sees up to three recent exchanges. It can make mistakes and cannot authenticate a recruiter, open links or access inboxes.

**How answers are chosen.** The classifier handles explicit message checks. Reporting, payment, account safety and score questions use reviewed answers when the topic is recognized. Other questions go to the small language model. Generated replies are marked Qwen3. The app falls back to guided answers when generation is unavailable or an output check rejects the answer. Select **Use guided answers only** under **How this chat works** to disable generation.

**Runtime.** The first generative turn downloads approximately 397 MB of [quantized weights](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF) and verifies a pinned SHA-256 digest before loading. A process-wide lock serializes generation. Each request starts a new prompt with session-local history. The CPU wheel is pinned for Python 3.11 to 3.13 on Linux x86-64, Windows x64 and Apple Silicon. Use Python 3.12 for the full project. Run `python verify_generative.py` to exercise generation and follow-ups.

**Privacy.** There is no external chat API or API key. The Streamlit server processes your input. Remove private details before submitting. Up to eight exchanges are kept in session memory. **Clear chat** removes that history and the chat result, leaving the separate posting editor unchanged.

## External evaluation

Choose **Outreach check** for unsolicited messages. Use **Tree + full text** for advertised vacancies. **Batch review** screens up to 250 messages in a UTF-8 CSV under 2 MB. Use one column named `text`, quote commas and remove confidential information. Download row numbers, review flags, scores, cutoffs, method and cues. Use **Fresh data** for the comparison.

### LinkedIn India

Try **LinkedIn recruiter DM** for a fictional interview request involving identity and bank details. The app screens pasted text and has no access to LinkedIn profiles or inboxes. See the [guide](india_guide.md) for verification steps. The dashboard opens with a black background and retains the light-mode switch.

We screened 949 descriptions from the [LinkedIn India archive](https://www.kaggle.com/datasets/michellemiranda/linkedin-jobs-dataset-for-india). After requiring 25 words and removing near duplicates against the Naukri and fraud archive sample, the public recruiting posts and other retained descriptions at 0.62 word-trigram cosine similarity, 798 remained. Both versions flagged the same 5. Labels are unknown. [Audit](audit_linkedin.py) · [Results](linkedin_results.json) · [Manifest](linkedin_manifest.json)

### Indian recruitment messages and the 80 simulated misses

Open **India scam guide** for [reported fraud patterns and official Indian advisories](india_guide.md). The seven groups below come from generated JobKavach messages. They do not measure how often these scams occur in India.

| Missed scenario | Earlier misses | Cue added to Outreach check |
|---|---:|---|
| Fake appointment | 12 | Payment for joining formalities or a seat |
| Government job impersonation | 12 | Security payment to confirm a posting |
| Placement agency | 12 | Plan purchase required to forward a CV |
| Identity theft | 9 | Interview request for ID and bank details together |
| Overseas offer | 12 | Payment for an overseas job reservation |
| Money mule | 12 | Personal account and crypto wallet transfers |
| Recruitment scheme | 11 | Investment tied to earnings and team building |

| Comparison at the same cutoff | Previous | Updated |
|---|---:|---:|
| Original simulated scams detected / 120 | 40 | 120 |
| False alarms / 96 simulated legitimate examples | 2 | 2 |
| Wider simulated training sample detected / 1,700 | 955 | 1,007 |
| False alarms / 1,680 simulated legitimate training examples | 93 | 93 |
| Public hiring posts flagged / 177 | 2 | 2 |
| Archived Naukri flags / 10,474 | 361 | 361 |

We inspected the 80 misses and developed additional rules using the same examples. The perfect replay reflects repeated templates. On the wider [JobKavach](https://huggingface.co/datasets/srujansrutha/jobkavach-india-job-scams) training split, 693 scams still passed. Both samples are development data. No labelled real-world Indian scam detection rate can be inferred.

**Public recruiting messages.** We screened top-level posts from 48 [Hacker News hiring threads](india_threads.json) across 2022, 2023, 2025 and 2026 via the [Algolia API](https://hn.algolia.com/api). We required 20 words, recruitment language and a mention of India or a selected Indian city within the first 180 characters. This can include multinational posts. We excluded near duplicates at word-trigram similarity of 0.62 against the earlier forum sample and other retained messages. Of 327 candidates, 177 remained. These are public posts with unknown authenticity, not verified recruiters or private conversations. Both versions flagged the same two. Only IDs and text hashes are published in the [manifest](recruiter_manifest.json).

**Regression checks.** The new rules only raise scores. No new rule fired on 26,100 earlier records across four archived comparisons. The original models and cutoff are unchanged. [Results](recruiter_results.json) · [Collection](collect_recruiters.py) · [Audit](audit_recruiters.py)

### Earlier India evaluation and error analysis

Try **UPI fee request** or **Hinglish job offer**. Both select Outreach check automatically. The underlying English models are unchanged. Additional rules combine payment requests, job context, rupee amounts and instructions to contact someone. A salary in rupees or a WhatsApp contact alone does not trigger these rules. Coverage of Romanized Hindi is limited. Do not submit private identifiers.

| Same examples at the original cutoff | Previous Outreach | Updated Outreach |
|---|---:|---:|
| Naukri India listings flagged out of 10,474 | 364 | 361 |
| Archived international recruitment fraud emails detected out of 23 | 14 | 14 |
| Selected Indian job SMS labelled spam detected out of 2 | 1 | 2 |
| Simulated Indian scam messages detected out of 120 | 28 | 40 |
| Simulated legitimate Indian messages flagged out of 96 | 2 | 2 |
| NYC listings flagged out of 6,481 on replay | 161 | 83 |
| Puget Sound reports detected out of 9 on replay | 8 | 8 |
| Earlier scam reports detected out of 30 on replay | 27 | 29 |
| Earlier control flags out of 5,179 on replay | 26 | 20 |
| Historical EMSCAD detections / false alarms | 97 / 57 | 97 / 57 |

**How to interpret the evidence.** The new 10,497-example comparison uses previously unused archived data. [Naukri listings](https://www.kaggle.com/datasets/promptcloud/naukri-job-listings-2020) are presumed genuine based on source. The [fraud email archive](https://www.kaggle.com/datasets/amineipad/phishingemaildataset) contains international messages. We selected 24 fraud-labelled recruitment offers by subject and scored only the bodies. Nine of the 23 retained emails still escaped detection. Differences in sources, years and writing style limit comparisons. This sample cannot estimate Indian scam prevalence or detection rates on real Indian recruiter conversations.

**Additional India checks.** Two hand-selected [SMS examples](https://www.kaggle.com/datasets/junioralive/india-spam-sms-classification) are labelled spam, with no independent fraud verification. [JobKavach](https://huggingface.co/datasets/srujansrutha/jobkavach-india-job-scams) supplied simulated messages. We used its synthetic India test rows marked scam or legitimate, excluding ambiguous labels. Training examples informed the rules. We inspected results and examples during development, including two Naukri flags caused by map references, so these are development comparisons. An independent Indian test with verified labels is still needed.

**Three earlier misses.** The updated check catches an employment attachment sent to students and a paid research pitch collecting a bundle of personal details. The tutoring inquiry lacks a strong payment or identity request and still passes. Of 161 NYC flags, 144 had no Outreach cue. For descriptions of at least 55 words with formal reporting language and multiple operational duties, the check discounts scores below 0.70 if no cues or sensitive requests intervene. This cleared 78 flags on replay.

**Reproduction.** We sorted Indian listings by a hash of their ID and sampled 12,500 candidates. We required at least 25 words and rejected hashed word-trigram cosine similarity of 0.62 or higher against earlier corpora and previously retained examples. Source archives can change. The manifest stores source, ID and the first 128 bits of each text's SHA-256 digest. Use a clean data directory when changing model weights because the score cache assumes fixed models. [Collection](india_data.py) · [Comparison](audit_india.py) · [Results](india_results.json) · [Manifest](india_manifest.json)

### Earlier municipal vacancy evaluation

| Sample | Previous Outreach | Current Outreach |
|---|---:|---:|
| NYC false alarms on 6,481 fresh listings | 506 (7.81%) | 161 (2.48%) |
| Fresh phishing reports caught | 8 / 9 | 8 / 9 |
| NYC false alarms on the earlier 1,069 listings | 59 | 19 |
| Earlier phishing reports caught | 21 / 30 | 27 / 30 |
| Historical EMSCAD detections and false alarms | 97 and 57 | 97 and 57 |

The new comparison covers 6,490 examples. We treated archived city listings as genuine based on their source. Only nine scam reports survived screening, so a single detection shifts recall by 11.1 percentage points. Performance on this mix can differ from private recruiting conversations. [Results by source](municipal_results.json) · [Text hashes](municipal_manifest.json)

**Why NYC postings triggered review.** Fifty of the original 59 flags had no Outreach cues. The underlying model score alone crossed the cutoff. For descriptions of at least 140 words combining a public mandate with formal duties or hiring requirements, the revised rule multiplies scores below 0.70 by 0.44 when Outreach cues are absent. It checks for application links and sensitive requests before lowering a score. We added the link safeguard after a historical fraudulent listing lost its flag. That safeguard restored the detection. The rule uses language in the vacancy and applies across employers.

**Where six detections came from.** On replay, four of the nine missed messages paired pay promises with application links or browser instructions. Two described paid research and asked for personal contact information. An attachment-based work offer, a research invitation and an initial tutoring inquiry still passed below the cutoff. These examples informed the rules.

**Sampling.** We screened six archived NYC exports by job ID and removed texts shorter than 25 words. We rejected hashed word-trigram cosine similarity of 0.62 or higher against earlier corpora and retained texts. Fresh refers to previously unused examples and includes older postings. We extracted the quoted messages from University of Puget Sound phishing reports. We also reviewed 2,327 top-level posts from the 2024 Hacker News hiring threads. The previous version flagged 27 and the current version flagged 27. Their true labels are unknown, so these posts are excluded from performance metrics. [Data collection and sources](municipal_data.py) · [Hiring threads](hiring_threads.json)

### Earlier evaluation on 5,209 examples

| Outreach check | Scams caught | Missed | Recall | Recruiting emails flagged | Public vacancies flagged |
|---|---:|---:|---:|---:|---:|
| Previous | 21 / 30 | 9 | 70.0% | 6 / 191 | 60 / 4,988 |
| Current | 21 / 30 | 9 | 70.0% | 6 / 191 | 60 / 4,988 |

Both versions made the same decisions on the fresh sample at the 0.3122 cutoff. Of 87 flags, 21 were reported scams (24.1% precision). New York City listings accounted for 59 of the 66 presumed false alarms. The other employer boards accounted for one. Use flags to prioritize human review.

**Analysis of the ten earlier misses.** Six were tutoring inquiries. Two involved third-party payment or a caregiver arranging a total quote. The revised rules flagged those two, a request for birth date and identity documents by email, a remote research offer requiring a resume and working number for details, and a proposal to represent a company that withheld its purpose. Four tutoring inquiries about availability, referrals or rates and a brief remote hiring ad still fell below the cutoff.

On that development sample, detections rose from 16 to 21 of 26 and false alarms held at 7 of 3,567. On historical EMSCAD both versions caught 97 of 161 with 57 false alarms. The first result measures replay of examples used to develop the rules. The fresh test showed no detection gain.

**Sources and limits.** The new test contains 10 Ohio University reports, nine Mount Holyoke reports and 11 Syracuse reports. It includes 191 previously unused public recruiting forwards selected for hiring and outreach language, up from 42 in the earlier sample. They include hiring teams and university labs. We inferred legitimacy from the archive and lack independent sender verification. Private recruiter conversations may differ. [MIT archive](https://mailman.mit.edu/pipermail/bioundgrd/) · [Syracuse Phish Bowl](https://its.syr.edu/phishbowl/) · [Article and message identifiers](screening_sources.json)

We included 1,069 NYC descriptions and 3,919 postings from 80 employer boards. We sampled up to 500 jobs per board, required 25 words and rejected hashed word-trigram cosine similarity of 0.62 or higher against earlier corpora and retained texts. Similar campaigns can remain. Source arrays give total, default flags, previous Outreach flags and current Outreach flags. [NYC Open Data](https://data.cityofnewyork.us/widgets/kpav-sd4t) · [Metrics](screening_results.json) · [Text hashes](screening_manifest.json)

### Earlier recruiting email evaluation

ScamShield opens in dark mode. Turn on **Light mode** at the top to switch the palette for your session. Choose **Outreach check** for direct messages. Try the equipment paycheck and interview code examples to see which cues affect a decision.

| Evaluation on 3,593 examples | Scams caught | Missed | Recruiting emails flagged | Vacancy flags | Recall |
|---|---:|---:|---:|---:|---:|
| Tree + full text | 4 / 26 | 22 | 0 / 42 | 32 / 3,525 | 15.4% |
| Previous Outreach | 15 / 26 | 11 | 0 / 42 | 7 / 3,525 | 57.7% |
| Revised Outreach before error review | 15 / 26 | 11 | 0 / 42 | 7 / 3,525 | 57.7% |
| Current Outreach after error review | 16 / 26 | 10 | 0 / 42 | 7 / 3,525 | 61.5% |

**What changed on the new data?** The first comparison showed no improvement. After inspection, we added a rule for an attached check, a request to buy work supplies and mobile deposit instructions appearing together. This caught one more scam on replay. The additional detection needs confirmation on unseen data. The latest version kept every earlier detection. Both Outreach versions flagged the same seven public postings. Historical EMSCAD results stayed at 97 of 161 detected with 57 false alarms.

**The 11 original misses.** These informed development on the previous 2,123 examples. The revised rules caught nine of them. Detection rose from 86 to 95 of 97 and false alarms stayed at two of 2,026. No model weights or cutoffs changed.

| Cases | Evidence evaluated together | Outcome on replay |
|---:|---|---|
| 3 | Full name and year of study requested for a stipend or to see a job description | Flagged |
| 3 | Generic beneficiary greeting, job offer and a direct application prompt | Flagged |
| 1 | Interview code plus a request to reply with a messaging account ID | Flagged |
| 1 | Government ID and Social Security number requested by email | Flagged |
| 1 | Personal assistant pay promise, minimal hours and an application link | Flagged |
| 2 | A resume review invitation and an alumni introduction asking for a reply | Still missed. Both resemble legitimate introductions. |

**What counts as a recruiting email?** We used 42 actual forwards from the [MIT biology undergraduate archive](https://mailman.mit.edu/pipermail/bioundgrd/), including [recruiter outreach](https://mailman.mit.edu/pipermail/bioundgrd/2019-May/006479.html), hiring notices and invitations to campus events. These public messages are presumed genuine based on context. Sender identity was not independently verified. They do not represent private recruiter conversations. Zero flags on this small sample cannot guarantee zero false alarms.

**Sampling.** The new batch also includes 15 [Brown alerts](https://it.brown.edu/alerts/phish-bowl), 11 [Arizona alerts](https://security.arizona.edu/phishing_alerts) and postings from 54 employer boards. We selected recruiting forwards by subject and recruiter language, removed identifiable headers, sampled up to 340 postings per board by hashed ID and required at least 25 words. We excluded four unrelated alerts before scoring. We rejected word-trigram cosine similarity at or above 0.62 against earlier texts and retained examples. Similar campaigns can remain. The larger sample includes fewer scams than the previous batch, and most controls are employer postings.

See [collection inputs](field_sources.json), [hashed manifest](field4_manifest.json) and [paired results](field4_results.json). Source counts give total, default flags, previous flags and current flags. The locked column records the first comparison before the equipment rule. The public repo omits raw messages.

### Earlier evaluation on 2,123 examples

| Method | Caught | Missed | False alarms | Recall |
|---|---:|---:|---:|---:|
| Tree + full text | 37 / 97 | 60 | 32 / 2,026 | 38.1% |
| Previous Outreach | 85 / 97 | 12 | 2 / 2,026 | 87.6% |
| Current Outreach | 86 / 97 | 11 | 2 / 2,026 | 88.7% |

The new check flagged one more reported scam and kept all previous detections. Both versions flagged the same two employer postings. The default for advertised vacancies remains Tree + full text. Historical Outreach results stayed at 97 of 161 scams caught and 57 false alarms. The underlying models and 0.3122 cutoff are unchanged.

**Why the six earlier messages slipped through**

| Earlier cases | What the previous rules missed | New evidence for review |
|---|---|---|
| UCLA 9 and Arizona e16b09ca3a4f6a4a | Instructions to contact someone by text were phrased indirectly | Remote research work, weekly pay and recruitment by text |
| UCLA 17 | A student greeting and application link used unfamiliar pay wording | Remote research, weekly compensation and a click-to-apply request addressed to students |
| UCLA 18 and 21 | Structured qualifications made the message resemble a vacancy | Remote research with weekly pay and a request for student ID or a class schedule |
| UCLA 23 | An equipment task appeared after apparent acceptance | Onboarding language combined with urgent equipment pricing or ordering |

All six were flagged on replay, moving the earlier sample from 31 to 37 of 37 with zero false alarms on 1,456 controls. These messages informed development. The new comparison above excludes them. A review flag alone cannot establish fraud.

**New data and limits.** We selected job-related entries from [Brown University's Phish Bowl](https://it.brown.edu/alerts/phish-bowl), extracted message bodies, removed identifiable headers and filtered out warnings, short messages and ambiguous examples. One payroll-change request was excluded after initial scoring because it offered no job. Including it, the comparison was 85 versus 86 detections out of 98. The updated rules were fixed before scoring this batch.

The final sample has 97 reported phishing messages, two messages labeled legitimate by Brown and 2,024 presumed genuine vacancies from 20 additional employer boards. We sampled up to 500 postings per board by hashed ID and rejected word-trigram cosine similarity of 0.62 or higher against prior corpora and earlier retained examples. Templates may still overlap. Only two genuine emails were available. The observed false-alarm rate mainly reflects public postings and the gain of one detection needs independent confirmation.

[Scoring results](expanded_results.json) list counts per source in the order total, default flags, previous flags and current flags. The [hashed manifest](expanded_manifest.json) identifies retained items. [Collection code](expand.py) uses [Brown article slugs](brown_sources.json) and public Greenhouse feeds. Raw text stays local.

### Previous 1,493-example evaluation

| December 2026 expanded sample | Caught | Missed | False alarms | Recall |
|---|---:|---:|---:|---:|
| Tree + full text | 6 / 37 | 31 | 3 / 1,456 | 16.2% |
| Outreach v1 | 30 / 37 | 7 | 0 / 1,456 | 81.1% |
| Outreach v2 | 31 / 37 | 6 | 0 / 1,456 | 83.8% |

One additional Arizona message was caught. No previous detections were lost. The new rules check short messages for combinations of targeted selection, role, response and pay language. Structured ads and explicit warnings bypass the new rules. Existing scores and the 0.3122 cutoff remain in place. A flag calls for human review.

**How strong is the evidence?** The sample includes 20 [UCLA alerts](sources_ucla.json), 17 [Arizona alerts](https://security.arizona.edu/phishing_alerts) and presumed genuine vacancies from 17 employer boards. Public ads differ from legitimate direct messages, so zero observed false alarms cannot predict inbox performance. Only 37 positives means one case moves recall by 2.7 percentage points. The first revision added one historical false alarm. We narrowed generic offer language and reran both sets. Treat this comparison as exploratory. Both Outreach versions caught 97 of 161 historical scams with 57 false alarms on 3,743 controls.

We reviewed the boundaries of quoted messages, removed identifiable alert commentary and filtered texts shorter than 25 words. We sampled up to 180 jobs per Greenhouse board by hashed ID. We rejected hashed word-trigram cosine similarities of 0.62 or higher against prior corpora or earlier retained examples. Similar campaigns may remain. [Source counts and scores](outreach_results.json) give total, default flags, previous flags and current flags per source. [Manifest](outreach_manifest.json) records source, key and SHA-256 of cleaned text. Raw messages stay local.

### Earlier 221-example evaluation

The earlier sample informed the new rules. The following table uses the previous Outreach version.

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
python assemble.py data
python outreach_audit.py data
python expand.py data
python expanded_audit.py data
python collect_field.py data
python audit_field.py data
python collect_screening.py data
python audit_screening.py data
python municipal_data.py data
python audit_municipal.py data
python india_data.py data
python audit_india.py data
python collect_recruiters.py data
python audit_recruiters.py data
python audit_linkedin.py data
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

The blend missed 90 scams. The small gain on this reused test split needs independent confirmation.

Run the dashboard locally with Python 3.12 from the repository root.

~~~sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
~~~

- **Review a posting** compares nine model configurations. TreeSHAP explains the XGBoost component only. Its signed feature contributions plus the base value reproduce the raw margin. The legacy HTML viewer instead uses branch averages.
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
- **Explanations.** The legacy HTML viewer computes a score minus the cutoff. Each split contributes the change from an equal-weight average of its child nodes to the chosen child. The four strongest changes per direction are displayed in raw log-odds units. These are path-based heuristics, not calibrated probabilities or causal effects.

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

The first training command regenerates baseline.json. The second trains both tree models and builds results.json and the self-contained index.html from template.html. The optional check.jsonl contains job text and Python margins. Keep it local. Omit that argument to skip exporting examples. The Node.js check compares 3,904 JavaScript predictions and rounded margins with Python. Without a file argument it runs quick export checks.

The original synthetic Naive Bayes implementation remains in model.py with train.csv and test.csv for study.
