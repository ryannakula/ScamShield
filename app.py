"""Run with streamlit run app.py."""
import html
import os
import re
import tempfile
from pathlib import Path

import streamlit as st

from inference import NAMES, TERMS, booster, contextual_score, download, explain, read

st.set_page_config(page_title="ScamShield · Job review lab", page_icon="🔎", layout="wide")
report = read("comparison.json")
experiment = read("tuning.json")
new_models = ["Tree + full text", "Full text", "Tuned DistilBERT", "Tree + tuned", "Hybrid"]
for split in ("validation", "test"):
    report[split].update({k: experiment[split][k] for k in new_models})
winner = experiment["candidate"]
field = read("india_results.json")
audit = read("recruiter_results.json")
mode = "Outreach check"
report["validation"][mode] = {"cutoff": field["cutoff"]}
report["test"][mode] = field["historical"]["after"]
models = [winner, mode] + [k for k in report["validation"] if k not in (mode, winner)]
examples = {
    "Custom text": "",
    "UPI fee request": "Your job is confirmed. Pay a joining fee of \u20b92,000 through UPI to reserve your spot.",
    "Hinglish job offer": "Ghar se kaam karein. Roz \u20b93,000 kamaiye. WhatsApp par join karo.",
    "LinkedIn recruiter DM": "Hi, I saw your profile on LinkedIn. Move to WhatsApp and send your Aadhaar and bank account number to receive your interview link.",
    "Interview documents": "Please submit your Aadhaar and bank account number to get the interview link.",
    "Job confirmation payment": "Transfer Rs 3500 as a security amount to confirm your posting on the merit list.",
    "Weekly pay link": "Earn $400 weekly. Copy and paste the link into your web browser to sign up.",
    "Tutoring payment": "I need a tutor for my daughter. Please send your address for an advance payment by cheque.",
    "Equipment paycheck": "A paycheck for office supplies is attached. Please make a mobile deposit today.",
    "Interview code": "For your interview, reply with your Teams ID. Your accreditation code is SAMPLE.",
    "Research offer": "Remote research assistants get paid weekly. Contact us by text message for the job description.",
    "Shortlisted message": "You have been shortlisted for a remote assistant role. Visit our employment portal to accept the position.",
    "Deposit request": "Work from home! We are looking for an online assistant to process payments. Earn weekly cash. Contact us today and pay a refundable security deposit to receive your equipment.",
    "Data analyst": "We are hiring a data analyst to join our analytics team. You will write SQL queries, build dashboards and work with product managers to evaluate customer experiments. Apply through our careers portal.",
    "Fee disclaimer": "No registration fee is charged to candidates.",
}


@st.cache_resource
def load_tree():
    return booster()


@st.cache_resource
def load_encoder(tuned):
    if tuned:
        from encoder import encoder
    else:
        from contextual import encoder
    folder = Path(os.environ.get("SCAMSHIELD_CACHE", tempfile.gettempdir()+"/scamshield-v1"))
    download(folder)
    return encoder(folder)


def contributions(values, shap):
    st.subheader("What shaped the XGBoost score?")
    st.caption("TreeSHAP · Six largest contributions in log-odds. Orange pushes toward review. Teal pushes away.")
    order = abs(shap[:-1]).argsort()[::-1][:6]
    scale = max(abs(shap[order[0]]), 1e-10)
    bars = []
    for i in order:
        value = float(shap[i])
        label = NAMES[i]
        if i < len(TERMS):
            label = ("Contains “" if values[i] else "Missing “") + label + "”"
        else:
            label += f" ({int(values[i])})"
        width = abs(value)*49/scale
        start = 50-width if value < 0 else 50
        color = "#5EEAD4" if value < 0 else "#FFAC75"
        bars.append(f"""<div style="display:grid;grid-template-columns:37% 42% 21%;align-items:center;margin:11px 0;font-size:14px">
        <span>{html.escape(label)}</span>
        <div style="background:linear-gradient(90deg,#292929 49.7%,#A3A3A3 50%,#292929 50.3%);border-radius:5px">
        <div style="margin-left:{start}%;width:{width}%;height:12px;background:{color};border-radius:3px"></div></div>
        <b style="text-align:right;color:{color}">{value:+.3f}</b></div>""")
    st.html("".join(bars))
    st.caption(f"Base {shap[-1]:+.3f}  +  all feature effects {shap[:-1].sum():+.3f}  =  raw margin {shap.sum():+.3f}. "
               "These effects describe the tree model only. They do not explain the language model.")


st.html("""<style>
[data-testid="stApp"], [data-testid="stHeader"] {
    background-color: #000;
    color: #fafafa;
}
[data-testid="stCaptionContainer"] p {color: #c9c9c9}
[data-baseweb="select"] > div, [data-baseweb="textarea"], textarea {
    background-color: #191919;
    color: #fafafa;
    border-color: #626262;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
    background: #171717;
    color: #fafafa;
}
[data-testid="stMarkdownContainer"] a {color: #75ead3}
</style>""")
brand, appearance = st.columns([3, 2], vertical_alignment="center")
brand.caption("SCAMSHIELD   /   APPLIED NLP")
light = appearance.toggle("Light mode", value=False, help="Turn off for dark mode.")
# Transform the entire rendered palette, including canvas tables and floating menus.
if light:
    st.html("""<style>
    html { background: #ffffff }
    [data-testid="stApp"], [data-baseweb="popover"], [role="tooltip"] { filter: invert(1) hue-rotate(180deg) }
    </style>""")
st.title("ScamShield | Job fraud screening")
st.write("Check a job offer, screen a CSV or open **Ask ScamShield** for help.")
review, chat, batch, compare, external, scams, notes = st.tabs(["Review a posting", "Ask ScamShield", "Batch review", "Compare models", "Fresh data", "India scam guide", "How it works"])
current_review = None
with review:
    left, right = st.columns([1, 1.1], gap="large")
    with left:
        def choose_example():
            if st.session_state.example in ("UPI fee request", "Hinglish job offer", "Interview documents", "Job confirmation payment", "LinkedIn recruiter DM"):
                st.session_state.scorer = mode

        sample = st.selectbox("Message or example", list(examples), key="example", on_change=choose_example)
        if sample == "LinkedIn recruiter DM":
            st.caption("Fictional example. Paste redacted text only. ScamShield cannot verify LinkedIn profiles.")
        text = st.text_area("Job description or message", examples[sample], key=sample, height=190, max_chars=20000)
        st.caption("Use public text only. The app processes input on the server. Remove personal and confidential details.")
        st.caption("For LinkedIn, WhatsApp or SMS offers, select Outreach check. Remove phone numbers, Aadhaar numbers and UPI IDs before pasting.")
        choice = st.selectbox("Scoring model", models, index=models.index(winner), key="scorer")
        if choice in ("Full text", "Tree + full text", mode):
            st.caption("Uses words and phrases throughout the description. Tree + full text combines 60% XGBoost and 40% text score.")
        elif choice != "XGBoost":
            limit = 32 if choice in new_models else 24
            st.caption(f"DistilBERT reads the opening {limit} tokens including special tokens. The first run downloads a 68 MB model.")
        st.caption("Results update after you leave the text box. A low score cannot establish that an employer is genuine.")
    with right:
        if not re.search("[a-zA-Z]", text):
            with st.container(border=True):
                st.markdown("**Check a job offer**")
                st.write("Paste a redacted message or choose an example to see why it might need review.")
                st.caption("Outreach recognizes some Hinglish phrases. Full Hindi text is unsupported.")
        else:
            scores, shap, values = explain(load_tree(), [text])
            score = float(scores[0])
            matches = []
            selected = choice
            if choice in ("Full text", "Tree + full text", mode):
                from lexical import vectorize, predict
                full = float(predict(vectorize([text]), read("lexical.json"))[0])
                score = full if choice == "Full text" else .6*score+.4*full
                st.caption(f"XGBoost {scores[0]:.3f} · Full text {full:.3f}")
                if choice == mode:
                    from outreach import outreach_check
                    raw = float(score)
                    score, matches = outreach_check(raw, text)
                    st.write("**Outreach cues**")
                    st.write(" · ".join(matches) or "No matching cues")
                    reason = ("Outreach cues raised the review score." if score > raw else
                              "Structured vacancy language lowered the score." if score < raw else
                              "No adjustment applied.")
                    st.caption(f"Base score {raw:.3f}. {reason} These rules are separate from TreeSHAP.")
            elif choice != "XGBoost":
                try:
                    with st.spinner("Reading the opening with DistilBERT…"):
                        if choice in new_models:
                            from inference import tuned_score
                            context, full = tuned_score(load_encoder(True), text, choice == "Hybrid")
                            if choice == "Hybrid":
                                score = .5*score + .3*full + .2*context
                                st.caption(f"Full text {full:.3f}")
                            elif choice == "Tree + tuned":
                                score = .75*score + .25*context
                            else:
                                score = context
                        else:
                            context = contextual_score(load_encoder(False), text)
                            score = context if choice == "DistilBERT" else .75*score+.25*context
                    st.caption(f"XGBoost {scores[0]:.3f} · DistilBERT {context:.3f}")
                except (OSError, ValueError, RuntimeError):
                    selected = "XGBoost"
                    st.warning("The encoder is unavailable. Showing XGBoost only.")
            cutoff = report["validation"][selected]["cutoff"]
            with st.container(border=True):
                st.caption(selected.upper() + "   /   REVIEW DECISION")
                st.subheader("Flagged for review" if score >= cutoff else "Below review threshold")
                st.progress(min(1.0, max(0.0, float(score))))
                st.caption(f"Score {score:.3f} · Cutoff {cutoff:.3f} · Scores are not calibrated fraud probabilities.")
            current_review = dict(method=selected, score=score, cutoff=cutoff, review=score >= cutoff,
                                  cues=" · ".join(matches) if selected == mode else "See the TreeSHAP chart in Review a posting for the tree model's main features.")
            contributions(values[0], shap[0])

with chat:
    from chat_help import reply
    from generative import Assistant, needs_ai

    @st.cache_resource(show_spinner=False)
    def chat_model():
        return Assistant()

    def classify_message(offer):
        from inference import matrix
        from lexical import predict, vectorize
        from outreach import outreach_check
        raw = .6*load_tree().inplace_predict(matrix([offer])) + .4*predict(vectorize([offer]), read("lexical.json"))
        value, cues = outreach_check(float(raw[0]), offer)
        limit = field["cutoff"]
        return dict(method=mode, score=value, cutoff=limit, review=value >= limit, cues=" · ".join(cues))

    title, clear = st.columns([4, 1], vertical_alignment="center")
    title.subheader("Ask ScamShield")
    if clear.button("Clear chat", key="clear_chat", width="stretch"):
        st.session_state.pop("chat_log", None)
        st.session_state.pop("chat_result", None)
    st.caption("Generative AI for job scam questions and follow-ups. Answers can be wrong. The server processes your text. Remove private details first.")
    with st.expander("How this chat works"):
        st.write("Qwen3 runs on the app server and uses the last three exchanges. The first AI reply may take longer while the model loads. Payment, reporting and account safety questions use reviewed guidance. Start with Check: to use the Outreach classifier.")
        st.checkbox("Use guided answers only", key="guided_only")
    log = st.session_state.setdefault("chat_log", [])
    shortcuts = st.columns(3)
    prompt = None
    for col, label in zip(shortcuts, ["Explain my review", "Should I pay a fee?", "I already paid"]):
        if col.button(label, width="stretch"):
            prompt = label
    thread = st.container()
    with st.container():
        typed = st.chat_input("Ask a question or type Check: followed by a redacted offer", max_chars=4000)
    if typed or prompt:
        display, response, latest = reply(typed or prompt, classify_message,
                                          st.session_state.get("chat_result"), current_review)
        question = typed or prompt
        if not st.session_state.guided_only and needs_ai(question, latest or current_review):
            history = [(q, a.removeprefix("AI answer / ")) for q,a in log]
            with st.spinner("Preparing an AI answer. The first request loads the model..."):
                try:
                    generated = chat_model().answer(question, history, response)
                except (ImportError, OSError, RuntimeError, ValueError, TimeoutError, MemoryError) as exc:
                    import logging
                    logging.warning("Chat runtime unavailable (%s, status %s)", type(exc).__name__, getattr(exc, "code", "-"))
                    generated = None
            if generated:
                response = "AI answer / " + generated
            else:
                response = "**Guided fallback** · No AI answer available for this question.\n\n" + response
        st.session_state.chat_result = latest
        log.append((display, response))
        del log[:-8]
    def render_answer(response):
        if response.startswith("AI answer / "):
            st.caption("GENERATIVE AI  /  QWEN3")
            st.text(response.removeprefix("AI answer / "))
        else:
            st.markdown(response)

    with thread:
        if not log:
            with st.chat_message("assistant"):
                st.markdown("Ask me about a recruiter or a suspicious offer. Try **How can I politely ask for proof of a job opening?** To check an offer, try **Check: Pay a joining fee via UPI to confirm your job.**")
        if len(log) > 1:
            with st.expander("Earlier messages"):
                for display, response in log[:-1]:
                    with st.chat_message("user"):
                        st.text(display)
                    with st.chat_message("assistant"):
                        render_answer(response)
        for display, response in log[-1:]:
            with st.chat_message("user"):
                st.text(display)
            with st.chat_message("assistant"):
                render_answer(response)

with batch:
    import csv
    from batch_review import screen

    st.subheader("Screen up to 250 messages")
    st.write("Upload a UTF-8 CSV with one column named text. Quote messages containing commas. Remove personal or confidential information before uploading to the server.")
    method = st.radio("Type of text", [winner, mode], horizontal=True,
                      help="Use Outreach check for unsolicited messages and Tree + full text for ordinary vacancies.")
    upload = st.file_uploader("CSV up to 2 MB", type="csv")
    if upload is not None:
        try:
            results, export = screen(upload.getvalue(), load_tree(), method == mode, report["validation"][method]["cutoff"])
        except (ValueError, csv.Error) as exc:
            st.error(str(exc))
        else:
            st.write(f"**{sum(r['review'] for r in results)} of {len(results)} flagged** for human review. Row numbers start at 1 after the header.")
            st.dataframe(results, hide_index=True, width="stretch")
            st.download_button("Download results", export, "scamshield-results.csv", "text/csv")
            st.caption("The report omits submitted text. A low score does not establish legitimacy.")

with compare:
    old = report["test"]["Blend"]
    new = report["test"][experiment["candidate"]]
    st.info(f"Compared with the previous Blend, {experiment['candidate']} changed scams caught by "
            f"{new['tp']-old['tp']:+d} and false alarms by {new['fp']-old['fp']:+d} on the same test set.")
    st.subheader("What happens when the cutoff moves?")
    st.caption("3,904 historical postings · 161 labeled fraudulent · 3,743 ordinary")
    model = st.selectbox("Explore a model", models, index=models.index(winner))
    default = report["validation"][model]["cutoff"]
    simulate = st.toggle("Experiment with a different threshold")
    if simulate:
        threshold = st.slider("Review cutoff (%)", 0, 100, round(default*100))
        row = field["curve"][threshold] if model == mode else read("tuned_curves.json" if model in new_models else "curves.json")[model][threshold]
        st.caption("This simulation leaves the deployed threshold unchanged.")
    else:
        st.caption(f"Validation-selected cutoff {default:.4f}")
        row = report["test"][model]
    for col, key, label in zip(st.columns(4), ["tp", "fn", "fp", "tn"],
                               ["Scams caught", "Scams missed", "False alarms", "Correctly cleared"]):
        col.metric(label, f"{row[key]:,}", border=True)
    st.subheader("Results at the original cutoffs")
    table = []
    for name, m in report["test"].items():
        table.append({"Model": name, "Caught": m["tp"], "False alarms": m["fp"],
                      **{k.title(): f"{m[k]:.2%}" for k in ["precision","recall","f1","accuracy"]}})
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Always predicting ordinary gives 95.88% accuracy and catches zero scams. Compare recall and false alarms together.")
with scams:
    st.markdown(Path(__file__).with_name("india_guide.md").read_text(encoding="utf8"))
    st.subheader("Which simulated scams did the earlier version miss?")
    st.caption("JobKavach generated these scenarios. They are not victim reports. We used the misses to develop the rules, then replayed the same messages.")
    patterns = {
        "fake_offer_letter": ("Fake appointment letter", "Pay joining charges to keep a seat"),
        "govt_job_scam": ("Government job impersonation", "Deposit money to confirm a posting"),
        "fake_placement_agency": ("Placement service", "Buy a plan before your CV is forwarded"),
        "identity_theft": ("Identity theft", "Send Aadhaar and bank details for an interview"),
        "money_mule": ("Money mule", "Move funds from your account to a crypto wallet"),
        "overseas_job": ("Overseas job", "Pay to reserve a job before a visa is issued"),
        "mlm_recruitment": ("Recruitment scheme", "Invest upfront and earn by building a team"),
    }
    st.dataframe([{"Scenario":title, "Warning sign":cue, "Missed before":audit["before_misses"][key],
                   "Missed now":audit["after_misses"].get(key,0)}
                  for key,(title,cue) in patterns.items()], hide_index=True, width="stretch")
    st.caption("Try Interview documents or Job confirmation payment in Review a posting. Both are fictional examples.")
with external:
    st.subheader("LinkedIn India job listings")
    linkedin = read("linkedin_results.json")
    st.write(f"Outreach flagged **{linkedin['before']} of {linkedin['total']:,}** archived descriptions before and **{linkedin['after']}** after the update. Newly flagged listings: {linkedin['added']}.")
    st.caption("These public job descriptions have no verified fraud labels. This comparison does not measure detection in private LinkedIn messages.")
    st.subheader("Public recruiting messages mentioning India")
    public = audit["public"]
    st.write(f"Of **{public['total']} public hiring posts**, the previous check flagged **{public['before']}** and the updated check flagged **{public['after']}**. New flags: {public['added']}.")
    st.caption("Hacker News hiring threads from 2022, 2023, 2025 and 2026. These public posts mention India or an Indian city near the start. Their authenticity is unknown, so we cannot count false alarms here.")
    st.subheader("Indian scam simulations")
    p,q = audit["before"],audit["after"]
    st.write(f"On the same 120 simulated scams, detections rose from **{p['tp']} to {q['tp']}**. False alarms on 96 simulated legitimate messages stayed at **{q['fp']}**.")
    st.caption("We developed these rules using the 80 misses. Repeated templates make this replay easier. See India scam guide for the seven patterns.")
    p,q = audit["stress"]["before"],audit["stress"]["after"]
    st.write(f"On a wider set of {sum(q[k] for k in ('tp','fp','tn','fn')):,} generated training messages, detections went from {p['tp']} to {q['tp']} out of {q['tp']+q['fn']}. False alarms went from {p['fp']} to {q['fp']} out of {q['fp']+q['tn']}.")
    st.caption("Both comparisons use development data. Neither measures accuracy on real Indian scams.")
    st.divider()
    st.subheader("Earlier benchmarks")
    st.caption("The figures below compare earlier releases. The latest rules did not change any decisions on these archived job and email sets.")
    st.subheader("India job listings and archived fraud emails")
    fresh = field["fresh"]
    before, after = fresh["before"], fresh["after"]
    positives = after["tp"] + after["fn"]
    controls = after["tn"] + after["fp"]
    st.caption(f"{controls:,} Naukri listings from India and {positives} international recruitment fraud emails. Deltas compare the two Outreach versions.")
    for col, label, key in zip(st.columns(3), ["Emails flagged", "Emails missed", "Listings flagged"], ["tp","fn","fp"]):
        col.metric(label, after[key], delta=after[key]-before[key],
                   delta_color="normal" if key=="tp" else "inverse", border=True)
    st.write(f"**Indian listings** · Flags went from {before['fp']/controls:.2%} to {after['fp']/controls:.2%}. The listings are presumed genuine based on their source. Individual employers were not verified.")
    st.caption("These examples come from archives. The international emails cannot measure recall on Indian scams.")
    st.subheader("India message checks")
    a,b = field["sms"]
    st.write(f"Outreach flagged {a} of 2 selected Indian job SMS messages before and {b} of 2 now. Both were labelled spam. Neither was independently verified as fraud.")
    with st.expander("What happened to the three misses and 161 NYC flags?"):
        city = field["earlier"]
        st.write(f"On replay, {city['after']['fp']} of 6,481 NYC vacancies triggered review, down from 161. The check now recognizes formal reporting lines together with administrative duties.")
        st.write("The check now flags a student employment attachment and a research offer requesting several private details. The tutoring inquiry still passes. Asking about tutoring availability alone can also be legitimate.")
    rows = []
    for name, group in [("Naukri + international email",fresh),("NYC + Puget Sound replay",field["earlier"]),("Earlier replay",field["older"]),("Historical EMSCAD",field["historical"])]:
        for method, key in [(winner,"default"),("Before India rules","before"),("Current Outreach","after")]:
            m = group[key]
            rows.append({"Sample":name, "Method":method, "Caught":m["tp"], "Missed":m["fn"],
                         "Control flags":m["fp"],"Recall":f'{m["recall"]:.1%}'})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.markdown("[Sources, scoring rules and limitations](https://github.com/ryannakula/ScamShield#external-evaluation)")
with notes:
    st.subheader("How the models read a posting")
    st.markdown("""
**XGBoost** combines 1,200 selected words and phrases with 20 writing-style features. TreeSHAP attributes its raw margin to individual features.

**DistilBERT** encodes the opening of each posting. A logistic classifier learns from the pooled vocabulary scores. The encoder stays frozen, so it can miss evidence later in the text.

**Blend** is the previous default, combining 75% XGBoost and 25% frozen DistilBERT. The original models used validation F2 with a precision target.

**Tree + full text** is the new default. It combines 60% XGBoost with 40% logistic regression on hashed words and two-word phrases from the full description.

**Tuned DistilBERT** learns the final encoder normalization scale and bias alongside a classifier using the first 32 tokens. Earlier layers stay fixed. **Tree + tuned** mixes 75% XGBoost with 25% tuned scores. **Hybrid** combines 50% XGBoost, 30% full-description word and phrase scores and 20% tuned DistilBERT.

We select new thresholds by validation recall with a maximum of 66 false alarms. The previous blend had 67 validation false alarms. Test results can differ.

**Evaluation limits** · We group similar openings across the 17,880 EMSCAD postings. These older ads and a reused test split cannot establish performance on new job boards. Treat flags as prompts for human review.
""")
    st.link_button("View training code on GitHub", "https://github.com/ryannakula/ScamShield")

