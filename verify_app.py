from streamlit.testing.v1 import AppTest

app = AppTest.from_file("app.py", default_timeout=120).run()
assert not app.exception, app.exception
assert any(t.label == "Batch review" for t in app.tabs)
assert any(t.label == "India scam guide" for t in app.tabs)
assert any("1930" in m.value for m in app.markdown)
app.selectbox[0].select("LinkedIn recruiter DM").run()
assert app.selectbox[1].value == "Outreach check"
assert any("Identity and banking" in m.value for m in app.markdown)
assert any(t.label == "Ask ScamShield" for t in app.tabs)
next(b for b in app.button if b.label=="Explain my review").click().run()
assert "Identity and banking" in app.session_state["chat_log"][-1][1]
app.chat_input[0].set_value("Check: Pay a joining fee via UPI to confirm your job.").run()
assert "Recruitment fee" in app.session_state["chat_log"][-1][1]
app.chat_input[0].set_value("Why?").run()
assert "Recruitment fee" in app.session_state["chat_log"][-1][1]
app.button(key="clear_chat").click().run()
assert not app.session_state["chat_log"] and not app.exception
app.selectbox[0].select("Interview documents").run()
assert any("Identity and banking" in m.value for m in app.markdown)
app.selectbox[0].select("UPI fee request").run()
assert app.selectbox[1].value == "Outreach check"
assert any("Recruitment fee" in m.value for m in app.markdown)
app.selectbox[0].select("Shortlisted message").run()
app.selectbox[1].select("Outreach check").run()
assert any("Targeted offer" in m.value for m in app.markdown)
assert len(app.metric) == 7
assert any("Naukri listings from India" in c.value for c in app.caption)
app.selectbox[0].select("Weekly pay link").run()
assert any("instructions to paste" in m.value for m in app.markdown)
app.selectbox[0].select("Tutoring payment").run()
assert any("Tutoring payment with" in m.value for m in app.markdown)
app.selectbox[0].select("Equipment paycheck").run()
assert any("Attached check" in m.value for m in app.markdown)
app.selectbox[0].select("Interview code").run()
assert any("Interview code and messaging" in m.value for m in app.markdown)
app.selectbox[0].select("Research offer").run()
assert any("Recruitment by text message" in m.value for m in app.markdown)
app.selectbox[0].select("Custom text").run()
assert any("Check a job offer" in m.value for m in app.markdown)
app.text_area[0].input("Work from home and pay a refundable deposit today.").run()
assert not app.exception
app.toggle[0].set_value(True).run()
assert not app.exception and app.toggle[0].value
app.toggle[0].set_value(False).run()
app.toggle[1].set_value(True).run()
app.slider[0].set_value(0).run()
assert app.metric[0].value == "161"
app.slider[0].set_value(100).run()
assert app.metric[0].value == "0"
for mode in ["Outreach check", "Tree + full text", "Full text", "Tuned DistilBERT", "Hybrid", "Tree + tuned", "DistilBERT", "Blend", "XGBoost"]:
    app.selectbox[1].select(mode).run()
    assert not app.exception and not app.warning, (app.exception, app.warning)
    assert any(mode.upper() in c.value for c in app.caption)
print("All nine models, blank input, custom text and threshold endpoints passed")
