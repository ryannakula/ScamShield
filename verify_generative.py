"""Run from the project root. Downloads pinned Qwen weights on first use."""
from streamlit.testing.v1 import AppTest
from generative import approved_text, needs_ai, prompt

for question in ("I already paid", "Should I send Aadhaar?", "Check: is this genuine?",
                 "They want a deposit", "How do I report this?", "Should I share an OTP?"):
    assert not needs_ai(question), question
assert needs_ai("Can you draft a polite response?")
assert not approved_text("Please provide your contact details.")
assert not approved_text("Read https://example.org")
assert "person@example.org" not in prompt("person@example.org", [], "")
app = AppTest.from_file("app.py", default_timeout=180).run()
for question in ("How can I politely ask for proof of a job opening?", "Make it one short sentence."):
    app.chat_input[0].set_value(question).run()
    assert not app.exception, app.exception
    answer = app.session_state["chat_log"][-1][1]
    print(answer, flush=True)
    assert answer.startswith("AI answer / ")
app.checkbox(key="guided_only").check().run()
app.chat_input[0].set_value("How do I verify a LinkedIn recruiter?").run()
assert "careers site" in app.session_state["chat_log"][-1][1]
app.button(key="clear_chat").click().run()
assert not app.session_state["chat_log"]
print("Generation, follow-up, safety routing, guided mode and clearing passed")
