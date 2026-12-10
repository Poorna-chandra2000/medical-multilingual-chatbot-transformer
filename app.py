# =====================================================================
# app.py  -  SIMPLE WEB DEMO: MULTILINGUAL MEDICAL CHATBOT
# =====================================================================
# Run:  uv run app.py      -> opens http://127.0.0.1:7860 in your browser
#
#   your language --(Hugging Face: detect + NLLB translate)--> English
#        --> OUR TRANSFORMER (built from scratch, with the safety check)
#        --> English answer --(NLLB translate)--> your language
#
# The page also shows every step, so you can explain the pipeline.
# =====================================================================

import gradio as gr

import config
from chat import load_chatbot, build_matcher, generate_answer, same_question, EMERGENCY_WORDS, EMERGENCY_NOTE
from translator import Translator, LANGUAGES, ENGLISH, tidy

print("Loading our Transformer ...")
tokenizer, model = load_chatbot()
matcher = build_matcher()
translator = Translator(config.DEVICE)

REFUSAL = ("Sorry, I don't have reliable information about that in my data, so I won't guess. "
           "Please ask a doctor or another qualified health professional.")
DISCLAIMER = ("Student learning project, not a doctor. Answers can be wrong or incomplete. "
              "For medical advice, see a qualified health professional.")


def ask(question, language):
    question = (question or "").strip()
    if not question:
        return "Please type a question.", ""

    # 1. Which language? (auto-detect, or the one picked in the dropdown)
    if language == "Auto-detect":
        lang_code, lang_name, conf = translator.detect(question)
        detected = f"{lang_name} (auto-detected, {conf:.0%} confident)"
    else:
        lang_code, lang_name = LANGUAGES[language], language
        detected = f"{lang_name} (chosen)"

    # 2. Translate the question to English
    english_q = translator.to_english(question, lang_code)

    # 3. Our Transformer answers (only if the safety check finds the question)
    parts = []
    if any(w in english_q.lower() for w in EMERGENCY_WORDS):
        parts.append(EMERGENCY_NOTE.replace("\n", " "))

    pair, suggestions = matcher.match(english_q)
    if pair is None:
        parts.append(REFUSAL)
        matched = "No match in the training data → the bot refuses instead of guessing"
        if suggestions:
            matched += "<br>Related questions it can answer: " + "; ".join(suggestions)
    else:
        parts.append(tidy(generate_answer(pair["question"], tokenizer, model)))
        matched = pair["question"] + ("" if same_question(english_q, pair["question"]) else "  (closest known question)")
    english_answer = "\n".join(parts)

    # 4. Translate the answer back
    final = translator.from_english(english_answer, lang_code)

    steps = (
        f"| Step | Result |\n|---|---|\n"
        f"| 1. Language | {detected} |\n"
        f"| 2. Question in English (NLLB-200) | {english_q} |\n"
        f"| 3. Safety check: matched question | {matched} |\n"
        f"| 4. Our Transformer's answer (English) | {english_answer.replace(chr(10), '<br>')} |\n"
        f"| 5. Answer in {lang_name} (NLLB-200) | {final.replace(chr(10), '<br>')} |\n"
    )
    return final, steps


with gr.Blocks(title="Multilingual Medical Chatbot") as demo:
    gr.Markdown("# 🩺 Multilingual Medical Chatbot\n"
                "Ask in **any language**. Our **Transformer built from scratch** answers in English; "
                "Hugging Face models detect your language and translate both ways.")
    with gr.Row():
        question = gr.Textbox(label="Your question", placeholder="e.g. कैंसर क्या है?", scale=4, lines=2)
        language = gr.Dropdown(["Auto-detect"] + list(LANGUAGES), value="Auto-detect", label="Language", scale=1)
    ask_btn = gr.Button("Ask", variant="primary")
    answer = gr.Textbox(label="Answer", lines=4, interactive=False)
    with gr.Accordion("How it worked (step by step)", open=True):
        steps = gr.Markdown()
    gr.Examples(
        examples=[["What is cancer?", "Auto-detect"],
                  ["कैंसर क्या है?", "Auto-detect"],
                  ["ಕ್ಯಾನ್ಸರ್ ಎಂದರೇನು?", "Auto-detect"],
                  ["புற்றுநோய் என்றால் என்ன?", "Auto-detect"],
                  ["Is neurofibromatosis type 1 inherited?", "Auto-detect"],
                  ["मुझे सीने में दर्द है", "Auto-detect"],
                  ["ನನಗೆ ಜ್ವರ ಇದೆ, ಏನು ಮಾಡಬೇಕು?", "Auto-detect"]],
        inputs=[question, language])
    gr.Markdown(f"<small>⚠️ {DISCLAIMER} Models: our Transformer (10.25M parameters, trained from scratch on NIH MedQuAD) · "
                "facebook/nllb-200-distilled-600M · qanastek/51-languages-classifier</small>")

    ask_btn.click(ask, inputs=[question, language], outputs=[answer, steps])
    question.submit(ask, inputs=[question, language], outputs=[answer, steps])

if __name__ == "__main__":
    demo.launch(inbrowser=True)
