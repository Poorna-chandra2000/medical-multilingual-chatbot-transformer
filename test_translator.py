# Run:  uv run test_translator.py
# Quick check of the multilingual pipeline without the web page:
# detect language -> translate to English -> safety check -> our Transformer
# -> translate back. Downloads the Hugging Face models the first time.

import config
from chat import load_chatbot, build_matcher, generate_answer
from translator import Translator, tidy

questions = [
    "What is cancer?",
    "कैंसर क्या है?",                        # Hindi
    "ಕ್ಯಾನ್ಸರ್ ಎಂದರೇನು?",                     # Kannada
    "புற்றுநோய் என்றால் என்ன?",               # Tamil
    "క్యాన్సర్ అంటే ఏమిటి?",                  # Telugu
    "मुझे सीने में दर्द है",                    # Hindi: I have chest pain
    "ನನಗೆ ಜ್ವರ ಇದೆ, ಏನು ಮಾಡಬೇಕು?",            # Kannada: I have fever, what to do?
    "Is neurofibromatosis type 1 inherited?",
]

tokenizer, model = load_chatbot()
matcher = build_matcher()
tr = Translator(config.DEVICE)

for q in questions:
    code, name, conf = tr.detect(q)
    english = tr.to_english(q, code)
    pair, _ = matcher.match(english)
    answer = tidy(generate_answer(pair["question"], tokenizer, model)) if pair else "(refused: not in training data)"
    back = tr.from_english(answer, code) if pair else ""
    print(f"\n{q}\n  language : {name} ({conf:.0%})\n  English  : {english}\n"
          f"  matched  : {pair['question'] if pair else '-'}\n  answer   : {answer[:120]}\n  back     : {back[:120]}")
