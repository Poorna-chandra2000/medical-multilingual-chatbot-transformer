# =====================================================================
# translator.py  -  ANY LANGUAGE IN, ANY LANGUAGE OUT
# =====================================================================
# Our medical Transformer only understands English. This file wraps it
# with two PRE-TRAINED models from Hugging Face:
#
#   1. Language detection : qanastek/51-languages-classifier
#      (XLM-RoBERTa, recognises 51 languages incl. Hindi, Kannada,
#       Tamil, Telugu, Malayalam, Bengali, Urdu)
#   2. Translation        : facebook/nllb-200-distilled-600M
#      (Meta's "No Language Left Behind", 200 languages)
#
#   user's language --detect--> --NLLB--> English --> OUR TRANSFORMER
#                                                         |
#   user's language <--NLLB-- English answer <------------+
#
# The models download automatically the first time (about 3.5 GB in
# total) and are cached by Hugging Face after that.
# Licences: NLLB-200 is CC BY-NC 4.0 (non-commercial use, fine for a
# university project); the language classifier is CC BY 4.0.
# =====================================================================

import os
import re

# Hide a harmless Windows warning about the Hugging Face cache
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from transformers import (AutoModelForSeq2SeqLM, AutoModelForSequenceClassification,
                          AutoTokenizer)

TRANSLATION_MODEL = "facebook/nllb-200-distilled-600M"
DETECTION_MODEL = "qanastek/51-languages-classifier"

# Languages offered in the UI: display name -> NLLB language code.
# The first 51 can also be AUTO-DETECTED; the rest must be picked by hand.
LANGUAGES = {
    "English": "eng_Latn", "Hindi": "hin_Deva", "Kannada": "kan_Knda", "Tamil": "tam_Taml",
    "Telugu": "tel_Telu", "Malayalam": "mal_Mlym", "Bengali": "ben_Beng", "Urdu": "urd_Arab",
    "Marathi": "mar_Deva", "Gujarati": "guj_Gujr", "Punjabi": "pan_Guru", "Odia": "ory_Orya",
    "Arabic": "arb_Arab", "Chinese (Simplified)": "zho_Hans", "French": "fra_Latn",
    "German": "deu_Latn", "Spanish": "spa_Latn", "Portuguese": "por_Latn", "Russian": "rus_Cyrl",
    "Japanese": "jpn_Jpan", "Korean": "kor_Hang", "Indonesian": "ind_Latn", "Swahili": "swh_Latn",
    "Turkish": "tur_Latn", "Vietnamese": "vie_Latn", "Italian": "ita_Latn", "Thai": "tha_Thai",
}

# Detector labels (MASSIVE locale codes) -> (NLLB code, display name)
DETECTED = {
    "af-ZA": ("afr_Latn", "Afrikaans"), "am-ET": ("amh_Ethi", "Amharic"), "ar-SA": ("arb_Arab", "Arabic"),
    "az-AZ": ("azj_Latn", "Azerbaijani"), "bn-BD": ("ben_Beng", "Bengali"), "cy-GB": ("cym_Latn", "Welsh"),
    "da-DK": ("dan_Latn", "Danish"), "de-DE": ("deu_Latn", "German"), "el-GR": ("ell_Grek", "Greek"),
    "en-US": ("eng_Latn", "English"), "es-ES": ("spa_Latn", "Spanish"), "fa-IR": ("pes_Arab", "Persian"),
    "fi-FI": ("fin_Latn", "Finnish"), "fr-FR": ("fra_Latn", "French"), "he-IL": ("heb_Hebr", "Hebrew"),
    "hi-IN": ("hin_Deva", "Hindi"), "hu-HU": ("hun_Latn", "Hungarian"), "hy-AM": ("hye_Armn", "Armenian"),
    "id-ID": ("ind_Latn", "Indonesian"), "is-IS": ("isl_Latn", "Icelandic"), "it-IT": ("ita_Latn", "Italian"),
    "ja-JP": ("jpn_Jpan", "Japanese"), "jv-ID": ("jav_Latn", "Javanese"), "ka-GE": ("kat_Geor", "Georgian"),
    "km-KH": ("khm_Khmr", "Khmer"), "kn-IN": ("kan_Knda", "Kannada"), "ko-KR": ("kor_Hang", "Korean"),
    "lv-LV": ("lvs_Latn", "Latvian"), "ml-IN": ("mal_Mlym", "Malayalam"), "mn-MN": ("khk_Cyrl", "Mongolian"),
    "ms-MY": ("zsm_Latn", "Malay"), "my-MM": ("mya_Mymr", "Burmese"), "nb-NO": ("nob_Latn", "Norwegian"),
    "nl-NL": ("nld_Latn", "Dutch"), "pl-PL": ("pol_Latn", "Polish"), "pt-PT": ("por_Latn", "Portuguese"),
    "ro-RO": ("ron_Latn", "Romanian"), "ru-RU": ("rus_Cyrl", "Russian"), "sl-SL": ("slv_Latn", "Slovenian"),
    "sq-AL": ("als_Latn", "Albanian"), "sv-SE": ("swe_Latn", "Swedish"), "sw-KE": ("swh_Latn", "Swahili"),
    "ta-IN": ("tam_Taml", "Tamil"), "te-IN": ("tel_Telu", "Telugu"), "th-TH": ("tha_Thai", "Thai"),
    "tl-PH": ("tgl_Latn", "Tagalog"), "tr-TR": ("tur_Latn", "Turkish"), "ur-PK": ("urd_Arab", "Urdu"),
    "vi-VN": ("vie_Latn", "Vietnamese"), "zh-CN": ("zho_Hans", "Chinese (Simplified)"),
    "zh-TW": ("zho_Hant", "Chinese (Traditional)"),
}

ENGLISH = "eng_Latn"


class Translator:

    def __init__(self, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # bfloat16 halves GPU memory on RTX 30xx cards; CPU stays in float32
        dtype = (torch.bfloat16 if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
                 else torch.float32)

        print(f"Loading {DETECTION_MODEL} ...")
        self.det_tokenizer = AutoTokenizer.from_pretrained(DETECTION_MODEL)
        self.det_model = AutoModelForSequenceClassification.from_pretrained(DETECTION_MODEL, dtype=dtype).to(self.device).eval()

        print(f"Loading {TRANSLATION_MODEL} ... (first time: about 2.5 GB download)")
        self.tokenizer = AutoTokenizer.from_pretrained(TRANSLATION_MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATION_MODEL, dtype=dtype).to(self.device).eval()
        self.model.generation_config.max_length = None   # we set max_new_tokens instead

    # -----------------------------------------------------------------
    @torch.no_grad()
    def detect(self, text):
        """Return (nllb_code, language_name, confidence 0-1)."""
        inputs = self.det_tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(self.device)
        probs = torch.softmax(self.det_model(**inputs).logits[0].float(), dim=-1)
        conf, idx = probs.max(dim=-1)
        label = self.det_model.config.id2label[idx.item()]
        code, name = DETECTED.get(label, (ENGLISH, "English"))

        # Short English questions are sometimes mistaken for another
        # language. If the text is plain English letters but the detector
        # picked a language that doesn't use the Latin alphabet, or it
        # isn't confident, treat it as English.
        plain_ascii = all(ord(ch) < 128 for ch in text)
        if plain_ascii and (not code.endswith("_Latn") or conf.item() < 0.6):
            return ENGLISH, "English", conf.item()
        return code, name, conf.item()

    # -----------------------------------------------------------------
    @torch.no_grad()
    def translate(self, text, src, tgt):
        """Translate text from NLLB language src to NLLB language tgt."""
        if src == tgt or not text.strip():
            return text
        # Translate line by line: NLLB works best on short pieces
        out = []
        for line in text.split("\n"):
            if not line.strip():
                out.append(line)
                continue
            self.tokenizer.src_lang = src
            inputs = self.tokenizer(line, return_tensors="pt", truncation=True, max_length=400).to(self.device)
            tokens = self.model.generate(
                **inputs,
                forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(tgt),   # start in the target language
                max_new_tokens=300, num_beams=4,
            )
            out.append(self.tokenizer.batch_decode(tokens, skip_special_tokens=True)[0])
        return "\n".join(out)

    def to_english(self, text, src):
        return self.translate(text, src, ENGLISH)

    def from_english(self, text, tgt):
        return self.translate(text, ENGLISH, tgt)


def tidy(text):
    """
    Our word-level tokenizer gives lowercase text with spaces around
    punctuation: "kabuki syndrome occurs in approximately 1 in 32, 000 newborns ."
    Make it readable before showing or translating it.
    """
    t = re.sub(r"\s+([.,;:!?%)])", r"\1", text)          # no space before . , ) etc.
    t = re.sub(r"([(])\s+", r"\1", t)                     # no space after (
    t = re.sub(r"(\w)\s+-\s+(\w)", r"\1-\2", t)           # "x - linked" -> "x-linked"
    t = re.sub(r"(\d),\s+(\d{3})\b", r"\1,\2", t)         # "32, 000" -> "32,000"
    t = re.sub(r"\s+'\s+", "'", t)                        # "child ' s" -> "child's"
    # Capital letter at the start of each sentence
    t = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)
    return t
