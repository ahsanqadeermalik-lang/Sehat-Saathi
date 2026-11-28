"""Text normalisation shared by training and the web API."""
import re
import unicodedata

_URDU_MAP = {"ي": "ی", "ى": "ی", "ك": "ک", "ۃ": "ہ", "ة": "ہ", "ھ": "ھ", "ے": "ے", "ۓ": "ے"}
_HARAKAT = re.compile(r"[ً-ٰٟـۖ-ۭ]")
_PUNCT = re.compile(r"[،؛؟۔!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]")
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    text = "".join(_URDU_MAP.get(ch, ch) for ch in text)
    text = _HARAKAT.sub("", text)
    text = text.translate(_DIGITS).lower()
    text = _PUNCT.sub(" ", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)   # "bukhaaaar" -> "bukhaar"
    return re.sub(r"\s+", " ", text).strip()
