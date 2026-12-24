"""Cheap checks shared by the launcher and saved-output reader."""
from pathlib import Path

MODEL = Path("models/llada-8b-q4km.gguf")
TOKENIZER = Path("tokenizer/tokenizer.json")


def check_files():
    if not MODEL.is_file() or MODEL.stat().st_size != 5465720256:
        raise ValueError(f"Missing or incomplete {MODEL}. Run ./setup.sh and verify the checksum.")
    if not TOKENIZER.is_file():
        raise ValueError(f"Missing {TOKENIZER}. Run ./setup.sh.")


def visible_length(ids, slots):
    if len(ids) != slots or any(type(i) is not int or not 0 <= i < 126464 or i == 126336 for i in ids):
        raise ValueError("Invalid or incomplete token stream")
    return next((p for p, i in enumerate(ids) if i in (126081, 126348)), slots)
