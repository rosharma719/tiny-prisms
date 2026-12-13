"""Shared answer parsing and tokenizer settings for frozen evaluations."""

import re
from decimal import Decimal


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def extract_number(text):
    captures = re.findall(
        r"(?:\\boxed\s*\{\s*|####\s*|final answer\s*(?:is|:)\s*\$?)(-?[0-9,]+(?:\.\d+)?)",
        text,
        re.IGNORECASE,
    )
    if not captures:
        last = text.strip().split("\n")[-1].strip().rstrip(".")
        if re.fullmatch(r"-?[\d,]+(?:\.\d+)?", last):
            captures = [last]
    return Decimal(captures[-1].replace(",", "")) if captures else None
