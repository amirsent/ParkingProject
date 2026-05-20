from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Optional


CYRILLIC_TO_LATIN = str.maketrans(
    {
        "А": "A",
        "В": "B",
        "Е": "E",
        "К": "K",
        "М": "M",
        "Н": "H",
        "О": "O",
        "Р": "P",
        "С": "C",
        "Т": "T",
        "У": "Y",
        "Х": "X",
    }
)

ALLOWED_LETTERS = set("ABEKMHOPCTYX")
PLATE_PATTERN = re.compile(r"^[ABEKMHOPCTYX]\d{3}[ABEKMHOPCTYX]{2}\d{2,3}$")
LETTER_POSITIONS = {0, 4, 5}
DIGIT_POSITIONS = {1, 2, 3, 6, 7, 8}

OCR_TO_DIGIT = {
    "O": "0",
    "D": "0",
    "Q": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "B": "8",
}

OCR_TO_LETTER = {
    "0": "O",
    "8": "B",
    "3": "E",
    "4": "A",
    "7": "T",
}


def normalize_plate_input(value: str) -> str:
    cleaned = re.sub(r"[^A-ZА-Я0-9]", "", value.upper())
    return cleaned.translate(CYRILLIC_TO_LATIN)


def is_valid_russian_plate(value: str) -> bool:
    normalized = normalize_plate_input(value)
    return bool(PLATE_PATTERN.fullmatch(normalized))


def coerce_plate_candidate(value: str) -> Optional[str]:
    normalized = normalize_plate_input(value)
    for length in (9, 8):
        if len(normalized) < length:
            continue
        for start in range(0, len(normalized) - length + 1):
            candidate = _coerce_exact_plate_candidate(normalized[start : start + length])
            if candidate is not None:
                return candidate
    return None


def _coerce_exact_plate_candidate(normalized: str) -> Optional[str]:
    if len(normalized) not in {8, 9}:
        return None
    chars: list[str] = []
    for idx, char in enumerate(normalized):
        if idx in LETTER_POSITIONS:
            char = OCR_TO_LETTER.get(char, char)
            if char not in ALLOWED_LETTERS:
                return None
        elif idx in DIGIT_POSITIONS:
            char = OCR_TO_DIGIT.get(char, char)
            if not char.isdigit():
                return None
        chars.append(char)

    candidate = "".join(chars)
    return candidate if PLATE_PATTERN.fullmatch(candidate) else None


def best_known_plate_match(
    observed_values: list[str],
    known_plates: list[str],
    *,
    min_score: float = 0.66,
    min_gap: float = 0.05,
) -> Optional[str]:
    if not observed_values or not known_plates:
        return None

    normalized_observations = [normalize_plate_input(item) for item in observed_values if item]
    scores: dict[str, float] = {}

    for known_plate in known_plates:
        normalized_known = normalize_plate_input(known_plate)
        best_score = 0.0
        for observed in normalized_observations:
            if not observed:
                continue
            best_score = max(
                best_score,
                SequenceMatcher(None, observed, normalized_known).ratio(),
                _plate_pattern_similarity(observed, normalized_known),
            )
        scores[normalized_known] = best_score

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if not ranked or ranked[0][1] < min_score:
        return None
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < min_gap:
        return None
    return ranked[0][0]


def _plate_pattern_similarity(observed: str, known_plate: str) -> float:
    if len(known_plate) not in {8, 9} or not observed:
        return 0.0

    best_score = 0.0
    for start in range(len(observed)):
        score = 0.0
        comparisons = 0
        for offset, known_char in enumerate(known_plate):
            observed_index = start + offset
            if observed_index >= len(observed):
                break
            comparisons += 1
            observed_char = observed[observed_index]
            if observed_char == known_char:
                score += 1.0
                continue
            if offset in LETTER_POSITIONS and OCR_TO_LETTER.get(observed_char) == known_char:
                score += 0.8
                continue
            if offset in DIGIT_POSITIONS and OCR_TO_DIGIT.get(observed_char) == known_char:
                score += 0.8
        if comparisons >= max(5, len(known_plate) - 2):
            best_score = max(best_score, score / len(known_plate))
    return best_score
