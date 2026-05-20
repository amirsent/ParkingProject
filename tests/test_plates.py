from app.services.plates import (
    best_known_plate_match,
    coerce_plate_candidate,
    is_valid_russian_plate,
    normalize_plate_input,
)


def test_normalize_plate_input_maps_cyrillic_to_latin():
    assert normalize_plate_input("В536ЕС716") == "B536EC716"


def test_valid_russian_plate_accepts_two_or_three_region_digits():
    assert is_valid_russian_plate("A123BC77")
    assert is_valid_russian_plate("A123BC777")


def test_coerce_plate_candidate_fixes_common_ocr_confusions():
    assert coerce_plate_candidate("ВS36ЕС7I6") == "B536EC716"


def test_coerce_plate_candidate_extracts_plate_from_noisy_text():
    assert coerce_plate_candidate("6T491XE716") == "T491XE716"


def test_best_known_plate_match_resolves_truncated_ocr():
    assert best_known_plate_match(["T491XE71"], ["T491XE716"]) == "T491XE716"


def test_best_known_plate_match_resolves_noisy_full_plate():
    assert best_known_plate_match(["B536EO782"], ["B536EC716"]) == "B536EC716"
