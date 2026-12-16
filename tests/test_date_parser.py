from app.services.date_parser import find_date_candidates, normalise_text, parse_ocr_text


def only(text):
    cands = find_date_candidates(text)
    assert len(cands) == 1, cands
    return cands[0]


def test_clear_day_first_date_with_use_by_keyword():
    r = parse_ocr_text("EXP 25/12/2027")
    assert r["parser_status"] == "single_candidate"
    c = r["candidates"][0]
    assert c["date"] == "2027-12-25" and c["date_type"] == "use_by"
    assert r["requires_confirmation"] is True


def test_iso_format():
    c = only("Use by: 2027-06-30")
    assert c.date == "2027-06-30" and c.status == "ok"


def test_ambiguous_day_month_is_never_guessed():
    r = parse_ocr_text("BEST BEFORE 03/04/2027")
    c = r["candidates"][0]
    assert c["status"] == "ambiguous"
    assert c["date"] is None
    assert set(c["alternatives"]) == {"2027-04-03", "2027-03-04"}
    assert r["parser_status"] == "needs_clarification"
    assert r["suggested_index"] is None


def test_same_day_and_month_is_not_ambiguous():
    assert only("EXP 05/05/2027").date == "2027-05-05"


def test_us_order_only_when_forced():
    c = only("05/14/2027")
    assert c.date == "2027-05-14" and "month/day" in c.note


def test_leap_day_valid_and_invalid():
    assert only("EXP 29/02/2028").date == "2028-02-29"
    c = only("EXP 29/02/2027")
    assert c.status == "invalid" and c.date is None


def test_month_boundary_invalid_date():
    assert only("EXP 31/04/2027").status == "invalid"


def test_missing_year_needs_clarification():
    c = only("EXP 12/05")
    assert c.status == "missing_year" and c.date is None


def test_numbers_without_keyword_are_not_dates():
    assert parse_ocr_text("Milk 1.5 L, 4/6 pcs")["parser_status"] == "no_date"


def test_lot_number_with_spaces_is_not_a_date():
    assert parse_ocr_text("LOT 12 3 45")["parser_status"] == "no_date"


def test_month_name_english_and_french():
    assert only("Best by MAR 12, 2027").date == "2027-03-12"
    c = only("DDM 15 JUIN 27")
    assert c.date == "2027-06-15" and c.date_type == "best_before" and "Two-digit" in c.note


def test_month_year_only():
    c = only("A consommer de préférence avant fin : MARS 2027")
    assert c.status == "month_year_only" and c.date is None and c.date_type == "best_before"


def test_numeric_month_year_only():
    assert only("BB 03/2027").status == "month_year_only"


def test_two_dates_production_and_expiry():
    r = parse_ocr_text("PROD 01/01/2026  EXP 01/01/2027")
    types = [c["date_type"] for c in r["candidates"]]
    assert types == ["manufacture", "use_by"]
    assert r["parser_status"] == "single_candidate"
    assert r["candidates"][r["suggested_index"]]["date"] == "2027-01-01"


def test_two_expiry_like_dates_need_user_choice():
    r = parse_ocr_text("BB 01/02/2027 EXP 13/02/2027")
    assert r["parser_status"] == "multiple_candidates"
    assert r["suggested_index"] is None


def test_ocr_confusions_fixed_only_in_digit_tokens():
    assert normalise_text("12.O3.2O27") == "12.03.2027"
    assert normalise_text("BOIL") == "BOIL"


def test_unreadable_or_empty_text():
    assert parse_ocr_text("")["parser_status"] == "no_date"
    assert parse_ocr_text("~~ ### !!")["parser_status"] == "no_date"


def test_french_use_by_keyword():
    c = only("À consommer jusqu'au 14/11/2026")
    assert c.date_type == "use_by" and c.date == "2026-11-14"


def test_unknown_type_without_keyword():
    assert only("25.12.2027").date_type == "unknown"


# --- robustness to real EasyOCR output (found with the test labels) ---------
def test_keyword_with_missing_space():
    assert only("Àconsommer jusqu'au\n14/11/2026").date_type == "use_by"


def test_keyword_split_over_lines():
    c = only("À consommer de\npréférence\navant fin\n'\nMARS 2027")
    assert c.date_type == "best_before" and c.status == "month_year_only"


def test_keyword_after_date_when_ocr_reorders_boxes():
    assert only("25/12/2027\nEXP").date_type == "use_by"


def test_keyword_before_wins_over_keyword_after():
    r = parse_ocr_text("PROD 01/09/2026 EXP 01/03/2027")
    assert [c["date_type"] for c in r["candidates"]] == ["manufacture", "use_by"]
