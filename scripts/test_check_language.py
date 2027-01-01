import check_language


def test_english_latin_greek_and_symbols_pass():
    assert check_language.findings("f", "resolution 100 \u00b5m, \u03b1 = 0.5 \u2014 na\u00efve") == []


def test_other_scripts_are_reported_by_place_and_code_point():
    assert check_language.findings("f", "ok\nbad \ud55c \u6f22") == ["f:2 U+D55C", "f:2 U+6F22"]
