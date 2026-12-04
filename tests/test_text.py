from ivi_agent import text as T


def test_normalize():
    assert T.normalize("  «Ёжик» — в  тумане!.. ") == "ежик в тумане"
    assert T.normalize("Что-то там, 90-е") == "что-то там 90-е"


def test_tokens_and_stops():
    assert T.tokens("Хочу посоветуй фильм про айтишников") == ["айтишников"]
    assert T.tokens("под настроение", drop_stop=False) == ["под", "настроение"]
    assert T.tokens("") == []


def test_stems_overrides():
    assert T.stems("айтишники") == T.stems("айтишников") == ["айтишник"]
    assert T.stem_word("истребителях") == T.stem_word("истребители")
    assert T.stem_word("Ёлка") == T.stem_word("елка")
    assert T.stem_word("войне") == T.stem_word("войну") == "войн"


def test_ngrams():
    assert T.ngrams(["a", "b", "c"], 2) == ["a b", "b c"]
    assert T.ngrams(["a"], 2) == []
    assert T.ngrams(["a", "b"], 1) == ["a", "b"]


def test_char_ngrams():
    g = T.char_ngrams("Кот", 3)
    assert g == [" ко", "кот", "от "]
    assert T.char_ngrams("", 3) == []
