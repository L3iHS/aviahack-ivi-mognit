from ivi_agent import text as T


def test_concurrent_uncached_russian_words(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Lock
    from time import sleep

    words = ["сверхпроводниками", "фьюзеляжами", "полупроводниковых", "стратосферными"]
    stem = T._STEMMER.stemWord
    expected = [stem(word) for word in words]
    guard = Lock()
    start = Barrier(len(words))
    active = peak = 0

    def checked_stem(word):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        try:
            sleep(0.005)
            return stem(word)
        finally:
            with guard:
                active -= 1

    def request(word):
        start.wait(timeout=5)
        return T.stem_word(word)

    monkeypatch.setattr(T._STEMMER, "stemWord", checked_stem)
    T.stem_word.cache_clear()
    with ThreadPoolExecutor(max_workers=len(words)) as pool:
        assert list(pool.map(request, words)) == expected
    assert peak == 1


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


def test_normalize_strips_accent_and_invisible():
    assert T.normalize("ко\u0301медии") == T.normalize("комедии") == "комедии"
    assert T.normalize("ко\u200bмедии") == "комедии"
    assert T.normalize("ужа\u00adсы\ufeff") == "ужасы"
    assert T.normalize("Ко\u0301медия Ёж") == "комедия еж"
    assert T.strip_invisible("а\u200b\u0301б") == "аб"
    assert T.strip_invisible("") == ""


def test_normalize_keeps_yo_and_y_composition():
    # «й» в разложенном виде (и + U+0306) не должна потеряться после NFC
    assert T.normalize("ра\u0438\u0306он") == "район"
    assert T.normalize("ёжик") == "ежик"


def test_leto_is_not_let():
    assert T.stem_word("лет") == "лет"
    for w in ("лето", "лета", "летом", "лете"):
        assert T.stem_word(w) != T.stem_word("лет"), w
    assert T.stems("фильм про лето") == ["лето"]
    assert T.stem_word("летние") == "летн"


def test_english_stopwords_dropped():
    assert T.tokens("movies about the time") == ["time"]
    assert T.tokens("something with the") == []
