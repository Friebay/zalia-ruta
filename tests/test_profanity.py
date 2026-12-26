from zalia_ruta.asr import WordTimestamp
from zalia_ruta.profanity import ProfanityDetector, clean_token


def test_clean_token():
    assert clean_token("...Blet!") == "blet"
    assert clean_token('"Kurva",') == "kurva"
    assert clean_token("nachui?") == "nachui"


def test_profanity_matches():
    detector = ProfanityDetector()

    # Blet variations & unambiguous compound prefixes
    assert detector.is_profanity("blet")
    assert detector.is_profanity("blėt")
    assert detector.is_profanity("bleit")
    assert detector.is_profanity("buliot")
    assert detector.is_profanity("bliat")
    assert detector.is_profanity("bliad")
    assert detector.is_profanity("brutalubliad")
    assert detector.is_profanity("ble")
    assert detector.is_profanity("bleee")
    assert detector.is_profanity("bliacha")

    # Compound variations
    assert detector.is_profanity("sukanachų")
    assert detector.is_profanity("sukanachui")

    # Nahui variations
    assert detector.is_profanity("nahui")
    assert detector.is_profanity("nachui")
    assert detector.is_profanity("nachuj")
    assert detector.is_profanity("nach")
    assert detector.is_profanity("pochui")
    assert detector.is_profanity("pochų")

    # Suka variations
    assert detector.is_profanity("suka")
    assert detector.is_profanity("sukos")
    assert detector.is_profanity("sukų")
    assert detector.is_profanity("suką")

    # Kurwa variations
    assert detector.is_profanity("kurva")
    assert detector.is_profanity("kurwa")
    assert detector.is_profanity("kurvos")
    assert detector.is_profanity("kurvų")
    assert detector.is_profanity("kurvynas")

    # Additional Slavic/Lithuanian roots & lenited/inflected variants
    assert detector.is_profanity("supistas")
    assert detector.is_profanity("atsipisk")
    assert detector.is_profanity("pyzda")
    assert detector.is_profanity("bizda")
    assert detector.is_profanity("dalbajobas")
    assert detector.is_profanity("dalbajovams")
    assert detector.is_profanity("dolbajovų")
    assert detector.is_profanity("bajobų")
    assert detector.is_profanity("bleba")
    assert detector.is_profanity("blebėk")
    assert detector.is_profanity("blešiai")
    assert detector.is_profanity("šikna")
    assert detector.is_profanity("šiknos")
    assert detector.is_profanity("šikną")
    assert detector.is_profanity("apsišiko")
    assert detector.is_profanity("prišiko")

    # English loanword profanities
    assert detector.is_profanity("fuck")
    assert detector.is_profanity("fucking")
    assert detector.is_profanity("motherfucker")
    assert detector.is_profanity("shit")
    assert detector.is_profanity("shitty")
    assert detector.is_profanity("bullshit")
    assert detector.is_profanity("bitch")
    assert detector.is_profanity("bitches")

    # Clean non-profane words should NOT match (no false positives)
    assert not detector.is_profanity("labas")
    assert not detector.is_profanity("lietuva")
    assert not detector.is_profanity("dronas")
    assert not detector.is_profanity("sauka")
    assert not detector.is_profanity("kursa")
    assert not detector.is_profanity("blefas")
    assert not detector.is_profanity("blevyzga")
    assert not detector.is_profanity("sukasi")
    assert not detector.is_profanity("sukau")
    assert not detector.is_profanity("sukti")
    assert not detector.is_profanity("suktas")
    assert not detector.is_profanity("blokų")
    assert not detector.is_profanity("block")
    assert not detector.is_profanity("blitzas")
    assert not detector.is_profanity("prisikviest")
    assert not detector.is_profanity("prisikviestum")
    assert not detector.is_profanity("prisikelti")
    assert not detector.is_profanity("nusikaltimas")

    # False-positive traps from Phase 0 / Phase 1 audits
    assert not detector.is_profanity("nacionalinis")
    assert not detector.is_profanity("nacistas")
    assert not detector.is_profanity("nachat")
    assert not detector.is_profanity("pochod")
    assert not detector.is_profanity("zachod")
    assert not detector.is_profanity("pocentras")
    assert not detector.is_profanity("urvas")
    assert not detector.is_profanity("urvos")
    assert not detector.is_profanity("tablete")
    assert not detector.is_profanity("tabletė")
    assert not detector.is_profanity("koplet")
    assert not detector.is_profanity("dubliavimas")
    assert not detector.is_profanity("publik")
    assert not detector.is_profanity("šablon")
    assert not detector.is_profanity("šablonas")
    assert not detector.is_profanity("problema")
    assert not detector.is_profanity("ple")
    assert not detector.is_profanity("plėt")
    assert not detector.is_profanity("lemba")
    assert not detector.is_profanity("naku")
    assert not detector.is_profanity("šitas")
    assert not detector.is_profanity("hello")
    assert not detector.is_profanity("class")
    assert not detector.is_profanity("diktantas")
    assert not detector.is_profanity("ass")
    assert not detector.is_profanity("hell")
    assert not detector.is_profanity("dick")
    assert not detector.is_profanity("cock")


def test_find_intervals_and_merging():
    detector = ProfanityDetector(pad_start_s=0.05, pad_end_s=0.05, merge_gap_s=0.10)

    words = [
        WordTimestamp("sveiki", 0.0, 0.5),
        WordTimestamp("suka", 1.0, 1.4),       # profanity: [0.95, 1.45]
        WordTimestamp("blet", 1.5, 1.9),       # profanity: [1.45, 1.95] -> gap is 0.0s <= 0.10s -> merge!
        WordTimestamp("draugai", 2.5, 3.0),
    ]

    intervals = detector.find_intervals(words)
    assert len(intervals) == 1
    assert intervals[0].start_sec == 0.95
    assert intervals[0].end_sec == 1.95
    assert "suka" in intervals[0].original_word
    assert "blet" in intervals[0].original_word


def test_profanity_pis_tightening_and_sud_diacritics():
    import unicodedata

    detector = ProfanityDetector()

    # False-positive regressions: mid-word pis/pisk and clean sud-* Lithuanian words
    for clean_word in [
        "palapiškį",
        "episkopas",
        "spiskas",
        "įspįsk",
        "sudaryti",
        "sudėtinga",
        "sudie",
        "suderinti",
        "sudėtis",
        "sudeginti",
        "sudaužyti",
    ]:
        assert not detector.is_profanity(clean_word), f"False positive on clean word: {clean_word}"

    # True positives: šūd- inflections (including NFD decomposed input) and valid pis/pys stems
    for profane_word in [
        "šūdas",
        "šūdų",
        "šūdus",
        "šūde",
        "šūdo",
        "šūdinas",
        "apšūdytas",
        unicodedata.normalize("NFD", "šūdų"),
        "pist",
        "pyst",
        "nupiso",
        "supistas",
        "atsipisk",
        "išpisk",
        "užpiso",
        "prapisam",
        "prapisa",
        "prapiso",
        "prapista",
        "prapisau",
        "apipisa",
        "nedapistas",
        "pyzda",
        "chuj",
    ]:
        assert detector.is_profanity(profane_word), f"False negative on profane word: {profane_word}"


def test_find_intervals_sorts_unsorted_words():
    detector = ProfanityDetector(pad_start_s=0.05, pad_end_s=0.05, merge_gap_s=0.10)

    unsorted_words = [
        WordTimestamp("blet", 1.5, 1.9),
        WordTimestamp("sveiki", 0.0, 0.5),
        WordTimestamp("suka", 1.0, 1.4),
    ]
    intervals = detector.find_intervals(unsorted_words)
    assert len(intervals) == 1
    assert intervals[0].start_sec == 0.95
    assert intervals[0].end_sec == 1.95

