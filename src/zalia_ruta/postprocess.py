import re
from typing import Dict, List, Optional, Tuple

from zalia_ruta.asr import WordTimestamp
from zalia_ruta.profanity import clean_token

# Explicit unambiguous split-profanity bigrams validated against the clean corpus.
# Maps (clean_first, clean_second) -> canonical prefix-preserving merge rule.
# Note: ("na", "kur") is explicitly excluded because "na, kur..." is a common clean Lithuanian phrase.
UNAMBIGUOUS_SPLIT_BIGRAMS: Dict[Tuple[str, str], str] = {
    ("kur", "va"): "kurva",
    ("kur", "wa"): "kurwa",
    ("na", "chui"): "nachui",
    ("na", "chuj"): "nachuj",
    ("na", "hui"): "nahui",
    ("na", "xui"): "naxui",
    ("na", "xuj"): "naxuj",
    ("po", "chui"): "pochui",
    ("po", "chuj"): "pochuj",
    ("po", "hui"): "pohui",
    ("po", "xui"): "poxui",
    ("po", "xuj"): "poxuj",
}

_EDGE_PUNCT_RE = re.compile(r"^([^\w]*)(.*?)([^\w]*)$", re.UNICODE)


def _merge_word_surface(first: str, second: str) -> Optional[str]:
    """
    Combines two surface tokens into a single word while preserving outer
    punctuation and casing. Returns None if punctuation separates the tokens
    (e.g., comma or sentence break between first and second).
    """
    m1 = _EDGE_PUNCT_RE.match(first.strip())
    m2 = _EDGE_PUNCT_RE.match(second.strip())
    if not m1 or not m2:
        return None

    lead1, body1, trail1 = m1.groups()
    lead2, body2, trail2 = m2.groups()
    if not body1 or not body2:
        return None

    # Do not merge across punctuation separating the two words
    if trail1 or lead2:
        return None

    body2_cased = body2 if (body1.isupper() and body2.isupper()) else body2.lower()
    return f"{lead1}{body1}{body2_cased}{trail2}"


def _merge_scores(score1: Optional[float], score2: Optional[float]) -> Optional[float]:
    scores = [s for s in (score1, score2) if s is not None]
    return min(scores) if scores else None


def postprocess_words(
    words: List[WordTimestamp],
    max_gap_s: float = 0.20,
) -> List[WordTimestamp]:
    """
    Deterministically merges adjacent ASR word fragments that belong to a single
    unambiguous profanity token (e.g., 'kur' + 'va' -> 'kurva', 'na' + 'chui' -> 'nachui').

    Merges only when:
      1. The normalized pair (clean_token(w[i]), clean_token(w[i+1])) is in
         UNAMBIGUOUS_SPLIT_BIGRAMS.
      2. No punctuation separates the two tokens.
      3. 0.0 <= w[i+1].start - w[i].end <= max_gap_s.

    This transform is idempotent.
    """
    if len(words) < 2:
        return list(words)

    merged: List[WordTimestamp] = []
    i = 0
    n = len(words)

    while i < n:
        if i + 1 < n:
            w1 = words[i]
            w2 = words[i + 1]
            pair = (clean_token(w1.word), clean_token(w2.word))
            if pair in UNAMBIGUOUS_SPLIT_BIGRAMS:
                gap = round(w2.start - w1.end, 6)
                if 0.0 <= gap <= max_gap_s:
                    surface = _merge_word_surface(w1.word, w2.word)
                    if surface is not None:
                        merged.append(
                            WordTimestamp(
                                word=surface,
                                start=w1.start,
                                end=w2.end,
                                score=_merge_scores(w1.score, w2.score),
                            )
                        )
                        i += 2
                        continue

        merged.append(words[i])
        i += 1

    return merged
