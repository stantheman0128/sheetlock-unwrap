"""Curated pre-79 CE unspaced uppercase Ancient Greek / Herculaneum Epicurean
vocabulary and character n-gram plausibility scorer.

Read-only post-detection linguistic aid: scores candidate letter sequences
recovered from blind reading without ever modifying or drawing onto ink maps.
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Any
import unicodedata

# Standard 24-letter Ancient Greek uppercase alphabet (lunate sigma / final sigma -> Σ).
GREEK_ALPHABET: str = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"

# Curated pre-79 CE unspaced uppercase Ancient Greek & Herculaneum Epicurean lexicon
# (Philodemus / Epicurus / standard Attic-Koine prose vocabulary attested before 79 CE).
PRE79_EPICUREAN_LEXICON: tuple[str, ...] = (
    # Core Epicurean & Herculaneum terms (incl. public PHerc0358 / PHerc0211 benchmark words)
    "ΔΙΚΑΙΑ",
    "ΔΙΚΑΙΟΣ",
    "ΔΙΚΑΙΟΣΥΝΗ",
    "ΔΙΚΗ",
    "ΛΟΓΟΝ",
    "ΛΟΓΟΣ",
    "ΛΟΓΟΥ",
    "ΛΟΓΩΙ",
    "ΛΟΓΩΝ",
    "ΕΡΓΟΝ",
    "ΕΡΓΑ",
    "ΕΡΓΩΝ",
    "ΔΙΛΥ",
    "ΠΕΡΙ",
    "ΦΥΣΕΩΣ",
    "ΦΥΣΙΣ",
    "ΦΥΣΙΝ",
    "ΗΔΟΝΗ",
    "ΗΔΟΝΗΝ",
    "ΗΔΟΝΗΣ",
    "ΗΔΟΝΑΙ",
    "ΑΡΕΤΗ",
    "ΑΡΕΤΗΝ",
    "ΑΡΕΤΗΣ",
    "ΘΕΩΝ",
    "ΘΕΟΣ",
    "ΘΕΟΙ",
    "ΘΕΟΥΣ",
    "ΑΝΘΡΩΠΟΣ",
    "ΑΝΘΡΩΠΩΝ",
    "ΑΝΘΡΩΠΟΙΣ",
    "ΣΟΦΙΑ",
    "ΣΟΦΙΑΣ",
    "ΣΟΦΟΣ",
    "ΠΑΘΟΣ",
    "ΠΑΘΗ",
    "ΠΑΘΩΝ",
    "ΔΟΞΑ",
    "ΔΟΞΑΝ",
    "ΔΟΞΗΣ",
    "ΑΛΗΘΕΙΑ",
    "ΑΛΗΘΕΙΑΣ",
    "ΑΛΗΘΕΣ",
    "ΕΠΙΚΟΥΡΟΣ",
    "ΕΠΙΚΟΥΡΟΥ",
    "ΦΙΛΟΔΗΜΟΣ",
    "ΦΙΛΟΔΗΜΟΥ",
    "ΑΤΑΡΑΞΙΑ",
    "ΑΤΑΡΑΞΙΑΣ",
    "ΑΠΟΝΙΑ",
    "ΑΠΟΝΙΑΣ",
    "ΚΕΝΟΝ",
    "ΚΕΝΟΥ",
    "ΑΤΟΜΟΝ",
    "ΑΤΟΜΑ",
    "ΑΤΟΜΩΝ",
    "ΑΙΣΘΗΣΙΣ",
    "ΑΙΣΘΗΣΙΝ",
    "ΑΙΣΘΗΣΕΩΣ",
    "ΠΡΟΛΗΨΙΣ",
    "ΦΑΝΤΑΣΙΑ",
    "ΧΑΡΑ",
    "ΧΑΡΑΝ",
    "ΦΙΛΙΑ",
    "ΦΙΛΙΑΣ",
    "ΦΙΛΟΣ",
    "ΦΙΛΩΝ",
    "ΘΑΝΑΤΟΣ",
    "ΘΑΝΑΤΟΝ",
    "ΘΑΝΑΤΟΥ",
    "ΜΗΔΕΝ",
    "ΟΥΔΕΝ",
    "ΟΥΔΕΝΑ",
    "ΚΑΚΟΝ",
    "ΚΑΚΩΝ",
    "ΑΓΑΘΟΝ",
    "ΑΓΑΘΩΝ",
    "ΑΓΑΘΑ",
    "ΨΥΧΗ",
    "ΨΥΧΗΣ",
    "ΨΥΧΗΝ",
    "ΣΩΜΑ",
    "ΣΩΜΑΤΟΣ",
    "ΣΩΜΑΤΩΝ",
    "ΠΟΛΙΣ",
    "ΠΟΛΕΩΣ",
    "ΝΟΜΟΣ",
    "ΝΟΜΩΝ",
    "ΒΙΟΣ",
    "ΒΙΟΝ",
    "ΒΙΟΥ",
    "ΧΡΟΝΟΣ",
    "ΧΡΟΝΟΝ",
    "ΧΡΟΝΟΥ",
    "ΤΟΠΟΣ",
    "ΚΟΣΜΟΣ",
    "ΚΟΣΜΟΥ",
    "ΑΙΤΙΑ",
    "ΑΙΤΙΑΣ",
    "ΑΡΧΗ",
    "ΑΡΧΗΣ",
    "ΤΕΛΟΣ",
    "ΤΕΛΟΥΣ",
    "ΠΡΑΓΜΑ",
    "ΠΡΑΓΜΑΤΩΝ",
    "ΔΙΑΝΟΙΑ",
    "ΔΙΑΝΟΙΑΣ",
    "ΦΡΟΝΗΣΙΣ",
    "ΦΡΟΝΗΣΕΩΣ",
    "ΕΠΙΘΥΜΙΑ",
    "ΕΠΙΘΥΜΙΑΣ",
    "ΑΛΓΗΔΩΝ",
    "ΜΝΗΜΗ",
    "ΜΝΗΜΗΣ",
    "ΠΟΙΗΣΙΣ",
    "ΠΟΙΗΜΑΤΩΝ",
    "ΜΟΥΣΙΚΗ",
    "ΜΟΥΣΙΚΗΣ",
    "ΡΗΤΟΡΙΚΗ",
    "ΡΗΤΟΡΙΚΗΣ",
    "ΟΙΚΟΝΟΜΙΑ",
    "ΕΥΣΕΒΕΙΑ",
    "ΕΥΣΕΒΕΙΑΣ",
    "ΜΑΚΑΡΙΟΣ",
    "ΜΑΚΑΡΙΟΝ",
    "ΑΦΘΑΡΤΟΣ",
    "ΑΦΘΑΡΤΟΝ",
    "ΑΙΩΝΙΟΣ",
    "ΣΥΜΒΕΒΗΚΟΣ",
    "ΦΑΙΝΟΜΕΝΑ",
    "ΥΠΑΡΧΕΙ",
    "ΥΠΑΡΧΕΙΝ",
    # Frequent Attic-Koine function words & verbs
    "ΟΥΚ",
    "ΟΥΧ",
    "ΟΥΤΩΣ",
    "ΟΝΤΩΣ",
    "ΠΑΝΤΑ",
    "ΠΑΝΤΩΝ",
    "ΠΑΣΙΝ",
    "ΜΟΝΟΝ",
    "ΠΟΛΛΑ",
    "ΠΟΛΛΩΝ",
    "ΜΑΛΛΟΝ",
    "ΜΑΛΙΣΤΑ",
    "ΑΛΛΑ",
    "ΟΥΤΕ",
    "ΜΗΤΕ",
    "ΓΑΡ",
    "ΚΑΙ",
    "ΜΕΝ",
    "ΤΩΝ",
    "ΤΟΝ",
    "ΤΗΣ",
    "ΤΟΥ",
    "ΤΟΙΣ",
    "ΤΑΙΣ",
    "ΤΗΝ",
    "ΤΟΥΣ",
    "ΠΡΟΣ",
    "ΚΑΤΑ",
    "ΜΕΤΑ",
    "ΥΠΟ",
    "ΑΠΟ",
    "ΔΙΑ",
    "ΕΙΣ",
    "ΟΤΙ",
    "ΕΙΝΑΙ",
    "ΕΧΕΙΝ",
    "ΕΧΕΙ",
    "ΛΕΓΕΙΝ",
    "ΛΕΓΕΙ",
    "ΠΡΑΤΤΕΙΝ",
    "ΖΗΝ",
    "ΗΜΩΝ",
    "ΗΜΙΝ",
    "ΥΜΩΝ",
    "ΑΥΤΩΝ",
    "ΑΥΤΟΣ",
    "ΑΥΤΟΥ",
    "ΤΙΝΕΣ",
    "ΤΙΝΑ",
    "ΟΣΟΝ",
    "ΕΠΕΙ",
    "ΕΑΝ",
    "ΚΑΙΤΟΙ",
    "ΠΑΡΑ",
    "ΑΝΕΥ",
    "ΕΠΙ",
    "ΠΡΟ",
    "ΣΥΝ",
    "ΩΣΤΕ",
    "ΔΙΟΤΙ",
    "ΕΤΙ",
    "ΝΥΝ",
    "ΟΜΩΣ",
    "ΔΥΝΑΜΙΣ",
    "ΔΥΝΑΜΙΝ",
    "ΕΝΕΡΓΕΙΑ",
    "ΚΙΝΗΣΙΣ",
    "ΚΙΝΗΣΕΩΣ",
    "ΜΕΓΕΘΟΣ",
    "ΣΧΗΜΑ",
    "ΜΟΡΦΗ",
    "ΦΩΝΗ",
    "ΦΩΝΗΣ",
    "ΓΡΑΜΜΑ",
    "ΒΙΒΛΙΟΝ",
)

# Common pre-79 CE Greek literary prose syllabic patterns to supplement n-gram priors
# with realistic inflectional transitions without inflating single-word matches.
_PROSE_BACKGROUND_TEXT: str = (
    "ΤΟΝΜΕΝΓΑΡΒΙΟΝΚΑΙΤΗΝΦΥΣΙΝΤΩΝΑΝΘΡΩΠΩΝΚΑΙΤΩΝΘΕΩΝΠΕΡΙΗΔΟΝΗΣ"
    "ΚΑΙΑΡΕΤΗΣΚΑΙΔΙΚΑΙΟΣΥΝΗΣΛΕΓΕΙΝΧΡΗΔΙΚΑΙΑΛΟΓΟΝΕΡΓΟΝΠΡΑΤΤΕΙΝ"
    "ΠΕΡΙΦΥΣΕΩΣΚΑΙΔΟΞΗΣΚΑΙΑΛΗΘΕΙΑΣΕΙΝΑΙΜΑΚΑΡΙΟΝΖΗΝΕΝΑΤΑΡΑΞΙΑΙ"
    "ΚΑΙΑΠΟΝΙΑΙΟΥΚΕΣΤΙΝΗΔΕΩΣΖΗΝΑΝΕΥΤΟΥΦΡΟΝΙΜΩΣΚΑΙΔΙΚΑΙΩΣ"
    "ΦΙΛΙΑΤΗΣΨΥΧΗΣΚΑΙΑΙΣΘΗΣΙΣΤΟΥΣΩΜΑΤΟΣΚΑΤΑΦΥΣΙΝΥΠΑΡΧΕΙ"
    "ΠΡΟΣΤΟΥΣΘΕΟΥΣΕΥΣΕΒΕΙΑΝΕΧΕΙΝΚΑΙΜΗΔΕΝΚΑΚΟΝΥΠΟΛΑΜΒΑΝΕΙΝ"
)


def normalize_unspaced_greek(text: str) -> str:
    """Normalize input text to unspaced uppercase 24-letter Ancient Greek."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    upper = stripped.upper().replace("ς", "Σ").replace("Ϲ", "Σ").replace("ϲ", "Σ")
    allowed = set(GREEK_ALPHABET)
    return "".join(ch for ch in upper if ch in allowed)


def _build_ngram_tables() -> tuple[dict[str, float], dict[str, float]]:
    """Build Laplace-smoothed character bigram and trigram log-probabilities."""
    corpus_tokens = list(PRE79_EPICUREAN_LEXICON) + [_PROSE_BACKGROUND_TEXT] * 4
    bg_counts: Counter[str] = Counter()
    tg_counts: Counter[str] = Counter()
    unigram_counts: Counter[str] = Counter()

    for tok in corpus_tokens:
        norm = normalize_unspaced_greek(tok)
        for ch in norm:
            unigram_counts[ch] += 1
        for i in range(len(norm) - 1):
            bg_counts[norm[i : i + 2]] += 1
        for i in range(len(norm) - 2):
            tg_counts[norm[i : i + 3]] += 1

    # Conditional transition log-probs P(c2 | c1) and P(c3 | c1 c2) with Laplace smoothing
    v_size = len(GREEK_ALPHABET)
    alpha_bg = 0.25
    alpha_tg = 0.10

    bg_row_totals: dict[str, float] = {
        c1: sum(bg_counts.get(c1 + c2, 0) for c2 in GREEK_ALPHABET) + alpha_bg * v_size
        for c1 in GREEK_ALPHABET
    }
    bigram_log_priors: dict[str, float] = {}
    for c1 in GREEK_ALPHABET:
        denom = bg_row_totals[c1]
        for c2 in GREEK_ALPHABET:
            bg = c1 + c2
            bigram_log_priors[bg] = math.log((bg_counts.get(bg, 0) + alpha_bg) / denom)

    trigram_log_priors: dict[str, float] = {}
    for c1 in GREEK_ALPHABET:
        for c2 in GREEK_ALPHABET:
            prefix = c1 + c2
            row_sum = sum(tg_counts.get(prefix + c3, 0) for c3 in GREEK_ALPHABET) + alpha_tg * v_size
            for c3 in GREEK_ALPHABET:
                tg = prefix + c3
                trigram_log_priors[tg] = math.log((tg_counts.get(tg, 0) + alpha_tg) / row_sum)

    return bigram_log_priors, trigram_log_priors


GREEK_BIGRAM_LOG_PRIORS, GREEK_TRIGRAM_LOG_PRIORS = _build_ngram_tables()

_LEXICON_SORTED: tuple[str, ...] = tuple(
    sorted(set(PRE79_EPICUREAN_LEXICON), key=lambda w: (-len(w), w))
)
_UNIFORM_LOG_PROB: float = math.log(1.0 / len(GREEK_ALPHABET))  # ~ -3.178


def score_unspaced_greek_ngrams(text: str) -> dict[str, Any]:
    """Score a candidate unspaced Greek string against pre-79 CE bigrams/trigrams
    and the curated Herculaneum Epicurean lexicon.

    Never alters or draws onto ink maps.
    """
    raw_non_ws = sum(1 for ch in text if not ch.isspace())
    norm = normalize_unspaced_greek(text)
    n_chars = len(norm)
    greek_frac = float(n_chars / raw_non_ws) if raw_non_ws > 0 else 0.0

    if n_chars == 0:
        return {
            "normalized_text": "",
            "n_chars": 0,
            "greek_char_fraction": 0.0,
            "top_words": [],
            "matched_spans": [],
            "lexicon_coverage": 0.0,
            "bigram_log_prob": -99.0,
            "trigram_log_prob": -99.0,
            "ngram_log_prob": -99.0,
            "plausibility_score": 0.0,
        }

    # Exact substring lexicon matches (prefer longer words, track non-overlapping coverage)
    matched_spans: list[dict[str, Any]] = []
    word_hits: dict[str, tuple[int, int]] = {}  # word -> (count, first_pos)
    covered = [False] * n_chars

    for word in _LEXICON_SORTED:
        wlen = len(word)
        if wlen > n_chars:
            continue
        start = 0
        cnt = 0
        first_pos = -1
        while True:
            idx = norm.find(word, start)
            if idx < 0:
                break
            if first_pos < 0:
                first_pos = idx
            cnt += 1
            matched_spans.append({"word": word, "start": idx, "end": idx + wlen})
            if wlen >= 3:
                for pos in range(idx, idx + wlen):
                    covered[pos] = True
            start = idx + 1
        if cnt > 0:
            word_hits[word] = (cnt, first_pos)

    matched_spans.sort(key=lambda sp: (sp["start"], -(sp["end"] - sp["start"])))
    top_words = [
        w
        for w, (cnt, first_pos) in sorted(
            word_hits.items(),
            key=lambda kv: (-len(kv[0]), -kv[1][0], kv[1][1], kv[0]),
        )
    ]
    lexicon_coverage = float(sum(covered) / n_chars)

    if n_chars >= 2:
        bg_vals = [
            GREEK_BIGRAM_LOG_PRIORS.get(norm[i : i + 2], _UNIFORM_LOG_PROB)
            for i in range(n_chars - 1)
        ]
        bg_mean = float(sum(bg_vals) / len(bg_vals))
    else:
        bg_mean = _UNIFORM_LOG_PROB

    if n_chars >= 3:
        tg_vals = [
            GREEK_TRIGRAM_LOG_PRIORS.get(norm[i : i + 3], _UNIFORM_LOG_PROB)
            for i in range(n_chars - 2)
        ]
        tg_mean = float(sum(tg_vals) / len(tg_vals))
        ngram_log_prob = 0.45 * bg_mean + 0.55 * tg_mean
    else:
        tg_mean = bg_mean
        ngram_log_prob = bg_mean

    # Map conditional n-gram log-prob (~ -3.45 random .. -1.85 native Greek) + lexicon coverage into [0, 1]
    ngram_norm = max(0.0, min(1.0, (ngram_log_prob - (-3.45)) / ((-1.85) - (-3.45))))
    if n_chars < 2:
        ngram_norm = 0.15
    raw_score = (0.55 * ngram_norm + 0.45 * lexicon_coverage) * (0.5 + 0.5 * greek_frac)
    plausibility_score = round(max(0.0, min(1.0, raw_score)), 4)

    return {
        "normalized_text": norm,
        "n_chars": n_chars,
        "greek_char_fraction": round(greek_frac, 4),
        "top_words": top_words[:12],
        "matched_spans": matched_spans,
        "lexicon_coverage": round(lexicon_coverage, 4),
        "bigram_log_prob": round(bg_mean, 4),
        "trigram_log_prob": round(tg_mean, 4),
        "ngram_log_prob": round(ngram_log_prob, 4),
        "plausibility_score": plausibility_score,
    }


__all__ = [
    "GREEK_ALPHABET",
    "GREEK_BIGRAM_LOG_PRIORS",
    "GREEK_TRIGRAM_LOG_PRIORS",
    "PRE79_EPICUREAN_LEXICON",
    "normalize_unspaced_greek",
    "score_unspaced_greek_ngrams",
]
