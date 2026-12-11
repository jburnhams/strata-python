"""Short read-aloud stories with listening questions: the checks, the score, patch validation and the best-of-N loop every app shares.

A story is `{title, paragraphs, questions[{id, kind, skill, prompt, choices, key, evidence}]}`; a spec is the brief, key facts (each with
`must_say`, words of which one must appear), the reading level, limits, item types and required skills. The same spec goes to every
model call (write, judge, edit): the models are the strata-models roles `write-story`, `judge-story` and `edit-story`; this module is
everything that is not a model, so an app and the service score and validate a story the same way.

The total (0..1) is half computed here (key-fact wording, limits, word list, skills, choice form, British English) and half a judge's
reading (blind answers against the keys, evidence, level, brief, narrative, distractors, listening-only, subject hook). The word lists are a
**score only**: never a limit and never shown to a model. A category with no value is left out and the rest rescaled. A story missing a key
fact takes a penalty on top, so it cannot beat one that has them all (`DEFAULT_SCORING`, replaceable as a whole).

`best_of_n` writes nothing itself: the caller passes `judge(story)` and `edit(story, issues, weakest)` callables, so it runs on any model,
a fake in a test, or a queue.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal, cast

Json = dict[str, Any]

DEFAULT_SCORING: Json = {
    "computed": {  # share 0.50
        "key_facts": 0.20,  # every key fact in its required wording
        "length": 0.08,  # sentences and choices within the limits
        "word_list": 0.07,  # share of words on the early-years lists: a score, not a limit
        "skills": 0.08,  # the required question kinds and skills are present
        "distractor_form": 0.05,  # choices alike in form, none sounding like another
        "british": 0.02,  # no American spelling or word
    },
    "judged": {  # share 0.50, from the judge's reading
        "blind_answers": 0.10,  # the judge, not shown the keys, picks the key
        "evidence_stated": 0.07,  # each answer stated outright, no inference unless the skill is inference
        "reading_level": 0.06,
        "brief_fidelity": 0.07,
        "narrative": 0.05,
        "distractor_quality": 0.06,
        "listening_only": 0.05,
        "subject_hook": 0.04,  # left out when the brief names no hook
    },
    "gate": {"missing_key_fact_penalty": 0.20},
    "targets": {"reception_word_score": 0.85, "year1_word_score": 0.80},
}

SCAFFOLD = frozenset(
    "blank happened happen first last colour story tap order word fits fit goes which what who where why how did does listen hear heard end next after before".split()  # noqa: SIM905
)
AMERICAN = re.compile(
    r"\b(color|colors|mom|mommy|cookie|cookies|favorite|gray|neighbor|candy|sidewalk|vacation|truck|sneakers|pants|diaper|trash|yard|recess|flashlight)\b"
)


# ---- text helpers -------------------------------------------------------------------------------------------------------------------------
def tokens(text: str | None) -> list[str]:
    return re.findall(r"[a-z]+(?:'[a-z]+)?", (text or "").lower())


_SENT = re.compile(
    r"[^.!?]+(?:[.!?]+|$)"
)  # a trailing fragment without a full stop is still a sentence: it must reach the judge


def sentences(paragraphs: Iterable[str]) -> list[str]:
    out: list[str] = []
    for p in paragraphs:
        out += [s.strip() for s in _SENT.findall(p) if s.strip()]
    return out


def numbered(paragraphs: Iterable[str]) -> list[str]:
    """The paragraphs with each sentence numbered from 1 across the whole story, as the judge and editor are shown them."""
    n = 0
    out: list[str] = []
    for p in paragraphs:
        ps: list[str] = []
        for s in _SENT.findall(p):
            if not s.strip():
                continue
            n += 1
            ps.append(f"[{n}] {s.strip()}")
        out.append(" ".join(ps))
    return out


def norm(s: str | None) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9>' ]", "", (s or "").lower().replace("\u2019", "'"))).strip()


def normseq(s: str | None) -> str:
    return " > ".join(norm(p) for p in (s or "").split(">"))


def same_answer(kind: str | None, a: str | None, b: str | None) -> bool:
    f = normseq if kind == "sequence" else norm
    return f(a) == f(b)


# ---- words as a score ---------------------------------------------------------------------------------------------------------------------
def stem_ok(w: str, ok: Iterable[str]) -> bool:
    """True when the word, or a plain inflection of it (plural, -ed, -ing, -ly, a doubled consonant, -ies), is in `ok`. Only the suffix the word
    has is stripped, so "dogs" does not match "do"."""
    pool = ok if isinstance(ok, (set, frozenset)) else set(ok)
    c = {w}
    for suffix, stems in (
        ("ies", ("y",)),
        ("ied", ("y",)),
        ("es", ("",)),
        ("s", ("",)),
        ("ed", ("", "e")),
        ("ing", ("", "e")),
        ("ly", ("",)),
    ):
        if w.endswith(suffix) and len(w) > len(suffix) + 1:
            root = w[: -len(suffix)]
            for add in stems:
                c.add(root + add)
            if suffix in ("ed", "ing") and len(root) > 2 and root[-1] == root[-2]:
                c.add(root[:-1])
    return any(x in pool for x in c if x)


def _hidden(spec: Mapping[str, Any], name: str, default: Any) -> Any:
    """A setting of the checks that models must not see (the word score's target, the story's own words): `_name` in the spec, which
    `public_spec` strips; the plain `name` is read too, for a spec that has no reason to hide it."""
    return spec.get("_" + name, spec.get(name, default))


def exempt_words(spec: Mapping[str, Any]) -> set[str]:
    """Words that do not count against the word score: question scaffolding, the spec's own story words and its key facts' words."""
    out = set(SCAFFOLD) | {str(w).lower() for w in _hidden(spec, "story_words", [])}
    for f in spec.get("key_facts", []):
        out |= {w.replace("'s", "") for w in tokens(f.get("text", ""))}
    return out


def word_score(
    spec: Mapping[str, Any], story: Mapping[str, Any], known: Iterable[str] | None
) -> tuple[float | None, list[str]]:
    """(share of the story's words on the list, the unknown words); (None, []) when there is no list, so the score is left out."""
    known_set = set(known or ())
    if not known_set:
        return None, []
    texts = [" ".join(story.get("paragraphs", []))] + [
        f"{q.get('prompt', '')} {' '.join(q.get('choices', []))}" for q in story.get("questions", [])
    ]
    ex = exempt_words(spec)
    toks = [w.replace("'s", "") for t in texts for w in tokens(t)]
    toks = [w for w in toks if not stem_ok(w, ex)]
    unk = [w for w in toks if not stem_ok(w, known_set)]
    return 1 - len(unk) / max(1, len(toks)), sorted(set(unk))


# ---- sounds alike (letters only: no pronunciation dictionary needed) ----------------------------------------------------------------------
def _tail(w: str) -> str:
    """The rime of a word, spelling-based: from the last vowel group (not a final silent e) to the end."""
    w = re.sub(r"e$", "", w) if len(w) > 3 and not re.search(r"[aeiou]e$", w[:-1]) else w
    m = list(re.finditer(r"[aeiouy]+", w))
    return w[m[-1].start() :] if m else w


def _lev(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        n = [i]
        for j, y in enumerate(b, 1):
            n.append(min(d[j] + 1, n[-1] + 1, d[j - 1] + (x != y)))
        d = n
    return d[-1]


def sounds_alike(a: str, b: str) -> bool:
    """True when the last words of two choices rhyme by spelling or differ by one letter (a listening-only item cannot tell them apart)."""
    wa, wb = tokens(a), tokens(b)
    if not wa or not wb or wa[-1] == wb[-1]:
        return False
    x, y = wa[-1], wb[-1]
    return (_tail(x) == _tail(y) and len(_tail(x)) >= 2) or (min(len(x), len(y)) >= 3 and _lev(x, y) <= 1)


# ---- computed half ------------------------------------------------------------------------------------------------------------------------
def _has(txt: str, f: Mapping[str, Any]) -> bool:
    return any(
        re.search(r"\b" + re.escape(str(m).lower()) + r"(?:s|es|d|ed|ing|ly)?\b", txt) for m in f.get("must_say", [])
    )


DEFAULT_CHOICE_COUNTS: dict[str, tuple[int, int]] = {"sequence": (3, 4), "*": (2, 3)}


def _choice_counts(lim: Mapping[str, Any], kind: str) -> tuple[int, int]:
    """(fewest, most) choices for a question kind: the spec's `limits.choice_counts` (kind or "*" to [fewest, most]),
    else `DEFAULT_CHOICE_COUNTS`: a sequence has three or four cards, any other question two or three choices."""
    given: Mapping[str, Any] = lim.get("choice_counts", {})
    for table in (given, DEFAULT_CHOICE_COUNTS):
        for k in (kind, "*"):
            if k in table:
                lo, hi = table[k]
                return int(lo), int(hi)
    return 0, 10**6


def code_checks(spec: Mapping[str, Any], story: Mapping[str, Any]) -> list[tuple[str, str]]:
    """[(where, message)] problems found by code: required wording, limits, key and choices, choice form, sound-alikes, American forms."""
    lim: Mapping[str, Any] = spec.get("limits", {})
    probs: list[tuple[str, str]] = []
    paras: list[str] = story.get("paragraphs", [])
    ss = sentences(paras)
    txt = " ".join(paras).lower()
    for f in spec.get("key_facts", []):
        if not _has(txt, f):
            probs.append(
                ("story", f"key fact {f['id']} ({f['text']}) is missing its required wording: one of {f['must_say']}")
            )
    max_s = lim.get("max_words_per_sentence")
    for i, s in enumerate(ss, 1):
        if max_s and len(s.split()) > max_s:
            probs.append(("story", f"sentence {i} has {len(s.split())} words (limit {max_s}): {s}"))
    if lim.get("max_sentences") and len(ss) > lim["max_sentences"]:
        probs.append(("story", f"{len(ss)} sentences (limit {lim['max_sentences']})"))
    if lim.get("max_paragraphs") and len(paras) > lim["max_paragraphs"]:
        probs.append(("story", "too many paragraphs"))
    arts, pron = {"a", "an", "the"}, {"it", "he", "she", "they"}
    for q in story.get("questions", []):
        qid = q["id"]
        ch: list[str] = q.get("choices", [])
        for c in ch:
            if lim.get("max_words_per_choice") and len(c.split()) > lim["max_words_per_choice"]:
                probs.append((qid, f"{qid}: choice too long ({len(c.split())} words): {c}"))
        lo, hi = _choice_counts(lim, str(q.get("kind", "")))
        if not lo <= len(ch) <= hi:
            want = f"{lo}" if lo == hi else f"{lo} to {hi}"
            probs.append((qid, f"{qid}: {len(ch)} choices ({q.get('kind', 'question')} questions have {want})"))
        if q.get("kind") == "sequence":
            if sorted(norm(x) for x in q.get("key", "").split(">")) != sorted(norm(x) for x in ch):
                probs.append((qid, f"{qid}: key is not an ordering of its cards"))
            continue
        if norm(q.get("key", "")) not in [norm(x) for x in ch]:
            probs.append((qid, f"{qid}: key is not among its choices"))
        for i in range(len(ch)):
            for j in range(i + 1, len(ch)):
                if sounds_alike(ch[i], ch[j]):
                    probs.append((qid, f"{qid}: choices '{ch[i]}' and '{ch[j]}' sound alike"))
        first = [(tokens(x) or [""])[0] for x in ch]
        if len({x.strip().endswith(".") for x in ch}) > 1 or len({x[:1].isupper() for x in ch}) > 1:
            probs.append((qid, f"{qid}: choices not alike in form (full stop or capital)"))
        if len({w in arts for w in first}) > 1 or len({w in pron for w in first}) > 1:
            probs.append((qid, f"{qid}: choices not alike in form (article or pronoun)"))
    qs: list[Mapping[str, Any]] = story.get("questions", [])
    blob = " ".join(
        [txt]
        + [str(q.get(k, "")) for q in qs for k in ("prompt", "key")]
        + [c for q in qs for c in q.get("choices", [])]
    ).lower()
    m = AMERICAN.search(blob)
    if m:
        probs.append(("story", f"American form: {m.group(0)}"))
    return probs


def computed_scores(
    spec: Mapping[str, Any],
    story: Mapping[str, Any],
    known: Iterable[str] | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, float | None]:
    """{category: 0..1 or None} for the computed half; `word_list` is None without a list."""
    probs = code_checks(spec, story)
    kf: list[Mapping[str, Any]] = spec.get("key_facts", [])
    txt = " ".join(story.get("paragraphs", [])).lower()
    have = sum(_has(txt, f) for f in kf)
    ss = sentences(story.get("paragraphs", []))
    lim: Mapping[str, Any] = spec.get("limits", {})
    max_s, max_c = lim.get("max_words_per_sentence"), lim.get("max_words_per_choice")
    qs: list[Mapping[str, Any]] = story.get("questions", [])
    chs = [c for q in qs for c in q.get("choices", [])]
    over = [s for s in ss if max_s and len(s.split()) > max_s]
    overc = [c for c in chs if max_c and len(c.split()) > max_c]
    excess = max(0, len(ss) - lim["max_sentences"]) if lim.get("max_sentences") else 0
    excess += max(0, len(story.get("paragraphs", [])) - lim["max_paragraphs"]) if lim.get("max_paragraphs") else 0
    length = 1 - (len(over) + len(overc) + excess) / max(1, len(ss) + len(chs))
    ws, _unk = word_score(spec, story, known)
    target = _hidden(spec, "word_score_target", (cfg or DEFAULT_SCORING)["targets"]["reception_word_score"])
    kinds = {q.get("kind") for q in qs} | {q.get("skill") for q in qs}
    need = list(
        dict.fromkeys(
            list(_hidden(spec, "required_kinds", ["detail", "gap", "order", "sequence"]))
            + list(spec.get("required_skills", []))
        )
    )
    skills = sum(k in kinds or (k == "gap" and "missing-word" in kinds) for k in need) / max(1, len(need))
    form_bad = {w for w, m in probs if "sound alike" in m or "not alike in form" in m}
    nq = max(1, len([q for q in qs if q.get("kind") != "sequence"]))
    return {
        "key_facts": have / len(kf) if kf else 1.0,
        "length": max(0.0, length),
        "word_list": None if ws is None else min(1.0, ws / target),
        "skills": skills,
        "distractor_form": max(0.0, 1 - len(form_bad) / nq),
        "british": 0.0 if any("American" in m for _w, m in probs) else 1.0,
    }


# ---- judged half --------------------------------------------------------------------------------------------------------------------------
def judged_scores(
    story: Mapping[str, Any], judge: Mapping[str, Any] | None, cfg: Mapping[str, Any] | None = None
) -> dict[str, float | None]:
    """{category: 0..1 or None} from a judge reading (the `judge-story` JSON). Blind answers are compared with the keys here, not by the model."""
    if not isinstance(judge, Mapping):
        return dict.fromkeys((cfg or DEFAULT_SCORING)["judged"])
    got = {a.get("id"): a for a in judge.get("answers", [])}
    qs: list[Mapping[str, Any]] = story.get("questions", [])
    right = sum(
        1 for q in qs if q["id"] in got and same_answer(q.get("kind"), got[q["id"]].get("choice", ""), q.get("key", ""))
    )
    infer = [
        bool(got[q["id"]].get("needs_inference"))
        for q in qs
        if q["id"] in got and q.get("skill") not in ("inference", "cause")
    ]
    sc: Mapping[str, Any] = judge.get("scores") or {}

    def five(k: str) -> float | None:
        v = sc.get(k)
        return None if not isinstance(v, (int, float)) else max(0.0, min(1.0, (float(v) - 1) / 4))

    stated = [bool(f.get("stated")) for f in judge.get("key_facts", [])]
    # no key-fact check in the reading leaves the category out, rather than scoring it full
    evidence = (sum(stated) / len(stated) * (1 - (sum(infer) / len(infer) if infer else 0.0))) if stated else None
    level = cast(Mapping[str, Any], judge.get("reading_level") or {})
    fits = 1.0 if level.get("fits") else 0.0
    rlv = five("vocabulary")
    return {
        "blind_answers": right / max(1, len(qs)),
        "evidence_stated": evidence,
        "reading_level": fits if rlv is None else 0.5 * fits + 0.5 * rlv,
        "brief_fidelity": five("brief_fidelity"),
        "narrative": five("narrative"),
        "distractor_quality": five("distractors"),
        "listening_only": five("listening_only"),
        "subject_hook": five("subject_hook"),
    }


def composite(
    computed: Mapping[str, float | None] | None,
    judged: Mapping[str, float | None] | None,
    cfg: Mapping[str, Any] | None = None,
) -> tuple[float, dict[str, float]]:
    """(total 0..1, {category: weighted part}), the gate applied. A category with no value is left out and the rest rescaled, so a candidate is
    never scored on a missing measurement; `judged` None leaves the judged half out (the total is then the computed half alone)."""
    cfg = cfg or DEFAULT_SCORING
    parts: dict[str, float] = {}
    w_all = 0.0
    for group, vals in (("computed", computed), ("judged", judged)):
        for k, w in cfg[group].items():
            v = (vals or {}).get(k)
            if v is None:
                continue
            parts[k] = w * v
            w_all += w
    total = sum(parts.values()) / w_all if w_all else 0.0
    kf = (computed or {}).get("key_facts")
    if kf is not None and kf < 1.0:
        total = max(0.0, total - cfg["gate"]["missing_key_fact_penalty"])
    return total, parts


def weakest(
    computed: Mapping[str, float | None],
    judged: Mapping[str, float | None] | None,
    cfg: Mapping[str, Any] | None = None,
    k: int = 3,
) -> list[str]:
    """The `k` categories losing the most weighted score (weight x shortfall), worst first: what an edit is told to improve."""
    cfg = cfg or DEFAULT_SCORING
    lost: list[tuple[float, str]] = []
    for group, vals in (("computed", computed), ("judged", judged)):
        for name, w in cfg[group].items():
            v = (vals or {}).get(name)
            if v is not None and v < 1.0:
                lost.append((w * (1 - v), name))
    return [name for _l, name in sorted(lost, reverse=True)[:k]]


def _problem_kinds(probs: Sequence[tuple[str, str]]) -> dict[str, int]:
    """How many code problems of each kind, so an edit may not add any (a reword that still leaves a long sentence is no worse than before)."""
    kinds = (
        "is missing its required wording",
        "choice too long",
        "key is not",
        "not an ordering",
        "sound alike",
        "not alike in form",
        "American form",
        "too many paragraphs",
        "sentences (limit",
    )
    out: dict[str, int] = {}
    for _w, m in probs:
        k = next(
            (k for k in kinds if k in m), "sentence over the word limit" if re.search(r"sentence \d+ has", m) else m
        )
        out[k] = out.get(k, 0) + 1
    return out


# ---- patches (edit-story) -----------------------------------------------------------------------------------------------------------------
def apply_patch(
    spec: Mapping[str, Any],
    story: Mapping[str, Any],
    edit: Mapping[str, Any] | None,
    issues: Sequence[Mapping[str, Any]] = (),
) -> tuple[Json, list[str]]:
    """(new story, errors): the edit's exact replacements applied to a copy of the story, validated. Each `before` is found exactly once and each
    change has a reason; no sentence is removed unless a reviewer issue names the story; no more than 3 new words in added sentences; evidence
    follows reworded sentences (by text overlap); the key facts' wording, the question kinds and skills are kept; no American form."""
    new: Json = copy.deepcopy(dict(story))
    errs: list[str] = []
    if not isinstance(story.get("paragraphs"), list) or not isinstance(story.get("questions"), list):
        return new, ["story has no paragraphs or questions"]
    old_s = sentences(story["paragraphs"])
    named = {i.get("where") for i in issues}
    for ch in (edit or {}).get("changes", []):
        w, b, a = ch.get("where", ""), ch.get("before", ""), ch.get("after", "")
        if not b or not str(ch.get("because", "")).strip():
            errs.append(f"empty before or reason in {w}")
            continue
        if w == "story":
            hits = [(i, p) for i, p in enumerate(new["paragraphs"]) if b in p]
            if sum(p.count(b) for _i, p in hits) != 1:
                errs.append(f"story before not found exactly once: {b!r}")
                continue
            i, p = hits[0]
            new["paragraphs"][i] = p.replace(b, a)
            fresh = len(set(tokens(a)) - set(tokens(b)))
            if fresh > (
                3 if len(sentences([a])) > len(sentences([b])) else 6
            ):  # a reword may bring a few words, a split fewer
                errs.append(f"patch adds new content: only split or reword what is there ({b!r})")
            if len(sentences([b])) > len(sentences([a])) and "story" not in named:
                errs.append(f"sentence removed without a reviewer issue on the story: {b!r}")
            continue
        m = re.fullmatch(r"(q\d+)\.(prompt|key|choices)", w)
        q = next((q for q in new["questions"] if m and q["id"] == m.group(1)), None)
        if not q or not m:
            errs.append(f"bad where {w!r}")
            continue
        fld = m.group(2)
        if fld == "choices":
            if b not in q["choices"]:
                errs.append(f"{w}: choice {b!r} not present")
                continue
            q["choices"][q["choices"].index(b)] = a
            if q.get("kind") == "sequence":
                q["key"] = q["key"].replace(b, a)
            elif q["key"] == b:
                q["key"] = a
        else:
            if fld == "key" and b not in q[fld] and a in [x.strip() for x in q[fld].split(">")]:
                continue  # already changed together with its choice
            if q[fld].count(b) != 1:
                errs.append(f"{w}: before not found exactly once: {b!r}")
                continue
            q[fld] = q[fld].replace(b, a)
    new_s = sentences(new["paragraphs"])

    def carried(old_sentence: str) -> int | None:
        if old_sentence in new_s:
            return new_s.index(old_sentence) + 1
        ow = set(tokens(old_sentence))
        best = max(((len(ow & set(tokens(t))) / max(1, len(ow)), i) for i, t in enumerate(new_s, 1)), default=(0.0, 0))
        return best[1] if best[0] >= 0.6 else None

    for q, oq in zip(new["questions"], story["questions"], strict=False):
        old_ev: list[int] = list(oq.get("evidence", []))
        ev = [carried(old_s[n - 1]) if 0 < n <= len(old_s) else None for n in old_ev]
        q["evidence"] = sorted({e for e in ev if e}) or (
            list(oq.get("evidence", [])) if len(new_s) == len(old_s) else []
        )
    for u in (edit or {}).get("evidence_updates", []):
        q = next((q for q in new["questions"] if q["id"] == u.get("id")), None)
        if q:
            ev_new = [n for n in u.get("evidence", []) if isinstance(n, int)]
            if any(not 1 <= n <= len(new_s) for n in ev_new) or len(ev_new) != len(u.get("evidence", [])):
                errs.append(f"{u.get('id')}: evidence update names a sentence that is not in the story")
                continue
            q["evidence"] = ev_new
    errs += [f"{q['id']}: evidence lost" for q in new["questions"] if not q.get("evidence")]
    before_n = _problem_kinds(code_checks(spec, story))
    after = code_checks(spec, new)
    after_n = _problem_kinds(after)
    for kind, n in after_n.items():
        if n > before_n.get(kind, 0):
            errs.append(f"after edit: more '{kind}' problems ({before_n.get(kind, 0)} -> {n})")
    return new, errs


# ---- what the judge and editor are shown --------------------------------------------------------------------------------------------------
def public_spec(spec: Mapping[str, Any]) -> Json:
    """The spec as models see it: no hidden fields (names starting with an underscore), at any depth."""

    def clean(v: Any) -> Any:
        if isinstance(v, Mapping):
            return {k: clean(x) for k, x in cast(Mapping[str, Any], v).items() if not str(k).startswith("_")}
        if isinstance(v, list):
            return [clean(x) for x in cast(list[Any], v)]
        return v

    return cast(Json, clean(spec))


def blind_context(spec: Mapping[str, Any], story: Mapping[str, Any]) -> Json:
    """The judge's context: the story with numbered sentences and the questions without keys or evidence."""
    return {
        "spec": public_spec(spec),
        "title": story.get("title", ""),
        "story": numbered(story.get("paragraphs", [])),
        "questions": [
            {"id": q["id"], "kind": q["kind"], "prompt": q["prompt"], "choices": q["choices"]}
            for q in story.get("questions", [])
        ],
    }


def edit_context(
    spec: Mapping[str, Any],
    story: Mapping[str, Any],
    issues: Sequence[Mapping[str, Any]],
    weakest_categories: Sequence[str] = (),
) -> Json:
    """The editor's context: the story, its questions with keys, the issues to cure and the weakest score categories to aim at."""
    ctx: Json = {
        "spec": public_spec(spec),
        "title": story.get("title", ""),
        "story": numbered(story.get("paragraphs", [])),
        "questions": story.get("questions", []),
        "issues": list(issues),
    }
    if weakest_categories:
        ctx["weakest"] = list(weakest_categories)
    return ctx


def blockers(judge: Mapping[str, Any] | None, probs: Sequence[tuple[str, str]]) -> list[Json]:
    """The issues that make a story revise: the judge's blockers plus every code problem. A story passes when this is empty (the verdict is
    derived here, never taken from the model)."""
    out: list[Json] = []
    raw = cast(list[Any], (judge or {}).get("issues", []))
    for i in raw:
        if isinstance(i, dict) and cast(Json, i).get("severity") == "blocker":
            out.append(cast(Json, i))
    out += [{"where": w, "severity": "blocker", "type": "code-check", "note": m} for w, m in probs]
    return out


# ---- best of N ----------------------------------------------------------------------------------------------------------------------------
Source = Literal["draft", "edit", "manual", "rejected"]


@dataclass
class Candidate:
    """One story in a best-of-N run, with where it came from and how it scored."""

    story: Json
    round: int  # 0 is the draft
    parent: int | None  # index of the candidate it was edited from
    patch: Json | None
    patch_errors: list[str]
    judge: Json | None
    computed: dict[str, float | None]
    judged: dict[str, float | None]
    total: float
    parts: dict[str, float]
    issues: list[Json] = field(default_factory=lambda: [])
    source: Source = "edit"  # a "rejected" edit is one whose patch failed or changed nothing: kept, with its parent's story and scores
    weights_version: str = ""  # which scoring weights made `total` and `parts` (the caller's name for them)

    @property
    def judged_ok(self) -> bool:
        """A judge reading exists: a candidate whose judge call failed is unjudged, never a pass."""
        return self.judge is not None

    @property
    def passes(self) -> bool:
        return self.judged_ok and not self.issues


@dataclass
class BestOfN:
    candidates: list[Candidate]
    best: int  # index into candidates

    @property
    def winner(self) -> Candidate:
        return self.candidates[self.best]


def score_candidate(
    spec: Mapping[str, Any],
    story: Json,
    judge_reading: Json | None,
    *,
    round: int,
    parent: int | None,
    patch: Json | None = None,
    patch_errors: list[str] | None = None,
    known: Iterable[str] | None = None,
    cfg: Mapping[str, Any] | None = None,
    source: Source = "edit",
    weights_version: str = "",
) -> Candidate:
    comp = computed_scores(spec, story, known, cfg)
    jud = judged_scores(story, judge_reading, cfg)
    total, parts = composite(comp, jud if judge_reading else None, cfg)
    return Candidate(
        story,
        round,
        parent,
        patch,
        patch_errors or [],
        judge_reading,
        comp,
        jud,
        total,
        parts,
        blockers(judge_reading, code_checks(spec, story)),
        source,
        weights_version,
    )


def best_of_n(
    spec: Mapping[str, Any],
    draft: Json,
    judge: Callable[[Json], Json | None],
    edit: Callable[[Json, list[Json], list[str]], Json | Sequence[Json] | None],
    *,
    n: int = 3,
    known: Iterable[str] | None = None,
    cfg: Mapping[str, Any] | None = None,
    stop_total: float = 0.95,
    stall: int = 2,
    max_calls: int | None = None,
    budget: float | None = None,
    cost: Callable[[], float] | None = None,
    concurrent: bool = False,
    weights_version: str = "",
) -> BestOfN:
    """Judge the draft, then up to `n` edit rounds, each from the best candidate so far, told its blockers and its weakest score categories.
    `judge(story)` returns a judge-story reading (or None on a failed call); `edit(story, issues, weakest)` an edit-story answer (or None), or
    a list of them (n-best): each patch of a round is applied and scored as its own candidate, and the best of them leads the next round.
    Every candidate is kept with its scores, parent and patch. Stops early when the best passes with a total of at least `stop_total` (0.95) or
    `stall` rounds (2) in all bring no accepted change (a patch rejected, no change, or no answer); a candidate whose judge call failed is
    unjudged: never a pass, never ranked above a judged one. The winner is the highest total (the gate keeps a story missing a key fact below
    one that has them all); a tie goes to the earlier candidate.

    Limits on spend: `max_calls` stops before a judge or edit call would pass that many; `budget` stops once `cost()` (the caller's running
    total in its own unit) has reached it. Both are checked before each edit call, so a round (its judge calls, and every patch of an n-best answer) may finish past them,
    and the draft is always judged. `concurrent` runs the draft's judge call and the first round's edit call together: the first edit is then told only what code
    finds wrong (not the judge's blockers) and the judge's `weakest` is from the code scores alone; use it when both calls are slow and
    independent. `weights_version` is stored on every candidate to say which weights scored it."""
    known_set = set(known) if known is not None else None
    draft = copy.deepcopy(
        draft
    )  # the callables get copies: one that mutates its argument cannot rewrite a stored candidate
    calls = 0

    def room() -> bool:
        return (max_calls is None or calls < max_calls) and (budget is None or cost is None or cost() < budget)

    def scored(story: Json, reading: Json | None, **kw: Any) -> Candidate:
        return score_candidate(spec, story, reading, known=known_set, cfg=cfg, weights_version=weights_version, **kw)

    first: Json | Sequence[Json] | None = None
    first_asked = False
    if concurrent and n >= 1 and (max_calls is None or max_calls >= 2):
        code_only = scored(draft, None, round=0, parent=None, source="draft")
        with ThreadPoolExecutor(max_workers=2) as pool:
            reading_f = pool.submit(judge, copy.deepcopy(draft))
            edit_f = pool.submit(
                edit,
                copy.deepcopy(draft),
                blockers(None, code_checks(spec, draft)),
                weakest(code_only.computed, None, cfg),
            )
            reading, first = reading_f.result(), edit_f.result()
        calls += 2
        first_asked = True
    else:
        reading = judge(copy.deepcopy(draft))
        calls += 1
    cands = [scored(draft, reading, round=0, parent=None, source="draft")]
    best, stalled = 0, 0
    for r in range(1, n + 1):
        cur = cands[best]
        if cur.passes and cur.total >= stop_total:
            break
        if first_asked:
            patches, first_asked = first, False
        else:
            if not room():
                break
            patches = edit(
                copy.deepcopy(cur.story),
                copy.deepcopy(cur.issues),
                weakest(cur.computed, cur.judged if cur.judge else None, cfg),
            )
            calls += 1
        asked: list[Json] = [] if not patches else [patches] if isinstance(patches, Mapping) else list(patches)
        parent, got_one = best, False
        for patch in asked:
            if not patch:
                continue
            new, errs = apply_patch(spec, cur.story, patch, cur.issues)
            if errs or new == cur.story:
                cands.append(
                    Candidate(
                        cur.story,
                        r,
                        parent,
                        patch,
                        errs or ["no change"],
                        cur.judge,
                        cur.computed,
                        cur.judged,
                        cur.total,
                        cur.parts,
                        cur.issues,
                        "rejected",
                        weights_version,
                    )
                )
                continue
            got_one = True
            c = scored(new, judge(copy.deepcopy(new)), round=r, parent=parent, patch=patch)
            calls += 1
            cands.append(c)
            if (c.judged_ok, c.total) > (
                cands[best].judged_ok,
                cands[best].total,
            ):  # an unjudged reading never outranks a judged one
                best = len(cands) - 1
        stalled += 0 if got_one else 1
        if stalled >= stall:
            break
    return BestOfN(cands, best)
