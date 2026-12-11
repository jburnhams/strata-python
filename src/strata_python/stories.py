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
from dataclasses import dataclass, field
from typing import Any, cast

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


def sentences(paragraphs: Iterable[str]) -> list[str]:
    out: list[str] = []
    for p in paragraphs:
        out += [s.strip() for s in re.findall(r"[^.!?]+[.!?]+", p)]
    return out


def numbered(paragraphs: Iterable[str]) -> list[str]:
    """The paragraphs with each sentence numbered from 1 across the whole story, as the judge and editor are shown them."""
    n = 0
    out: list[str] = []
    for p in paragraphs:
        ps: list[str] = []
        for s in re.findall(r"[^.!?]+[.!?]+", p):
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
    """True when the word, or a plain inflection of it (plural, -ed, -ing, doubled consonant, -ies), is in `ok`."""
    pool = ok if isinstance(ok, (set, frozenset)) else set(ok)
    c = {w, w.rstrip("s"), w[:-2], w[:-1], w[:-3], w[:-3] + "e", w[:-2] + "e", w[:-1] + "e"}
    if len(w) > 2 and w[-1] == w[-2]:
        c.add(w[:-1])
    if w.endswith("ed") and len(w) > 4 and w[-3] == w[-4]:
        c.add(w[:-3])
    if w.endswith("ing") and len(w) > 5 and w[-4] == w[-5]:
        c.add(w[:-4])
    if w.endswith(("ied", "ies")):
        c.add(w[:-3] + "y")
    return any(x in pool for x in c if x)


def exempt_words(spec: Mapping[str, Any]) -> set[str]:
    """Words that do not count against the word score: question scaffolding, the spec's own story words and its key facts' words."""
    out = set(SCAFFOLD) | {str(w).lower() for w in spec.get("story_words", [])}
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
    return any(re.search(r"\b" + re.escape(str(m).lower()), txt) for m in f.get("must_say", []))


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
    spec: Mapping[str, Any], story: Mapping[str, Any], known: Iterable[str] | None = None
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
    length = 1 - (len(over) + len(overc)) / max(1, len(ss) + len(chs))
    ws, _unk = word_score(spec, story, known)
    target = spec.get("word_score_target", DEFAULT_SCORING["targets"]["reception_word_score"])
    kinds = {q.get("kind") for q in qs} | {q.get("skill") for q in qs}
    need = list(
        dict.fromkeys(
            list(spec.get("required_kinds", ["detail", "gap", "order", "sequence"]))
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
    sc: Mapping[str, Any] = judge.get("scores", {})

    def five(k: str) -> float | None:
        v = sc.get(k)
        return None if not isinstance(v, (int, float)) else max(0.0, min(1.0, (float(v) - 1) / 4))

    stated = [bool(f.get("stated")) for f in judge.get("key_facts", [])]
    evidence = (sum(stated) / len(stated) if stated else 1.0) * (1 - (sum(infer) / len(infer) if infer else 0.0))
    fits = 1.0 if judge.get("reading_level", {}).get("fits") else 0.0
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
    if computed and (computed.get("key_facts") or 1.0) < 1.0:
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
            if len(sentences([a])) > len(sentences([b])) and len(set(tokens(a)) - set(tokens(b))) > 3:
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
            if fld == "key" and q[fld].count(b) != 1 and a in q[fld]:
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
            q["evidence"] = list(u.get("evidence", []))
    errs += [f"{q['id']}: evidence lost" for q in new["questions"] if not q.get("evidence")]
    kinds_before = {(q.get("kind"), q.get("skill")) for q in story["questions"]}
    kinds_after = {(q.get("kind"), q.get("skill")) for q in new["questions"]}
    if kinds_before - kinds_after:
        errs.append(f"question kinds or skills lost: {sorted(map(str, kinds_before - kinds_after))}")
    before_probs = {m for _w, m in code_checks(spec, story) if m.startswith("key fact")}
    errs += [
        f"after edit: {m}"
        for _w, m in code_checks(spec, new)
        if (m.startswith("key fact") and m not in before_probs) or m.startswith("American")
    ]
    return new, errs


# ---- what the judge and editor are shown --------------------------------------------------------------------------------------------------
def public_spec(spec: Mapping[str, Any]) -> Json:
    """The spec as models see it: no hidden fields (names starting with an underscore)."""
    return {k: v for k, v in spec.items() if not k.startswith("_")}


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
    source: str = "edit"  # "draft", "edit", "manual" (a person's change, scored the same way) or "rejected" (an edit whose patch failed: kept, as the parent)

    @property
    def passes(self) -> bool:
        return not self.issues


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
    source: str = "edit",
) -> Candidate:
    comp = computed_scores(spec, story, known)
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
    )


def best_of_n(
    spec: Mapping[str, Any],
    draft: Json,
    judge: Callable[[Json], Json | None],
    edit: Callable[[Json, list[Json], list[str]], Json | None],
    *,
    n: int = 3,
    known: Iterable[str] | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> BestOfN:
    """Judge the draft, then up to `n` edit rounds, each from the best candidate so far, told its blockers and its weakest score categories.
    `judge(story)` returns a judge-story reading (or None on a failed call); `edit(story, issues, weakest)` an edit-story answer (or None).
    Every candidate is kept with its scores, parent and patch. Stops early when the best passes with a total of at least 0.95 or an edit is
    rejected or brings no change twice. The winner is the highest total (the gate keeps a story missing a key fact below one that has them
    all); a tie goes to the earlier candidate."""
    known_set = set(known) if known is not None else None
    cands = [score_candidate(spec, draft, judge(draft), round=0, parent=None, known=known_set, cfg=cfg, source="draft")]
    best, stalled = 0, 0
    for r in range(1, n + 1):
        cur = cands[best]
        if cur.passes and cur.total >= 0.95:
            break
        patch = edit(cur.story, cur.issues, weakest(cur.computed, cur.judged if cur.judge else None, cfg))
        if not patch:
            stalled += 1
            if stalled >= 2:
                break
            continue
        new, errs = apply_patch(spec, cur.story, patch, cur.issues)
        if errs or new == cur.story:
            stalled += 1
            cands.append(
                Candidate(
                    cur.story,
                    r,
                    best,
                    patch,
                    errs or ["no change"],
                    cur.judge,
                    cur.computed,
                    cur.judged,
                    cur.total,
                    cur.parts,
                    cur.issues,
                    "rejected",
                )
            )
            if stalled >= 2:
                break
            continue
        c = score_candidate(spec, new, judge(new), round=r, parent=best, patch=patch, known=known_set, cfg=cfg)
        cands.append(c)
        if c.total > cands[best].total:
            best = len(cands) - 1
    return BestOfN(cands, best)
