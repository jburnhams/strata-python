"""strata_python.speakers: turns, Audacity label tracks and the diarization error rate between two sets of turns."""

import pytest

from strata_python import speakers as S
from strata_python.clients import models as sm
from strata_python.testing import MODELS_RESULTS

T = S.Turn


def test_turns_come_from_a_diarize_answer_typed_or_not():
    raw = MODELS_RESULTS["diarize"]
    assert S.from_diarization(raw) == S.from_diarization(sm.Diarization.from_json(raw))
    assert S.from_diarization(raw)[:2] == [T(0.5, 2.0, "S1"), T(1.8, 4.0, "S2")]
    assert S.from_diarization({}) == []
    # a typed answer is read by its turns, so one built (or corrected) by hand keeps them
    built = sm.Diarization(
        turns=[sm.SpeakerTurn(0, 2, "S1")], voices=[], speech_s=2, overlap_s=0, duration=2, clip=None
    )
    assert S.from_diarization(built) == [T(0.0, 2.0, "S1")]


def test_tidy_orders_rounds_and_drops_empty_turns():
    assert S.tidy([T(3, 4, "b"), T(1.00049, 2, "a"), T(5, 5, "c")]) == [T(1.0, 2, "a"), T(3, 4, "b")]


def test_voices_are_totalled_in_order_of_first_speech():
    v = S.voices([T(5, 6, "a"), T(1, 3, "b"), T(0, 1, "a")])
    assert v == [S.VoiceTotal("a", 2.0, 2, 0), S.VoiceTotal("b", 2.0, 1, 1)]


def test_label_tracks_go_out_and_come_back():
    turns, unclear = [T(1, 2.5, "Mum"), T(2, 3.5, "Tom")], [(4.0, 6.0)]
    text = S.write_labels(turns, unclear)
    assert text == "1.000\t2.500\tMum\n2.000\t3.500\tTom\n4.000\t6.000\t?\n"
    assert S.read_labels(text) == (turns, unclear)


def test_labels_skip_spectral_lines_and_points_and_name_a_bad_line():
    text = "1.0\t2.5\tMum\n\\\t200.0\t3000.0\n3.0\t3.0\tnote\n4\t6\t?shouting\n\n"
    assert S.read_labels(text) == ([T(1.0, 2.5, "Mum")], [(4.0, 6.0)])
    with pytest.raises(ValueError, match="line 1: a turn needs a name"):
        S.read_labels("1\t2\t\n")
    with pytest.raises(ValueError, match="line 2: start and end must be seconds"):
        S.read_labels("1\t2\ta\nx\ty\tz\n")
    with pytest.raises(ValueError, match="line 1: a label is"):
        S.read_labels("1.0\n")


def test_the_same_turns_under_other_names_agree_fully():
    ref = [T(0, 2, "Mum"), T(2, 5, "Tom"), T(4, 6, "Mum")]
    hyp = [T(t.start, t.end, {"Mum": "S2", "Tom": "S1"}[t.speaker]) for t in ref]
    a = S.compare(ref, hyp)
    assert (a.der, a.mapping, a.ref_s) == (0.0, {"Mum": "S2", "Tom": "S1"}, 7.0)


def test_missed_false_and_confused_speech_are_counted_apart():
    ref = [T(0, 10, "a"), T(10, 20, "b")]
    hyp = [T(0, 8, "x"), T(10, 15, "y"), T(15, 20, "x"), T(25, 27, "x")]
    a = S.compare(ref, hyp)
    assert a.mapping == {"a": "x", "b": "y"}
    assert (a.miss_s, a.false_alarm_s, a.confusion_s) == (2.0, 2.0, 5.0)
    assert a.der == pytest.approx(9 / 20)
    assert a.miss + a.false_alarm + a.confusion == pytest.approx(a.der)


def test_overlap_is_scored_per_speaker_and_unclear_stretches_are_left_out():
    ref = [T(0, 4, "a"), T(2, 6, "b")]
    hyp = [T(0, 6, "x")]  # one voice where two overlap: the second speaker missed in the overlap
    a = S.compare(ref, hyp)
    assert (a.ref_s, a.miss_s, a.confusion_s) == (8.0, 2.0, 2.0)
    assert S.compare(ref, hyp, ignore=[(2, 6)]).der == 0.0


def test_nothing_to_compare_and_nothing_found():
    assert S.compare([], []).der == 0.0
    a = S.compare([T(0, 1, "a")], [])
    assert (a.der, a.mapping) == (1.0, {})
    assert S.compare([], [T(0, 1, "x")]).der == float("inf")


def test_the_mapping_is_the_best_pairing_not_the_greedy_one():
    # a and x agree longest (5 s), but pairing them leaves b with nobody; a-y and b-x agree for 8 s together
    ref = [T(0, 9, "a"), T(10, 14, "b")]
    hyp = [T(0, 5, "x"), T(5, 9, "y"), T(10, 14, "x")]
    a = S.compare(ref, hyp)
    assert a.mapping == {"a": "y", "b": "x"}
    assert a.confusion_s == 5.0
