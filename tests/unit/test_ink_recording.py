import pytest

from strata_python.ink_recording import MAX_SAMPLES, InkRecording, replay


def _recording(*events: dict[str, object]) -> dict[str, object]:
    return {
        "format": "strata.ink",
        "version": 1,
        "sheet": {"width": 1000, "height": 700},
        "device": {"dpr": 2, "unitsPerPx": 1.5},
        "startedAt": 1,
        "events": [{"seq": i, "t": i, **e} for i, e in enumerate(events, 1)],
    }


def _stroke(end: str = "up", tool: str = "draw", samples: int = 2) -> dict[str, object]:
    return {
        "type": "stroke",
        "pointer": "pen",
        "tool": tool,
        "ink": "#000000",
        "width": 8,
        "end": end,
        "samples": [[i, 0, i, 0.5, None, None] for i in range(samples)],
    }


def _ink(*events: dict[str, object]) -> list[int]:
    return [c.seq for c in replay(InkRecording.model_validate(_recording(*events)))]


def test_replay_follows_undo_redo_erase_and_clear() -> None:
    a, b = _stroke(), _stroke()
    assert _ink(a, b, _stroke("cancel"), _stroke(tool="erase")) == [1, 2]
    erase = {"type": "erase", "targets": [1, 1, 99]}
    assert _ink(a, b, erase) == [2]
    assert _ink(a, b, erase, {"type": "undo"}) == [1, 2]
    assert _ink(a, b, erase, {"type": "undo"}, {"type": "redo"}) == [2]
    clear = {"type": "clear"}
    assert _ink(a, b, clear) == []
    assert _ink(a, b, clear, {"type": "undo"}) == [1, 2]
    # A fill and a stamp are actions too, so undo takes them back before any line.
    assert _ink(a, {"type": "fill", "object": "x", "ink": "red"}, {"type": "undo"}) == [1]
    assert _ink(a, {"type": "stamp", "kind": "dot", "place": [1, 2]}, {"type": "undo"}, {"type": "undo"}) == []
    assert _ink({"type": "undo"}, {"type": "redo"}, a) == [3]


def test_a_broken_or_huge_recording_is_refused() -> None:
    with pytest.raises(ValueError, match="too many samples"):
        InkRecording.model_validate(
            _recording(_stroke(samples=MAX_SAMPLES // 2 + 1), _stroke(samples=MAX_SAMPLES // 2 + 1))
        )
    bad = _stroke()
    bad["samples"] = [[0, 0, 0, 2.0, None, None]]
    with pytest.raises(ValueError, match="less than or equal to 1"):
        InkRecording.model_validate(_recording(bad))
