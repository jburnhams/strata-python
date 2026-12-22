"""A judged response as parts (a line, a box, a figure), each right or wrong with its reason."""

from __future__ import annotations

from collections.abc import Sequence

from strata_python.exercises import Verdict

__all__ = ["Part", "verdict"]

Part = tuple[str, str | None]  # (the id of what was judged, why it is wrong or None)


def verdict(parts: Sequence[Part]) -> Verdict:
    """A blank sheet is `empty`; a blank part beside done ones is named after what is wrong with those."""
    failed = [r for _, r in parts if r is not None]
    if not parts:
        return Verdict(False, 0.0, "invalid_value")
    if not failed:
        return Verdict(True, 1.0)
    reason = next((r for r in failed if r != "empty"), "empty" if len(failed) == len(parts) else "incomplete")
    return Verdict(False, (len(parts) - len(failed)) / len(parts), reason)
