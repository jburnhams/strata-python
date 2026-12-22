"""The raw record of how something was drawn: the `strata.ink` format, read and replayed.

strata-react's `createInkRecorder` writes it (`src/lib/ink-recording.ts`: change both together). It keeps what the
device said (every sample with pressure and tilt, cancelled contacts, undo, redo, rubbing out) so attempts can be
replayed, scored or learnt from again later; marking a worksheet stays with `pen_canvas` and its event log.

    recording = InkRecording.model_validate(payload)  # bounded: raises for a hostile or broken one
    for contact in replay(recording): ...              # what is ink on the sheet at the end

Unknown keys are ignored, so a newer recorder's extra fields do not make an attempt unreadable.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["MAX_EVENTS", "MAX_SAMPLES", "Contact", "Device", "InkRecording", "Sheet", "replay"]

MAX_EVENTS = 5000
MAX_SAMPLES = 200_000  # about a quarter of an hour of a 240 Hz pen held down


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True, allow_inf_nan=False)


# x, y in sheet units; ms since the contact began; pressure 0 to 1 and tilt in degrees, None where the device has none.
Sample = tuple[
    float,
    float,
    Annotated[float, Field(ge=0)],
    Annotated[float, Field(ge=0, le=1)] | None,
    Annotated[float, Field(ge=-90, le=90)] | None,
    Annotated[float, Field(ge=-90, le=90)] | None,
]


class Sheet(_Model):
    width: float = Field(gt=0)
    height: float = Field(gt=0)


class Device(_Model):
    dpr: float = Field(gt=0)
    units_per_px: float = Field(alias="unitsPerPx", gt=0)


class _Event(_Model):
    seq: int = Field(ge=0)
    t: float = Field(ge=0)  # ms since the recording began, when the event was added (a contact: when it ended)


class Contact(_Event):
    """One touch of the sheet; `cancel` (a palm, a lost pointer) is not ink."""

    type: Literal["stroke"]
    pointer: Literal["pen", "touch", "mouse"]
    tool: Literal["draw", "erase"]
    ink: str = Field(max_length=64)
    width: float = Field(gt=0, le=1000)
    end: Literal["up", "cancel"]
    samples: list[Sample] = Field(min_length=1, max_length=MAX_SAMPLES)


class Step(_Event):
    type: Literal["undo", "redo", "clear"]


class Erase(_Event):
    type: Literal["erase"]
    targets: list[int] = Field(max_length=MAX_EVENTS)


class Fill(_Event):
    type: Literal["fill"]
    object: str = Field(max_length=64)
    ink: str = Field(max_length=64)


class Stamp(_Event):
    type: Literal["stamp"]
    kind: str = Field(max_length=64)
    place: tuple[float, float]


Event = Annotated[Contact | Step | Erase | Fill | Stamp, Field(discriminator="type")]


class InkRecording(_Model):
    format: Literal["strata.ink"]
    version: Literal[1]
    sheet: Sheet
    device: Device
    started_at: float = Field(alias="startedAt", ge=0)  # epoch ms
    events: list[Event] = Field(max_length=MAX_EVENTS)

    @model_validator(mode="after")
    def _bounded(self) -> InkRecording:
        if sum(len(e.samples) for e in self.events if isinstance(e, Contact)) > MAX_SAMPLES:
            raise ValueError("the recording has too many samples")
        return self


def replay(recording: InkRecording) -> list[Contact]:
    """The contacts that are ink on the sheet at the end, oldest first: undone, rubbed out, cleared and cancelled
    ones left out."""
    live: dict[int, Contact] = {}
    # Each action as what it added and what it took away, so undo and redo are its reverse and itself.
    done: list[tuple[list[Contact], list[Contact]]] = []
    undone: list[tuple[list[Contact], list[Contact]]] = []

    def apply(add: list[Contact], remove: list[Contact]) -> None:
        for gone in remove:
            live.pop(gone.seq, None)
        for new in add:
            live[new.seq] = new

    for event in recording.events:
        if isinstance(event, Step) and event.type == "undo":
            if done:
                add, remove = done.pop()
                apply(remove, add)
                undone.append((add, remove))
            continue
        if isinstance(event, Step) and event.type == "redo":
            if undone:
                change = undone.pop()
                apply(*change)
                done.append(change)
            continue
        change: tuple[list[Contact], list[Contact]] = ([], [])
        if isinstance(event, Contact):
            if event.tool != "draw" or event.end != "up":
                continue
            change = ([event], [])
        elif isinstance(event, Erase):
            change = ([], [live[seq] for seq in dict.fromkeys(event.targets) if seq in live])
        elif isinstance(event, Step):  # clear
            change = ([], list(live.values()))
        apply(*change)
        done.append(change)
        undone.clear()
    return sorted(live.values(), key=lambda c: c.seq)
