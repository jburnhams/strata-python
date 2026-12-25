"""Which of a model's clips plays for each thing a game animates, and what to do when it has none.

A game with frame animation names its frames (`stand01`, `run1`, `death204`): the stem says what is happening. Each
run of one stem is filled from the model's clip for that action, sampled evenly. A model with no such clip (or no rig at
all) is moved as one solid piece instead, so it can still be hurt, attack and fall over."""

# numpy types several functions as partly unknown; every array here is annotated instead.
# pyright: reportUnknownMemberType=false

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from strata_python.model3d.gltf import Floats, Glb, ModelError, Surface

CROUCH = 0.65  # how much of its height a crouched model keeps when no clip shows it
LOOPS = frozenset({"idle", "walk", "run"})
ACTIONS = ("idle", "walk", "run", "attack", "pain", "death", "jump", "crouch")
# Words a clip's name may hold for each action, best first. Authors name clips as they like ("Armature|Trex_Run",
# "Idle_HitReact_Left", "Gallop"), so this matches the last part of the name, whole, then its start, then anywhere.
WORDS: Mapping[str, tuple[str, ...]] = {
    "idle": ("idle", "stand", "swimming_normal"),
    "walk": ("walk", "swimming_normal"),
    "run": ("run", "gallop", "swimming_fast", "walk"),
    "attack": ("attack", "shoot", "punch", "bite"),
    "pain": ("idle_hitreact", "hitreact", "hit", "pain", "damage"),
    "death": ("death", "die"),
    "jump": ("jump",),
    "crouch": ("crouch", "duck"),
}
STEMS = (
    ("walk", "walk"),
    ("run", "run"),
    ("att", "attack"),
    ("shoot", "attack"),
    ("fire", "attack"),
    ("melee", "attack"),
    ("pain", "pain"),
    ("death", "death"),
    ("die", "death"),
    ("jump", "jump"),
    ("duck", "crouch"),
    ("crouch", "crouch"),
)


@dataclass(frozen=True)
class Group:
    """A run of frames for one action: named `stem` then a number from 1."""

    stem: str
    count: int

    @property
    def crouched(self) -> bool:
        """A player's crouched run of frames (`crwalk`, `crstnd`); "crouch" itself is an action's full name."""
        return self.stem.startswith("cr") and not self.stem.startswith("crouch")

    @property
    def action(self) -> str:
        word = self.stem.removeprefix("cr") if self.crouched else self.stem
        if word.startswith(("stnd", "stand")):
            return "idle"
        return next((action for start, action in STEMS if word.startswith(start)), "idle")

    def names(self) -> list[str]:
        width = 2 if self.count > 9 or self.stem[-1:].isdigit() else 1
        return [f"{self.stem}{i + 1:0{width}}" for i in range(self.count)]


def groups_of(frame_names: tuple[str, ...]) -> list[tuple[Group, list[str]]]:
    """An existing model's frames as runs of one stem, keeping its own names."""
    out: list[tuple[str, list[str]]] = []
    for name in frame_names:
        match = re.fullmatch(r"(.*?)_?(\d{1,2})", name)
        stem = match.group(1) if match and match.group(1) else name
        if out and out[-1][0] == stem:
            out[-1][1].append(name)
        else:
            out.append((stem, [name]))
    return [(Group(stem, len(names)), names) for stem, names in out]


def clip_for(action: str, clips: list[str], chosen: Mapping[str, str]) -> int | None:
    """The clip that shows an action: the one the caller chose, else by name, else none."""
    if action in chosen:
        if chosen[action] not in clips:
            have = ", ".join(clips) or "none"
            raise ValueError(f"The model has no clip {chosen[action]!r} (it has: {have}).")
        return clips.index(chosen[action])
    short = [c.split("|")[-1].lower() for c in clips]
    for word in WORDS[action]:
        # A dinosaur's clips are "Trex_Run": the word after the animal's name is tried too.
        tails = [s.split("_", 1)[-1] for s in short]
        for match in (
            [i for i, s in enumerate(short) if s == word],
            [i for i, s in enumerate(short) if s.startswith(word)],
            [i for i, s in enumerate(tails) if s == word],
            [i for i, s in enumerate(short) if word in s],
        ):
            if match:
                return match[0]
    return None


def points_of(surfaces: list[Surface]) -> Floats:
    return np.concatenate([s.points for s in surfaces])


def _fallen(points: Floats, t: float, floor: float) -> Floats:
    """Tipped over backwards by `t` of a quarter turn about its feet, and kept on the floor."""
    angle = -t * math.pi / 2
    y, z = points[:, 1] - floor, points[:, 2]
    out = points.copy()
    out[:, 1] = y * math.cos(angle) - z * math.sin(angle)
    out[:, 2] = y * math.sin(angle) + z * math.cos(angle)
    out[:, 1] += floor - min(float(out[:, 1].min()), 0.0)
    return out


def _solid(action: str, points: Floats, t: float) -> Floats:
    """The resting model moved as one piece, `t` (0 to 1) through an action it has no clip for. Y is up, +Z forward."""
    floor = float(points[:, 1].min())
    tall = float(points[:, 1].max()) - floor
    out = points.copy()
    swing = math.sin(math.pi * t)
    if action == "death":
        return _fallen(points, t, floor)
    if action == "pain":
        return _fallen(points, 0.2 * swing, floor)
    if action in ("walk", "run"):
        out[:, 1] += tall * (0.03 if action == "walk" else 0.07) * abs(math.sin(2 * math.pi * t))
    elif action == "attack":
        out[:, 2] += tall * 0.2 * swing
    elif action == "jump":
        out[:, 1] += tall * 0.3 * swing
    elif action == "crouch":
        out[:, 1] = floor + (out[:, 1] - floor) * CROUCH
    elif action == "idle":
        out[:, 1] = floor + (out[:, 1] - floor) * (1 + 0.01 * math.sin(2 * math.pi * t))
    return out


def pose(
    model: Glb, groups: list[Group], chosen: Mapping[str, str], drawn: NDArray[np.int64] | None = None
) -> tuple[list[Floats], dict[str, str]]:
    """Every frame's points (in `model.surfaces` order), and which clip filled each action ("" where none did). With
    `drawn`, only those points, so one that no triangle uses cannot set how far a stand-in moves the model."""
    unknown = sorted(set(chosen) - set(ACTIONS))
    if unknown:
        raise ValueError(f"There is no action {unknown[0]!r}; the actions are {', '.join(ACTIONS)}.")
    clips = model.clips
    names = [name for name, _ in clips]
    idle = clip_for("idle", names, chosen)
    keep = slice(None) if drawn is None else drawn
    rest = points_of(model.surfaces if idle is None else model.posed(idle, 0.0))[keep]
    used: dict[str, str] = {}
    frames: list[Floats] = []
    for group in groups:
        action = group.action
        ducking = clip_for("crouch", names, chosen) if group.crouched and action == "idle" else None
        if ducking is not None:  # standing still while crouched is what a crouch clip shows
            action = "crouch"
        clip = clip_for(action, names, chosen)
        used[action] = names[clip] if clip is not None else ""
        for i in range(group.count):
            # A loop's last frame leads back to its first; anything else ends on its last moment.
            t = i / group.count if action in LOOPS else i / max(group.count - 1, 1)
            points = _solid(action, rest, t) if clip is None else points_of(model.posed(clip, t * clips[clip][1]))[keep]
            if group.crouched and ducking is None:
                floor = float(rest[:, 1].min())
                points = points.copy()
                points[:, 1] = floor + (points[:, 1] - floor) * CROUCH
            frames.append(points)
    if not frames:
        raise ModelError("There are no frames to make.")
    return frames, used
