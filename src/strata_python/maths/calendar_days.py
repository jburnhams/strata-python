"""`strata.maths.calendar_days@1`: weekdays, months, seasons, dates and simple calendar sums (MEP calendar-days spec).

Every answer is worked out from a date stated in the params with `datetime` and `calendar`; the device clock is never
read, so the same params give the same answer on any day. `today="device"` is the one question about the pupil's own
day: the app calls `resolve_today` once, when it is first shown, and stores the frozen params with the attempt. Weeks start on Monday; seasons are the UK meteorological ones.
Open questions (birth month, favourite) answer "answered", never wrong, and `redact` removes what was said from a
record before it is stored."""

from __future__ import annotations

import calendar
import datetime as dt
import random
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._common import format_text, is_strict_int
from strata_python.templates.model import (
    BuiltRound,
    EmptyModel,
    SampleResponses,
    Step,
    TrapResponse,
    VerificationContext,
    Wording,
)
from strata_python.templates.pool import PooledParams, drawn

__all__ = [
    "MONTHS",
    "SEASONS",
    "WEEKDAYS",
    "CalendarDaysGenerator",
    "CalendarDaysGeneratorParams",
    "CalendarDaysParams",
    "check_calendar",
    "expected_answer",
    "month_span",
    "redact",
    "resolve_today",
    "season_of",
]

WEEKDAYS: tuple[str, ...] = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS: tuple[str, ...] = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)  # fmt: skip
SEASONS: dict[str, tuple[int, ...]] = {
    "winter": (12, 1, 2),
    "spring": (3, 4, 5),
    "summer": (6, 7, 8),
    "autumn": (9, 10, 11),
}

Op = Literal[
    "weekday_nth", "relative", "read_date", "month_facts", "own_month", "span", "season_of", "month_ordinal",
    "group_by_length", "numeric_date", "convert", "order", "days_left", "weekday_of", "weekday_count", "today",
]  # fmt: skip
Weekday = Literal["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
Show = Literal["none", "week_strip", "month", "year", "month_strip", "wheel"]
_OPEN_OPS = frozenset({"own_month"})


class CalendarDaysParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Op
    today: dt.date | Literal["device"] | None = None
    device_date: dt.date | None = None  # what `today="device"` resolved to; set by `resolve_today`
    weekday: Weekday | None = None
    year: int | None = Field(default=None, ge=2000, le=2099)
    date: dt.date | None = None
    end: dt.date | None = None
    offset: int | None = Field(default=None, ge=-7, le=7)
    n: int | None = Field(default=None, ge=1, le=1200)
    week_start: Literal["monday"] = "monday"
    show: Show = "none"
    open: bool = False
    # What an op asks, where one op covers several questions. See `_validate_op`.
    ask: Literal["days_in_february", "starting_with", "name", "number", "days_between", "months", "weekend"] | None = (
        None
    )
    letter: str | None = Field(default=None, pattern=r"^[A-Z]$")
    unit: Literal["months", "years"] | None = None
    items: tuple[str, ...] | None = Field(default=None, min_length=2, max_length=12)
    own: Literal["birth_month", "favourite", "school_term", "christmas"] | None = None

    @model_validator(mode="after")
    def _validate_op(self) -> CalendarDaysParams:
        if self.today == "device":
            if self.op not in ("relative", "today"):
                raise ValueError("today='device' is only for relative and today.")
            if self.offset is not None and not -2 <= self.offset <= 2:
                raise ValueError("an offset from the device's day is -2 to 2.")
        elif self.device_date is not None:
            raise ValueError("device_date goes with today='device'.")
        for name, value in (("today", self.day_today), ("date", self.date), ("end", self.end)):
            if value is not None and not 2000 <= value.year <= 2099:
                raise ValueError(f"{name} must be between 2000 and 2099.")
        if self.date and self.end and self.end < self.date:
            raise ValueError("end must not be before date.")
        need: dict[str, tuple[str, ...]] = {
            "weekday_nth": () if self.ask == "weekend" else ("n",),
            "relative": ("today", "offset"),
            "read_date": ("date",),
            "month_facts": ("ask",),
            "own_month": ("own",),
            "span": ("date", "end"),
            "month_ordinal": ("n",),
            "numeric_date": ("date",),
            "convert": ("n", "unit"),
            "order": ("items",),
            "days_left": ("today", "end"),
            "weekday_of": ("date",),
            "weekday_count": ("year", "n", "weekday"),
            "today": ("today",),
        }
        missing = [f for f in need.get(self.op, ()) if getattr(self, f) is None]
        if missing:
            raise ValueError(f"{self.op} needs {', '.join(missing)}.")
        if self.op == "read_date" and self.show in ("none", "wheel"):
            raise ValueError("read_date needs a calendar to read.")
        if self.op == "weekday_of" and self.show in ("none", "wheel"):
            raise ValueError("weekday_of needs a calendar to read.")
        if self.op == "weekday_count" and self.show not in ("none", "year"):
            raise ValueError("weekday_count shows the year.")
        shown = {"weekday_of": self.date, "read_date": self.date, "today": self.day_today}.get(self.op)
        if self.year is not None and shown is not None and self.year != shown.year:
            raise ValueError(f"{self.op} shows the calendar of its date: leave year out, or make it {shown.year}.")
        if self.offset == 0:
            raise ValueError("offset must not be zero.")
        if self.op == "weekday_nth" and self.ask != "weekend" and cast("int", self.n) > 7:
            raise ValueError("a weekday number is 1 to 7.")
        if self.op in ("month_ordinal", "season_of", "weekday_count") and self.n is not None and self.n > 12:
            raise ValueError("a month number is 1 to 12.")
        if self.op == "month_facts":
            if self.ask not in ("days_in_february", "starting_with"):
                raise ValueError("month_facts asks days_in_february or starting_with.")
            if self.ask == "starting_with" and (
                self.letter is None or not any(m.startswith(self.letter) for m in MONTHS)
            ):
                raise ValueError("starting_with needs a letter some month starts with.")
        if self.op == "span" and self.ask not in (None, "days_between", "months"):
            raise ValueError("span asks days_between or months.")
        if self.op == "month_ordinal" and self.ask not in (None, "name", "number"):
            raise ValueError("month_ordinal asks name or number.")
        if self.op == "convert" and self.unit == "months" and cast("int", self.n) % 12:
            raise ValueError("months to years needs a whole number of years.")
        if self.op == "days_left" and cast("dt.date", self.end) < cast("dt.date", self.day_today):
            raise ValueError("end must not be before today.")
        if self.op == "order":
            items = cast("tuple[str, ...]", self.items)
            names = WEEKDAYS if items[0] in WEEKDAYS else MONTHS
            if len(set(items)) != len(items) or any(i not in names for i in items):
                raise ValueError("order needs distinct weekday names or distinct month names.")
        if self.open and self.op in ("order", "today"):
            raise ValueError("an order question has a right answer, so it is not open.")
        if self.own == "christmas" and self.op == "own_month" and self.open:
            raise ValueError("Christmas is December, not an open question.")
        return self

    @property
    def day_today(self) -> dt.date | None:
        """The day the question calls today: the authored one, or the device's once resolved."""
        return self.device_date if self.today == "device" else self.today

    @property
    def unresolved(self) -> bool:
        return self.today == "device" and self.device_date is None

    @property
    def is_open(self) -> bool:
        return self.open or (self.op in _OPEN_OPS and self.own != "christmas")


def season_of(month: int) -> str:
    """The UK meteorological season of a month number."""
    return next(name for name, months in SEASONS.items() if month in months)


def month_span(start: dt.date, end: dt.date) -> int:
    """Whole months from `start` to `end`: "to 1st June" from 1 January is 5; "beginning September to end December" 4."""
    # A month's last day completes it, so count from there to the next 1st.
    if end.day == calendar.monthrange(end.year, end.month)[1]:
        end += dt.timedelta(days=1)
    diff = (end.year - start.year) * 12 + end.month - start.month
    return max(diff - (end.day < start.day), 0)


def resolve_today(p: CalendarDaysParams, today: dt.date) -> CalendarDaysParams:
    """Freeze the device's local date into a `today="device"` question. A question already resolved keeps its date, so
    one left open over midnight does not move. Raises for a date outside 2000..2099: do not offer the part then."""
    if not p.unresolved:
        return p
    return CalendarDaysParams.model_validate({**p.model_dump(), "device_date": today})


def _lengths(year: int | None) -> dict[int, int]:
    return {m: calendar.monthrange(year or 2018, m)[1] for m in range(1, 13)}


def _shown_year(p: CalendarDaysParams) -> int | None:
    """The year the learner can see: the authored one, else the one on the calendar drawn. Without either, February
    may be 28 or 29 days."""
    if p.year is not None:
        return p.year
    calendar_json = _calendar_json(p)
    return None if calendar_json is None else cast("int", calendar_json["year"])


def _date_json(day: dt.date) -> dict[str, int]:
    return {"day": day.day, "month": day.month, "year": day.year}


def expected_answer(p: CalendarDaysParams) -> Any:
    """The keyed answer in the spec's response shape; None for an open question."""
    if p.is_open or p.unresolved:
        return None
    match p.op:
        case "weekday_nth":
            if p.ask == "weekend":
                return ["Saturday", "Sunday"]
            return WEEKDAYS[cast("int", p.n) - 1]
        case "relative":
            day = cast("dt.date", p.day_today) + dt.timedelta(days=cast("int", p.offset))
            return WEEKDAYS[day.weekday()]
        case "weekday_of":
            return WEEKDAYS[cast("dt.date", p.date).weekday()]
        case "weekday_count":
            # Not `calendar.monthcalendar`, whose first column follows a process-wide setting.
            monday_first = calendar.Calendar(firstweekday=calendar.MONDAY)
            weeks = monday_first.monthdayscalendar(cast("int", p.year), cast("int", p.n))
            column = WEEKDAYS.index(cast("str", p.weekday))
            return sum(1 for week in weeks if week[column])
        case "read_date" | "today":
            day = cast("dt.date", p.date if p.op == "read_date" else p.day_today)
            return {"date": _date_json(day), "weekday": WEEKDAYS[day.weekday()]}
        case "month_facts":
            if p.ask == "days_in_february":
                return _lengths(_shown_year(p))[2]
            return [i + 1 for i, m in enumerate(MONTHS) if m.startswith(cast("str", p.letter))]
        case "own_month":
            return MONTHS[11]
        case "span":
            start, end = cast("dt.date", p.date), cast("dt.date", p.end)
            return month_span(start, end) if p.ask == "months" else max((end - start).days - 1, 0)
        case "season_of":
            return season_of(p.n) if p.n is not None else {s: list(m) for s, m in SEASONS.items()}
        case "month_ordinal":
            return p.n if p.ask == "number" else MONTHS[cast("int", p.n) - 1]
        case "group_by_length":
            lengths = _lengths(_shown_year(p))
            return {
                "31": [m for m, d in lengths.items() if d == 31],
                "30": [m for m, d in lengths.items() if d == 30],
                "shortest": {"days": lengths[2], "months": [2]},
            }
        case "numeric_date":
            return _date_json(cast("dt.date", p.date))
        case "convert":
            n = cast("int", p.n)
            return n * 12 if p.unit == "years" else n // 12
        case "order":
            items = cast("tuple[str, ...]", p.items)
            names = WEEKDAYS if items[0] in WEEKDAYS else MONTHS
            return sorted(items, key=names.index)
        case "days_left":
            return (cast("dt.date", p.end) - cast("dt.date", p.day_today)).days


def _name(value: object, names: Sequence[str]) -> str | None:
    if not isinstance(value, str) or len(value) > 20:
        return None
    folded = value.strip().casefold()
    return next((n for n in names if n.casefold() == folded), None)


def _int_in(value: object, low: int, high: int) -> int | None:
    return value if is_strict_int(value) and low <= value <= high else None


def _date_of(value: object) -> dict[str, int] | None:
    if not isinstance(value, Mapping):
        return None
    m = cast("Mapping[str, object]", value)
    parts = (_int_in(m.get("day"), 1, 31), _int_in(m.get("month"), 1, 12), _int_in(m.get("year"), 1900, 2100))
    if any(v is None for v in parts):
        return None
    return {"day": cast("int", parts[0]), "month": cast("int", parts[1]), "year": cast("int", parts[2])}


def _month_set(value: object) -> set[int] | None:
    """A set of month numbers; repeats are refused, since a month is picked once."""
    if not isinstance(value, list):
        return None
    items = cast("list[object]", value)
    if len(items) > 12 or any(_int_in(i, 1, 12) is None for i in items):
        return None
    found = set(cast("list[int]", items))
    return found if len(found) == len(items) else None


def _open_ok(p: CalendarDaysParams, value: object) -> bool:
    if p.op == "order":
        return False
    if _name(value, MONTHS) is not None or _int_in(value, 1, 12) is not None:
        return True
    return _name(value, WEEKDAYS) is not None


_WRONG = "wrong_value"


def _judge(p: CalendarDaysParams, value: object) -> Verdict:
    want = expected_answer(p)
    bad = Verdict(False, 0.0, "invalid_value")
    right = Verdict(True, 1.0)
    match p.op:
        case "weekday_nth" if p.ask == "weekend":
            if not isinstance(value, list) or len(cast("list[object]", value)) > 7:
                return bad
            days = [_name(v, WEEKDAYS) for v in cast("list[object]", value)]
            if any(d is None for d in days) or len(set(days)) != len(days):
                return bad
            chosen, weekend = set(days), set(cast("list[str]", want))
            if chosen == weekend:
                return right
            score = len(chosen & weekend) / len(chosen | weekend)
            return Verdict(False, score, "missing" if chosen < weekend else "extra" if chosen > weekend else _WRONG)
        case "weekday_nth" | "relative" | "weekday_of":
            got = _name(value, WEEKDAYS)
            if got is None:
                return bad
            if got == want:
                return right
            here = WEEKDAYS.index(got)
            if p.op == "relative":
                back = cast("dt.date", p.day_today) - dt.timedelta(days=cast("int", p.offset))
                if here == back.weekday():
                    return Verdict(False, 0.0, "wrong_direction")
            elif p.op == "weekday_nth" and here == (WEEKDAYS.index(want) - 1) % 7:
                # Counting a week that starts on Sunday.
                return Verdict(False, 0.0, "sunday_first")
            if abs(here - WEEKDAYS.index(want)) in (1, 6):
                return Verdict(False, 0.0, "off_by_one")
            return Verdict(False, 0.0, _WRONG)
        case "weekday_count":
            count = _int_in(value, 0, 31)
            if count is None:
                return bad
            if count == want:
                return right
            return Verdict(False, 0.0, "off_by_one" if abs(count - want) == 1 else _WRONG)
        case "read_date" | "today":
            if not isinstance(value, Mapping):
                return bad
            m = cast("Mapping[str, object]", value)
            date = _date_of(m.get("date"))
            weekday = _name(m.get("weekday"), WEEKDAYS)
            if date is None or weekday is None:
                return bad
            date_ok = date == want["date"]
            day_ok = weekday == want["weekday"]
            if date_ok and day_ok:
                return right
            score = (date_ok + day_ok) / 2
            return Verdict(False, score, "wrong_weekday" if date_ok else "wrong_date" if day_ok else _WRONG)
        case "numeric_date":
            date = _date_of(value)
            if date is None:
                return bad
            if date == want:
                return right
            swapped = date["day"] == want["month"] and date["month"] == want["day"] and date["year"] == want["year"]
            return Verdict(False, 0.0, "day_month_swapped" if swapped else _WRONG)
        case "month_facts":
            if p.ask == "days_in_february":
                days = _int_in(value, 0, 366)
                if days is None:
                    return bad
                # With no year shown either February length is true.
                allowed = {want} if _shown_year(p) is not None else {28, 29}
                return right if days in allowed else Verdict(False, 0.0, _WRONG)
            return _judge_month_set(value, set(want))
        case "own_month":
            number = _int_in(value, 1, 12)
            got = _name(value, MONTHS) if number is None else MONTHS[number - 1]
            if got is None:
                return bad
            return right if got == want else Verdict(False, 0.0, _WRONG)
        case "span" | "days_left" | "convert":
            count = _int_in(value, 0, 100_000)
            if count is None:
                return bad
            if count == want:
                return right
            if p.op == "span" and p.ask != "months":
                if count == want + 2:
                    return Verdict(False, 0.0, "counted_ends")
                if count == want + 1:
                    return Verdict(False, 0.0, "counted_one_end")
            elif p.op == "convert" and count == cast("int", p.n):
                return Verdict(False, 0.0, "not_converted")
            elif abs(count - want) == 1:
                return Verdict(False, 0.0, "off_by_one")
            return Verdict(False, 0.0, _WRONG)
        case "season_of":
            if p.n is not None:
                season = _name(value, tuple(SEASONS))
                if season is None:
                    return bad
                if season == want:
                    return right
                # A neighbouring month is in the chosen season: a mistake at the edge of a season.
                near = {(p.n - 2) % 12 + 1, p.n % 12 + 1}
                edge = bool(near & set(SEASONS[season]))
                return Verdict(False, 0.0, "season_boundary" if edge else _WRONG)
            if not isinstance(value, Mapping):
                return bad
            got_map = cast("Mapping[str, object]", value)
            parsed = {s: _month_set(got_map.get(s, [])) for s in SEASONS}
            if any(v is None for v in parsed.values()) or set(got_map) - set(SEASONS):
                return bad
            placed = sum(len(cast("set[int]", parsed[s]) & set(SEASONS[s])) for s in SEASONS)
            if all(parsed[s] == set(SEASONS[s]) for s in SEASONS):
                return right
            return Verdict(False, placed / 12, "season_boundary" if placed >= 10 else _WRONG)
        case "month_ordinal":
            if p.ask == "number":
                number = _int_in(value, 1, 12)
                if number is None:
                    return bad
                return (
                    right
                    if number == want
                    else Verdict(False, 0.0, "off_by_one" if abs(number - want) == 1 else _WRONG)
                )
            month = _name(value, MONTHS)
            if month is None:
                return bad
            if month == want:
                return right
            near_one = abs(MONTHS.index(month) - MONTHS.index(want)) in (1, 11)
            return Verdict(False, 0.0, "off_by_one" if near_one else _WRONG)
        case "group_by_length":
            return _judge_lengths(p, value, want)
        case "order":
            if not isinstance(value, list) or len(cast("list[object]", value)) > 12:
                return bad
            names = WEEKDAYS if cast("tuple[str, ...]", p.items)[0] in WEEKDAYS else MONTHS
            parsed_names = [_name(v, names) for v in cast("list[object]", value)]
            if any(n is None for n in parsed_names):
                return bad
            if parsed_names == want:
                return right
            if len(parsed_names) != len(want):
                return Verdict(False, 0.0, "wrong_length")
            score = sum(a == b for a, b in zip(parsed_names, want, strict=False)) / len(want)
            return Verdict(False, score, "reversed" if parsed_names == want[::-1] else "wrong_order")


def _judge_month_set(value: object, want: set[int]) -> Verdict:
    got = _month_set(value)
    if got is None:
        return Verdict(False, 0.0, "invalid_value")
    if got == want:
        return Verdict(True, 1.0)
    score = len(got & want) / len(got | want)
    return Verdict(False, score, "missing" if got < want else "extra" if got > want else _WRONG)


def _judge_lengths(p: CalendarDaysParams, value: object, want: dict[str, Any]) -> Verdict:
    bad = Verdict(False, 0.0, "invalid_value")
    if not isinstance(value, Mapping):
        return bad
    m = cast("Mapping[str, object]", value)
    thirty_one, thirty = _month_set(m.get("31")), _month_set(m.get("30"))
    shortest = m.get("shortest")
    if thirty_one is None or thirty is None or not isinstance(shortest, Mapping):
        return bad
    s = cast("Mapping[str, object]", shortest)
    days, months = _int_in(s.get("days"), 1, 31), _month_set(s.get("months"))
    if days is None or months is None:
        return bad
    allowed = {want["shortest"]["days"]} if _shown_year(p) is not None else {28, 29}
    checks = [thirty_one == set(want["31"]), thirty == set(want["30"]), days in allowed and months == {2}]
    if all(checks):
        return Verdict(True, 1.0)
    return Verdict(False, sum(checks) / 3, _WRONG)


def check_calendar(p: CalendarDaysParams, response: Mapping[str, Any]) -> Verdict:
    """Judge `{"answer": X, "events": [...]}`. An open answer scores `answered`: it is neither right nor wrong."""
    value = response.get("answer")
    if p.unresolved:
        return Verdict(False, 0.0, "unscored")
    if p.is_open:
        if _open_ok(p, value):
            return Verdict(False, 0.0, "answered")
        return Verdict(False, 0.0, "invalid_value")
    return _judge(p, value)


def redact(p: CalendarDaysParams, response: Mapping[str, Any]) -> dict[str, Any]:
    """The response as it may be stored: an open (personal) answer and its events are dropped."""
    if not p.is_open:
        return dict(response)
    return {"answer": None, "answered": response.get("answer") is not None, "events": []}


# ---------------------------------------------------------------- wording and generation


_RELATIVE = {-2: "the day before yesterday", -1: "yesterday", 1: "tomorrow", 2: "the day after tomorrow"}


def _relative_phrase(offset: int) -> str:
    named = _RELATIVE.get(offset)
    if named:
        return named
    return f"{abs(offset)} days {'ago' if offset < 0 else 'from now'}"


def _long_date(day: dt.date) -> str:
    return f"{day.day} {MONTHS[day.month - 1]}"


def _prompt_date(p: CalendarDaysParams, day: dt.date) -> str:
    """With no calendar on screen the year must be said: a span over February depends on it."""
    return f"{_long_date(day)} {day.year}" if p.show in ("none", "wheel") else _long_date(day)


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _prompt(p: CalendarDaysParams) -> str:
    match p.op:
        case "weekday_nth":
            if p.ask == "weekend":
                return "Which days are the weekend?"
            return f"Monday is day 1 of the week. What is day {p.n}?"
        case "relative":
            offset = cast("int", p.offset)
            verb = "was" if offset < 0 else "will it be"
            asked = f"What day {verb} {_relative_phrase(offset)}?"
            # Naming the device's day would give part of the printed question away.
            if p.today == "device":
                return asked
            return f"Today is {WEEKDAYS[cast('dt.date', p.today).weekday()]}. {asked}"
        case "today":
            return "What is the date today, and what day of the week is it?"
        case "weekday_of":
            return f"What day of the week is {_prompt_date(p, cast('dt.date', p.date))}?"
        case "weekday_count":
            return f"How many {p.weekday}s are there in {MONTHS[cast('int', p.n) - 1]} {p.year}?"
        case "read_date":
            return "Which date is marked on the calendar, and what day of the week is it?"
        case "month_facts":
            if p.ask == "days_in_february":
                when = f" in {p.year}" if p.year else ""
                return f"How many days are in February{when}?"
            return f"Which months start with the letter {p.letter}?"
        case "own_month":
            return {
                "birth_month": "Which month is your birthday in?",
                "favourite": "Which is your favourite month?",
                "school_term": "Which month does your school term start in?",
                "christmas": "Which month is Christmas in?",
            }[cast("str", p.own)]
        case "span":
            start, end = _prompt_date(p, cast("dt.date", p.date)), _prompt_date(p, cast("dt.date", p.end))
            if p.ask == "months":
                return f"How many whole months are there from {start} to {end}?"
            return f"How many days are between {start} and {end}? Do not count those two."
        case "season_of":
            if p.n is not None:
                return f"Which season is {MONTHS[p.n - 1]} in?"
            return "Put each month into its season."
        case "month_ordinal":
            if p.ask == "number":
                return f"Which number month is {MONTHS[cast('int', p.n) - 1]}?"
            return f"What is the {_ordinal(cast('int', p.n))} month of the year?"
        case "group_by_length":
            when = f"In {p.year}, which" if p.year is not None and p.show in ("none", "wheel") else "Which"
            return f"{when} months have 31 days, which have 30, and which is the shortest?"
        case "numeric_date":
            day = cast("dt.date", p.date)
            return f"Write {_long_date(day)} {day.year} in numbers: day, month, year."
        case "convert":
            if p.unit == "years":
                return f"How many months are in {p.n} year{'s' if cast('int', p.n) != 1 else ''}?"
            return f"How many years is {p.n} months?"
        case "order":
            return "Put these in order."
        case "days_left":
            today, end = _prompt_date(p, cast("dt.date", p.day_today)), _prompt_date(p, cast("dt.date", p.end))
            return f"Today is {today}. How many days until {end}?"


def _calendar_json(p: CalendarDaysParams) -> dict[str, Any] | None:
    view = {"none": None, "wheel": None}.get(p.show, p.show)
    if p.op == "weekday_count":
        view = "year"  # the calendar is always there to count on
    if view is None:
        return None
    if p.op == "days_left":
        marks = [cast("dt.date", p.day_today), cast("dt.date", p.end)]
    elif p.op in ("weekday_of", "weekday_count", "today") or p.today == "device":
        marks = []  # the day asked about is never marked
    else:
        marks = [d for d in (p.date, p.end) if d is not None] or ([p.day_today] if p.day_today else [])
    asked = p.date or p.day_today
    year = p.year or (marks[0].year if marks else asked.year if asked else 2018)
    out: dict[str, Any] = {"view": view, "year": year, "marks": [d.isoformat() for d in marks]}
    # With no mark there is nothing else to say which month to draw; the question names it or it is today's.
    if view == "month" and p.op in ("weekday_of", "today") and asked:
        out["month"] = asked.month
    if p.op == "days_left":
        out["start"] = (p.date or cast("dt.date", p.day_today)).isoformat()
        out["weeks"] = 3
    return out


def _stimulus(p: CalendarDaysParams, prompt: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "kind": "calendar_days",
        "op": p.op,
        "prompt": prompt,
        "instruction": prompt,
        "open": p.is_open,
        "calendar": _calendar_json(p),
        "ask": p.ask if p.op != "season_of" else "all" if p.n is None else "season",
        "unit": p.unit,
    }
    if p.show == "wheel" and isinstance(p.today, dt.date):
        out["wheel"] = {"highlight": WEEKDAYS[p.today.weekday()]}
    elif p.show == "wheel":
        out["wheel"] = {"highlight": None}
    if p.unresolved:
        out["needs_today"] = True
    if p.items is not None:
        out["items"] = list(p.items)
    walk = _walk(p)
    if walk is not None:
        out["walk"] = walk
    return out


def _round(unit: str, start: int, by: int) -> dict[str, Any]:
    return {"unit": unit, "from": start, "by": by}


def _walk(p: CalendarDaysParams) -> dict[str, Any] | None:
    """What the feedback steps through, from what the question itself states: round the wheel from a start, or over
    the days after one date. A marked date (read_date) is walked by the board from the mark."""
    if p.today == "device":
        return None  # a walk from today would say what today is
    match p.op:
        case "relative":
            return _round("day", cast("dt.date", p.today).weekday(), cast("int", p.offset))
        case "weekday_nth":
            return _round("day", 0, 6 if p.ask == "weekend" else cast("int", p.n) - 1)
        case "month_ordinal":
            return _round("month", 0, cast("int", p.n) - 1)
        case "season_of":
            return _round("month", 0, 11 if p.n is None else p.n - 1)
        case "month_facts" | "group_by_length" | "convert":
            return _round("month", 0, 11)
        case "numeric_date":
            return _round("month", 0, cast("dt.date", p.date).month - 1)
        case "order":
            days = cast("tuple[str, ...]", p.items)[0] in WEEKDAYS
            return _round("day" if days else "month", 0, 6 if days else 11)
        case "span" if p.ask == "months":
            start = cast("dt.date", p.date)
            return _round("month", start.month - 1, month_span(start, cast("dt.date", p.end)))
        case "span" | "days_left":
            after = p.day_today if p.op == "days_left" else p.date
            return {
                "unit": "date",
                "after": cast("dt.date", after).isoformat(),
                "upto": cast("dt.date", p.end).isoformat(),
                "inclusive": p.op == "days_left",
            }
        case _:
            return None


def _with_days(day: dt.date, offset: int) -> dt.date:
    return day + dt.timedelta(days=offset)


def _random_params(rng: random.Random, op: Op | None) -> CalendarDaysParams:
    op = op or rng.choice(
        ("weekday_nth", "relative", "read_date", "month_facts", "span", "season_of", "month_ordinal",
         "group_by_length", "numeric_date", "convert", "order", "days_left", "weekday_of", "weekday_count")
    )  # fmt: skip
    year = rng.randint(2018, 2030)
    today = dt.date(year, 1, 1) + dt.timedelta(days=rng.randrange(365))
    month = rng.randint(1, 12)
    length = calendar.monthrange(year, month)[1]
    day = rng.randint(1, length - 9)
    start = dt.date(year, month, day)
    match op:
        case "weekday_of":
            return CalendarDaysParams(op=op, date=today, show="year")
        case "weekday_count":
            return CalendarDaysParams(op=op, year=year, n=month, weekday=cast("Weekday", rng.choice(WEEKDAYS)))
        case "today":
            return CalendarDaysParams(op=op, today="device")
        case "weekday_nth":
            if rng.random() < 0.2:
                return CalendarDaysParams(op=op, ask="weekend", show="week_strip")
            return CalendarDaysParams(op=op, n=rng.randint(1, 7), show="week_strip")
        case "relative":
            return CalendarDaysParams(op=op, today=today, offset=rng.choice((-2, -1, 1, 2)), show="wheel")
        case "read_date" | "numeric_date":
            return CalendarDaysParams(op=op, date=today, year=year, show="month" if op == "read_date" else "none")
        case "month_facts":
            if rng.random() < 0.5:
                return CalendarDaysParams(op=op, ask="days_in_february", year=year, show="year")
            return CalendarDaysParams(op=op, ask="starting_with", letter=rng.choice("JMAF"))
        case "own_month":
            return CalendarDaysParams(op=op, own=rng.choice(("birth_month", "favourite", "school_term", "christmas")))
        case "span":
            return CalendarDaysParams(op=op, date=start, end=_with_days(start, rng.randint(2, 8)), show="month")
        case "season_of":
            return CalendarDaysParams(op=op, n=rng.randint(1, 12) if rng.random() < 0.7 else None)
        case "month_ordinal":
            return CalendarDaysParams(op=op, n=month, ask=rng.choice(("name", "number")))
        case "group_by_length":
            return CalendarDaysParams(op=op, year=year, show="year")
        case "convert":
            unit = rng.choice(("months", "years"))
            years = rng.randint(1, 4)
            return CalendarDaysParams(op=op, unit=unit, n=years * 12 if unit == "months" else years)
        case "order":
            names = rng.choice((WEEKDAYS, MONTHS))
            first = rng.randrange(len(names) - 3)
            items = list(names[first : first + 4])
            while items == list(names[first : first + 4]):
                rng.shuffle(items)
            return CalendarDaysParams(op=op, items=tuple(items))
        case "days_left":
            monday = today - dt.timedelta(days=today.weekday())
            if not 2000 <= monday.year <= 2099:
                monday = today
            now = monday + dt.timedelta(days=rng.randrange(3, 14))
            return CalendarDaysParams(
                op=op, date=monday, today=now, end=monday + dt.timedelta(days=20), show="week_strip"
            )


class CalendarDaysGeneratorParams(PooledParams):
    """Either one authored question (`question`) or a random one, optionally of one `op`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    question: CalendarDaysParams | None = None
    op: Op | None = None


class CalendarDaysGenerator:
    """Native generator for `strata.maths.calendar_days@1`."""

    ref = "strata.maths.calendar_days"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return CalendarDaysGeneratorParams

    @property
    def DataModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def ExtensionsModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def allowed_mechanics(self) -> frozenset[str]:
        return frozenset({"encode_compose"})

    @property
    def allowed_scoring(self) -> frozenset[str]:
        return frozenset({"verifier_check"})

    def placeholders(self, params: BaseModel, data: BaseModel) -> frozenset[str]:
        del params, data
        return frozenset()

    def generate(
        self,
        ctx: VerificationContext,
        params: BaseModel,
        data: BaseModel,
        wording: Wording,
        step: Step,
        rng: random.Random,
    ) -> BuiltRound:
        params = drawn(params, rng)
        del ctx, data, step
        g = cast("CalendarDaysGeneratorParams", params)
        p = g.question or _random_params(rng, g.op)
        prompt = format_text(wording.prompt, _prompt(p).replace("{", "{{"), {})
        answer = expected_answer(p)
        return BuiltRound(
            prompt=prompt,
            say=format_text(wording.say, prompt.replace("{", "{{"), {}),
            answer=None if answer is None else str(answer),
            stimulus=_stimulus(p, prompt),
            # Defaults are left out so an older release, which forbids fields it does not know, can still mark the round.
            key={"params": p.model_dump(mode="json", exclude_defaults=True), "answer": answer},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_calendar(CalendarDaysParams.model_validate(key["params"]), response)

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        p = CalendarDaysParams.model_validate(key["params"])
        if p.unresolved:
            return SampleResponses(neutral=({"answer": "May", "events": []},))
        if p.is_open:
            return SampleResponses(neutral=({"answer": "May", "events": []},), invalid=({"answer": "Smarch"}, {}))
        want = expected_answer(p)
        traps: list[TrapResponse] = []
        if p.op == "relative":
            back = cast("dt.date", p.day_today) - dt.timedelta(days=cast("int", p.offset))
            if WEEKDAYS[back.weekday()] != want:
                traps.append(TrapResponse({"answer": WEEKDAYS[back.weekday()]}, "wrong_direction"))
        if p.op == "span" and p.ask != "months":
            traps.append(TrapResponse({"answer": want + 2}, "counted_ends"))
        return SampleResponses(
            valid=({"answer": want},),
            invalid=({"answer": None}, {"answer": True}, {"answer": "zzz"}, {}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        p = CalendarDaysParams.model_validate(key["params"])
        if expected_answer(p) != key["answer"]:
            issues.append("The keyed answer does not match the params.")
        if "answer" in built.stimulus:
            issues.append("Stimulus must not leak the answer.")
        if not p.is_open and not p.unresolved and not check_calendar(p, {"answer": key["answer"]}).correct:
            issues.append("The keyed answer does not pass.")
        return issues
