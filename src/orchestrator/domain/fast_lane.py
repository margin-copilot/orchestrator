"""The fast lane's parser (D-047): a standalone question that matches one of three shapes in full
becomes an intent; anything else is None and takes the LLM path. The region it reads is a filter
for the tools, never authorization: the services decide that from the token."""

import calendar
import re
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import get_args

from margin_copilot_shared.contracts import Category


@dataclass(frozen=True)
class MarginAsked:
    category: str
    region: str
    month: date  # its first day


@dataclass(frozen=True)
class ChangeAsked:
    category: str
    region: str
    before: date  # first days, before < after
    after: date


@dataclass(frozen=True)
class RaiseAsked:
    product: str
    region: str
    percent: Decimal


Intent = MarginAsked | ChangeAsked | RaiseAsked

CATEGORIES = {name.casefold(): name for name in get_args(Category)}
REGIONS = {"north": "N", "center": "C", "south": "S"}
MONTHS = {name.casefold(): n for n, name in enumerate(calendar.month_name) if name}
_CAT, _REGION, _MONTH = ("|".join(words) for words in (CATEGORIES, REGIONS, MONTHS))
_SUBJECT = rf"(?:the )?(?:(?P<r1>{_REGION}) )?(?P<cat>{_CAT}) margin"
_IN_REGION = rf"(?: in (?:the )?(?P<r2>{_REGION}))?"
_PERIOD = rf"(?P<month>{_MONTH}) (?P<year>20\d\d)"
MARGIN = re.compile(rf"(?:what was|what is|show me) {_SUBJECT}{_IN_REGION} (?:in|for) {_PERIOD}")
CHANGE = re.compile(
    rf"why did {_SUBJECT} (?:drop|fall|decline|rise|increase|change){_IN_REGION} "
    rf"(?:in {_PERIOD}|between (?P<m1>{_MONTH}) (?:(?P<y1>20\d\d) )?and (?P<m2>{_MONTH}) "
    rf"(?P<y2>20\d\d))"
)
RAISE = re.compile(
    rf"can (?:i|we) (?:raise|increase) (?P<product>.{{2,80}}) "
    rf"by (?P<pct>\d{{1,3}}(?:\.\d{{1,2}})?)% in (?:the )?(?P<r2>{_REGION})"
)
ONE_REGION = re.compile(rf"\b(?:{_REGION})\b")


def month_end(first: date) -> date:
    return first.replace(day=calendar.monthrange(first.year, first.month)[1])


def _first(month: str, year: str) -> date:
    return date(int(year), MONTHS[month], 1)


def parse(question: str) -> Intent | None:
    text = " ".join(question.split()).casefold()
    if text.endswith(("?", ".")):
        text = text[:-1]
    if "?" in text or len(ONE_REGION.findall(text)) != 1:
        return None
    if found := MARGIN.fullmatch(text):
        region = REGIONS[found["r1"] or found["r2"]]
        return MarginAsked(CATEGORIES[found["cat"]], region, _first(found["month"], found["year"]))
    if found := CHANGE.fullmatch(text):
        region = REGIONS[found["r1"] or found["r2"]]
        if found["month"]:
            after = _first(found["month"], found["year"])
            before = (after - timedelta(days=1)).replace(day=1)
        else:
            before = _first(found["m1"], found["y1"] or found["y2"])
            after = _first(found["m2"], found["y2"])
        if before >= after:
            return None
        return ChangeAsked(CATEGORIES[found["cat"]], region, before, after)
    if found := RAISE.fullmatch(text):
        product, percent = found["product"], Decimal(found["pct"])
        if " and " in product or " or " in product or not 0 < percent <= 100:
            return None
        return RaiseAsked(product, REGIONS[found["r2"]], percent)
    return None
