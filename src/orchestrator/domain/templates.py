"""The fast lane's fixed sentences (D-047). Every number comes from the tool's reply or the
question, every policy word from CLAUSES: a static copy of audience-all clauses (PP-02, PP-03,
PP-04), like proposals-api's rules (D-039); a policy change means changing both. None means the
sentences don't cover the reply, and the question takes the LLM path."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from margin_copilot_shared.contracts import MarginChangeResult, MarginResult, Refusal, RulesVerdict

from orchestrator.domain.fast_lane import ChangeAsked, MarginAsked, RaiseAsked

TIER_CLAUSES = {"A": "PP-02 §1", "B": "PP-02 §2", "C": "PP-02 §3"}
CLAUSES = {
    "PP-03 §2.3": (
        "a promotion deeper than 20% needs at least 50% supplier funding, recorded before it starts"
    ),
    "PP-04 §5": (
        "supplier cost increases may be passed to shelf prices within the limits of PP-04 §3"
    ),
    "PP-04 §3.1": (
        "every Tier A increase needs pricing director approval, may not exceed 3% and must keep "
        "the price index at or below 102"
    ),
    "PP-04 §3.2": (
        "the regional pricing manager may apply Tier B increases of up to 4%; larger increases "
        "need pricing director approval and may never exceed 10%"
    ),
    "PP-04 §3.3": (
        "the regional pricing manager may apply Tier C increases of up to 8%; larger increases "
        "need pricing director approval"
    ),
    "PP-04 §3.4": (
        "fresh produce may be repriced weekly to follow market cost, keeping the price index at "
        "or below 105"
    ),
    "PP-04 §2.2": "a product may have at most one price increase per region in any 30-day window",
    "PP-04 §2.3": "every change carries a reason code",
}
LIMIT_CLAUSES = {"A": "PP-04 §3.1", "B": "PP-04 §3.2", "C": "PP-04 §3.3"}
FRESH_PRODUCE = ("tomatoes", "potatoes", "onions", "oranges")  # PP-04 §3.4, as proposals-api reads
REGION_NAMES = {"N": "the North", "C": "the Center", "S": "the South"}
MAX_SECTION_ROWS = 5  # price changes; more goes to the LLM path
SHOWN = 3  # cost and promotion rows worded; the policy notes read them all
FOLLOW_UP = (
    " Also check that it's the only increase for this product and region in 30 days (PP-04 §2.2),"
    " and give it a reason code (PP-04 §2.3)."
)
TIER_A_INDEX = " Tier A prices must keep the price index at or below 102 (PP-04 §3.1)."


@dataclass(frozen=True)
class Worded:
    answer: str
    refusal: Refusal | None = None
    citations: tuple[str, ...] = ()


def _month(first: date) -> str:
    return first.strftime("%B %Y")


def _day(day: date) -> str:
    return f"{day.day} {day:%b %Y}"


def _mad(amount: Decimal) -> str:
    return f"{amount:,.2f} MAD"


def _pct(value: Decimal | int) -> str:
    return f"{value:f}%"


def _capital(text: str) -> str:
    return text[0].upper() + text[1:]


def _no_access(region: str, what: str) -> Worded:
    return Worded(f"Your access doesn't include {REGION_NAMES[region]}'s {what}.", "no_access")


def margin_answer(asked: MarginAsked, result: MarginResult) -> Worded:
    region, month = REGION_NAMES[asked.region], _month(asked.month)
    if result.refusal == "no_access":
        return _no_access(asked.region, "sales data")
    if (figures := result.figures) is None:
        return Worded(
            f"No {asked.category.lower()} sales are recorded in {region} in {month}.", "no_data"
        )
    return Worded(
        f"{asked.category} margin in {region} in {month} was {_pct(figures.margin_pct)} "
        f"(net sales {_mad(figures.net_sales_mad)}, cost of goods {_mad(figures.cogs_mad)})."
    )


def _funding(funded_pct: int) -> str:
    return "with no supplier funding" if funded_pct == 0 else f"{funded_pct}% supplier-funded"


def _section(title: str, items: list[str], empty: str, more: str | None = None) -> str:
    """With `more`, only the first SHOWN items, then `more` when there were others: a sentence
    with no count or figure, so every number still comes from the reply."""
    if not items:
        return empty
    text = f"{title}: {'; '.join(items if more is None else items[:SHOWN])}."
    return f"{text} {more}" if more is not None and len(items) > SHOWN else text


def _names(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def change_answer(asked: ChangeAsked, result: MarginChangeResult) -> Worded | None:
    if result.refusal == "no_access":
        return _no_access(asked.region, "sales data")
    before, after, prices = result.before, result.after, result.price_changes
    if (
        before is None  # no_data: a month without sales; the LLM path says what it can
        or after is None
        or len(prices) > MAX_SECTION_ROWS
        or any(c.previous_cost_mad is None or c.change_pct is None for c in result.cost_changes)
        or any(
            not r.product_name.strip()
            for r in (*result.products, *result.cost_changes, *result.promotions, *prices)
        )
    ):
        return None
    # Largest first; the policy notes below read every row, shown or not.
    costs = sorted(result.cost_changes, key=lambda c: abs(c.change_pct or 0), reverse=True)
    promotions = sorted(result.promotions, key=lambda p: (-p.discount_pct, p.supplier_funded_pct))
    m1, m2 = _month(asked.before), _month(asked.after)
    b, a = before.margin_pct, after.margin_pct
    subject = f"{asked.category} margin in {REGION_NAMES[asked.region]}"
    if a == b:
        lines = [f"{subject} held at {_pct(a)} in {m1} and {m2}."]
    else:
        moved = "fell" if a < b else "rose"
        lines = [f"{subject} {moved} from {_pct(b)} in {m1} to {_pct(a)} in {m2}."]
    ranked = [
        (p.product_name, p.margin_before_pct, p.margin_after_pct, p.margin_change_pp)
        for p in result.products
        if None not in (p.margin_before_pct, p.margin_after_pct, p.margin_change_pp)
    ]
    movers = sorted((row for row in ranked if row[3]), key=lambda row: abs(row[3]), reverse=True)
    if movers:
        top = [f"{n} {_pct(was)} to {_pct(now)} ({pp:+f} points)" for n, was, now, pp in movers[:3]]
        lines.append(f"Products that moved most: {'; '.join(top)}.")
    elif ranked:
        lines.append("No product's margin changed.")
    lines += [
        _section(
            "Supplier cost changes",
            [
                f"{c.product_name} {_mad(c.previous_cost_mad)} to {_mad(c.unit_cost_mad)} "
                f"({c.change_pct:+f}%) on {_day(c.effective_from)}"
                for c in costs
            ],
            "No supplier cost changes are recorded in that time.",
            "Smaller supplier cost changes are also recorded in that time.",
        ),
        _section(
            "Promotions",
            [
                f"{p.product_name} {p.discount_pct}% off from {_day(p.start_date)} to "
                f"{_day(p.end_date)}, {_funding(p.supplier_funded_pct)}"
                for p in promotions
            ],
            "No promotions ran in that time.",
            "Other promotions also ran in that time.",
        ),
        _section(
            "Price changes",
            [
                f"{p.product_name} {_mad(p.old_price_mad)} to {_mad(p.new_price_mad)} "
                f"({p.change_pct:+f}%) on {_day(p.effective_date)}, reason {p.reason_code}"
                for p in prices
            ],
            "No price changes are recorded in that time.",
        ),
    ]
    notes: list[str] = []
    cited: list[str] = []
    breaches = [
        f"{p.product_name}'s {p.discount_pct}% off ran {_funding(p.supplier_funded_pct)}"
        for p in promotions
        if p.discount_pct > 20 and p.supplier_funded_pct < 50
    ]
    if breaches:
        notes.append(f"{_capital(CLAUSES['PP-03 §2.3'])} (PP-03 §2.3); {'; '.join(breaches)}.")
        cited.append("PP-03 §2.3")
    raised = [c for c in costs if c.unit_cost_mad > c.previous_cost_mad]
    if raised:
        notes.append(f"{_capital(CLAUSES['PP-04 §5'])} (PP-04 §5).")
        cited.append("PP-04 §5")
    limits: dict[tuple[str, str], dict[str, None]] = {}
    for c in raised:
        if c.product_name.split()[0].casefold() in FRESH_PRODUCE:
            clause, kind = "PP-04 §3.4", "fresh produce"
        else:
            clause, kind = LIMIT_CLAUSES[c.tier], f"Tier {c.tier}"
        limits.setdefault((clause, kind), {})[c.product_name] = None
    for (clause, kind), named in limits.items():
        verb = "is" if len(named) == 1 else "are"
        notes.append(f"{_names(list(named))} {verb} {kind}: {CLAUSES[clause]} ({clause}).")
        cited.append(clause)
    if notes:
        lines.append(f"What the policies say: {' '.join(notes)}")
    return Worded("\n\n".join(lines), citations=tuple(cited))


def _rule(tier: str, limit: Decimal | None, cap: Decimal | None) -> str | None:
    if tier == "A" and cap is not None:
        return (
            f"every Tier A increase needs pricing director approval and may not exceed {_pct(cap)}"
        )
    if tier == "B" and limit is not None and cap is not None:
        return (
            f"Tier B increases above {_pct(limit)} need pricing director approval and may never "
            f"exceed {_pct(cap)}"
        )
    if tier == "C" and limit is not None:
        return f"Tier C increases above {_pct(limit)} need pricing director approval"
    return None


def raise_answer(asked: RaiseAsked, verdict: RulesVerdict) -> Worded | None:
    if verdict.refusal == "no_access":
        return _no_access(asked.region, "prices")
    tier, clause = verdict.tier, verdict.clause
    if tier is None or clause != LIMIT_CLAUSES[tier]:  # fresh produce (PP-04 §3.4) among others
        return None
    if not (verdict.product or "").strip():
        return None
    limit, cap = verdict.manager_limit_pct, verdict.cap_pct
    who = f"{verdict.product} is Tier {tier} ({TIER_CLAUSES[tier]})"
    change = f"+{verdict.change_pct:f}%"
    takes = f"{change} takes it from {_mad(verdict.current_price)} to {_mad(verdict.new_price)}"
    match verdict.verdict, verdict.approver:
        case "allowed", "manager" if limit is not None:
            first = (
                f"Yes. {who}, and the regional pricing manager may apply Tier {tier} increases of "
                f"up to {_pct(limit)} ({clause}): {takes}."
            )
        case "allowed", "director" if rule := _rule(tier, limit, cap):
            first = (
                f"Yes, with pricing director approval, which you hold. {who}; {rule} ({clause}). "
                f"{takes}."
            )
        case "needs_director", "director" if rule := _rule(tier, limit, cap):
            first = (
                f"Not on your own: {who}, and {rule} ({clause}), so {change} needs the pricing "
                "director's approval."
            )
        case "not_allowed", None if cap is not None:
            first = (
                f"No. {who}, and Tier {tier} increases may never exceed {_pct(cap)} ({clause}): "
                f"{change} is over that, so nobody may approve it."
            )
        case _:
            return None
    answer = first + FOLLOW_UP + (TIER_A_INDEX if tier == "A" else "")
    citations = (TIER_CLAUSES[tier], clause, "PP-04 §2.2", "PP-04 §2.3")
    return Worded(answer, citations=tuple(dict.fromkeys(citations)))
