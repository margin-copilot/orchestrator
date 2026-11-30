import re
from datetime import date
from decimal import Decimal

import pytest
from margin_copilot_shared.contracts import (
    CostChange,
    MarginChangeResult,
    MarginFigures,
    MarginResult,
    PriceChange,
    ProductChange,
    PromotionRow,
    RulesVerdict,
)

from orchestrator.domain.fast_lane import ChangeAsked, MarginAsked, RaiseAsked
from orchestrator.domain.grounding import ungrounded_numbers, unknown_citations
from orchestrator.domain.templates import (
    CLAUSES,
    TIER_CLAUSES,
    change_answer,
    margin_answer,
    raise_answer,
)

MARGIN_Q = "What was dairy margin in the North in October 2026?"
MARGIN = MarginAsked("Dairy", "N", date(2026, 10, 1))
FIGURES = MarginResult(
    figures=MarginFigures(
        net_sales_mad=Decimal("1100.00"), cogs_mad=Decimal("865.70"), margin_pct=Decimal("21.3")
    )
)
SOUTH_Q = "Show me South dairy margin for October 2026."
SOUTH = MarginAsked("Dairy", "S", date(2026, 10, 1))

CHANGE_Q = "Why did dairy margin drop in the North in October 2026?"
CHANGE = ChangeAsked("Dairy", "N", date(2026, 9, 1), date(2026, 10, 1))


def product(sku, name, before, after, pp):
    return ProductChange(
        sku=sku,
        product_name=name,
        net_sales_before_mad=Decimal("100.00"),
        margin_before_pct=before,
        net_sales_after_mad=Decimal("100.00"),
        margin_after_pct=after,
        margin_change_pp=pp,
    )


UHT_COST = CostChange(
    sku="DAI-002",
    product_name="UHT milk 1 L",
    tier="B",
    supplier_id="SUP-014",
    effective_from=date(2026, 10, 1),
    previous_cost_mad=Decimal("5.30"),
    unit_cost_mad=Decimal("5.62"),
    change_pct=Decimal("6.0"),
)
YOGURT_PROMO = PromotionRow(
    promo_id="P-2610-N-07",
    sku="DAI-004",
    product_name="Plain yogurt 4 x 110 g",
    start_date=date(2026, 10, 1),
    end_date=date(2026, 10, 31),
    discount_pct=30,
    supplier_funded_pct=0,
)
# The tool returns every product of the category (8 in the catalog); the answer names 3.
STORY = MarginChangeResult(
    before=MarginFigures(
        net_sales_mad=Decimal("1000.00"), cogs_mad=Decimal("759.00"), margin_pct=Decimal("24.1")
    ),
    after=FIGURES.figures,
    products=[
        product(
            "DAI-004", "Plain yogurt 4 x 110 g", Decimal("27.5"), Decimal("2.9"), Decimal("-24.6")
        ),
        product("DAI-002", "UHT milk 1 L", Decimal("22.0"), Decimal("17.1"), Decimal("-4.9")),
        product("DAI-001", "Fresh milk 1 L", Decimal("18.0"), Decimal("18.3"), Decimal("0.3")),
        product("DAI-003", "Lben 1 L", Decimal("25.0"), Decimal("24.8"), Decimal("-0.2")),
        product("DAI-005", "Butter 250 g", Decimal("30.0"), Decimal("31.5"), Decimal("1.5")),
        product("DAI-006", "Cheese spread 8 portions", None, Decimal("35.0"), None),
        product("DAI-007", "Fresh cream 200 ml", Decimal("33.0"), Decimal("33.0"), Decimal("0.0")),
        product(
            "DAI-008", "Drinking yogurt 1 L", Decimal("26.0"), Decimal("25.9"), Decimal("-0.1")
        ),
    ],
    cost_changes=[UHT_COST],
    promotions=[YOGURT_PROMO],
)
PRODUCE_Q = "Why did produce margin drop in the North in October 2026?"
PRODUCE = ChangeAsked("Produce", "N", date(2026, 9, 1), date(2026, 10, 1))
TOMATOES = MarginChangeResult(
    before=STORY.before,
    after=STORY.after,
    cost_changes=[
        UHT_COST.model_copy(update={"sku": "PRO-001", "product_name": "Tomatoes 1 kg", "tier": "A"})
    ],
)


def cost(sku, name, tier, previous, new, pct):
    return UHT_COST.model_copy(
        update={
            "sku": sku,
            "product_name": name,
            "tier": tier,
            "previous_cost_mad": Decimal(previous),
            "unit_cost_mad": Decimal(new),
            "change_pct": Decimal(pct),
        }
    )


# The generated data writes a cost row a month for six dairy products, plus the UHT +6%.
MONTHLY_COSTS = STORY.model_copy(
    update={
        "cost_changes": [
            cost("DAI-001", "Fresh milk 1 L", "A", "4.10", "4.13", "0.7"),
            UHT_COST,
            cost("DAI-003", "Lben 1 L", "B", "3.60", "3.63", "0.8"),
            cost("DAI-004", "Plain yogurt 4 x 110 g", "B", "6.20", "6.24", "0.6"),
            cost("DAI-005", "Butter 250 g", "B", "18.40", "18.53", "0.7"),
            cost("DAI-006", "Cheese spread 8 portions", "C", "11.50", "11.57", "0.6"),
            cost("DAI-007", "Fresh cream 200 ml", "C", "7.80", "7.81", "0.1"),
        ]
    }
)


def promotion(promo_id, name, discount, funded):
    return YOGURT_PROMO.model_copy(
        update={
            "promo_id": promo_id,
            "product_name": name,
            "discount_pct": discount,
            "supplier_funded_pct": funded,
        }
    )


# The unfunded deep promotion is only the fourth deepest: the notes still name it.
MANY_PROMOTIONS = STORY.model_copy(
    update={
        "promotions": [
            promotion("P-1", "Lben 1 L", 35, 50),
            promotion("P-2", "Plain yogurt 4 x 110 g", 25, 0),
            promotion("P-3", "Butter 250 g", 40, 60),
            promotion("P-4", "Fresh cream 200 ml", 30, 80),
            promotion("P-5", "Drinking yogurt 1 L", 10, 0),
        ]
    }
)
BAKERY_Q = "Why did bakery margin change in the North in October 2026?"
BAKERY = ChangeAsked("Bakery", "N", date(2026, 9, 1), date(2026, 10, 1))
UNCHANGED = MarginChangeResult(
    before=MarginFigures(
        net_sales_mad=Decimal("900.00"), cogs_mad=Decimal("737.10"), margin_pct=Decimal("18.1")
    ),
    after=MarginFigures(
        net_sales_mad=Decimal("910.00"), cogs_mad=Decimal("745.29"), margin_pct=Decimal("18.1")
    ),
    products=[
        product("BAK-001", "Baguette", Decimal("15.0"), Decimal("15.0"), Decimal("0.0")),
        product("BAK-002", "Msemen 5 pieces", Decimal("20.2"), Decimal("20.2"), Decimal("0.0")),
        product("BAK-003", "Sliced bread 500 g", Decimal("19.4"), Decimal("19.4"), Decimal("-0.0")),
    ],
)


def verdict(**fields):
    return RulesVerdict(
        **{
            "product": "UHT milk 1 L",
            "tier": "B",
            "region": "N",
            "current_price": Decimal("7.00"),
            "new_price": Decimal("7.25"),
            "change_pct": Decimal("3.6"),
            "verdict": "allowed",
            "approver": "manager",
            "manager_limit_pct": Decimal("4"),
            "cap_pct": Decimal("10"),
            "clause": "PP-04 §3.2",
        }
        | fields
    )


RAISE_Q = "Can I raise UHT milk 1 L by 3.6% in the North?"
RAISE = RaiseAsked("uht milk 1 l", "N", Decimal("3.6"))
WITHIN = verdict()
OVER_Q = "Can I raise UHT milk 1 L by 6% in the North?"
OVER = verdict(
    change_pct=Decimal("6"),
    new_price=Decimal("7.42"),
    verdict="needs_director",
    approver="director",
)
DIRECTOR = verdict(change_pct=Decimal("6"), new_price=Decimal("7.42"), approver="director")
CAPPED_Q = "Can I raise UHT milk 1 L by 12% in the North?"
CAPPED = verdict(
    change_pct=Decimal("12"), new_price=Decimal("7.84"), verdict="not_allowed", approver=None
)
SUGAR_Q = "Can I raise sugar 1 kg by 2% in the North?"
SUGAR = verdict(
    product="Sugar 1 kg",
    tier="A",
    current_price=Decimal("10.00"),
    new_price=Decimal("10.20"),
    change_pct=Decimal("2"),
    verdict="needs_director",
    approver="director",
    manager_limit_pct=None,
    cap_pct=Decimal("3"),
    clause="PP-04 §3.1",
)


def test_a_margin_answer_gives_the_figure_with_its_period():
    worded = margin_answer(MARGIN, FIGURES)
    assert "Dairy margin in the North in October 2026 was 21.3%" in worded.answer
    assert "1,100.00 MAD" in worded.answer and "865.70 MAD" in worded.answer
    assert worded.refusal is None


@pytest.mark.parametrize(
    ("question", "worded"),
    [
        (SOUTH_Q, margin_answer(SOUTH, MarginResult(refusal="no_access"))),
        (
            "Why did dairy margin drop in the South in October 2026?",
            change_answer(
                ChangeAsked("Dairy", "S", date(2026, 9, 1), date(2026, 10, 1)),
                MarginChangeResult(refusal="no_access"),
            ),
        ),
        (
            "Can I raise UHT milk 1 L by 3.6% in the South?",
            raise_answer(
                RaiseAsked("uht milk 1 l", "S", Decimal("3.6")), RulesVerdict(refusal="no_access")
            ),
        ),
    ],
)
def test_no_access_names_no_figure(question, worded):
    assert worded.refusal == "no_access"
    assert "the South" in worded.answer
    assert set(re.findall(r"\d+", worded.answer)) <= set(re.findall(r"\d+", question))
    assert worded.citations == ()


def test_no_data_says_nothing_is_recorded():
    worded = margin_answer(MARGIN, MarginResult(refusal="no_data"))
    assert worded.refusal == "no_data"
    assert worded.answer == "No dairy sales are recorded in the North in October 2026."
    assert "0.00 MAD" not in worded.answer and not re.search(r"\b0\b", worded.answer)


def test_a_change_answer_leads_with_both_months():
    answer = change_answer(CHANGE, STORY).answer
    assert answer.startswith(
        "Dairy margin in the North fell from 24.1% in September 2026 to 21.3% in October 2026."
    )
    assert "Plain yogurt 4 x 110 g 27.5% to 2.9% (-24.6 points)" in answer
    assert "UHT milk 1 L 22.0% to 17.1% (-4.9 points)" in answer
    assert "Butter 250 g 30.0% to 31.5% (+1.5 points)" in answer
    assert "Lben" not in answer and "Cheese spread" not in answer


def test_a_change_answer_lists_costs_promotions_and_prices():
    worded = change_answer(CHANGE, STORY)
    assert "UHT milk 1 L 5.30 MAD to 5.62 MAD (+6.0%) on 1 Oct 2026" in worded.answer
    assert "Plain yogurt 4 x 110 g 30% off from 1 Oct 2026 to 31 Oct 2026" in worded.answer
    assert "with no supplier funding" in worded.answer
    assert "No price changes are recorded in that time." in worded.answer
    assert worded.refusal is None


def test_an_unfunded_deep_promotion_cites_pp03_2_3():
    worded = change_answer(CHANGE, STORY)
    assert (
        "A promotion deeper than 20% needs at least 50% supplier funding, recorded before it "
        "starts (PP-03 §2.3); Plain yogurt 4 x 110 g's 30% off ran with no supplier funding."
    ) in worded.answer
    assert "PP-03 §2.3" in worded.citations


def test_a_cost_increase_cites_its_tiers_limit():
    worded = change_answer(CHANGE, STORY)
    assert worded.citations == ("PP-03 §2.3", "PP-04 §5", "PP-04 §3.2")
    assert "UHT milk 1 L is Tier B:" in worded.answer and "up to 4%" in worded.answer


def test_a_fresh_produce_cost_increase_cites_pp04_3_4_not_the_tier_cap():
    worded = change_answer(PRODUCE, TOMATOES)
    assert "Tomatoes 1 kg is fresh produce:" in worded.answer
    assert "PP-04 §3.4" in worded.citations and "PP-04 §3.1" not in worded.citations
    assert "No promotions ran in that time." in worded.answer


def test_a_change_with_a_month_missing_goes_to_the_llm_path():
    assert change_answer(CHANGE, MarginChangeResult(refusal="no_data")) is None


def test_seven_cost_changes_show_the_three_largest_and_say_there_were_more():
    worded = change_answer(CHANGE, MONTHLY_COSTS)
    assert worded is not None
    costs = next(line for line in worded.answer.split("\n\n") if line.startswith("Supplier"))
    assert costs == (
        "Supplier cost changes: UHT milk 1 L 5.30 MAD to 5.62 MAD (+6.0%) on 1 Oct 2026; "
        "Lben 1 L 3.60 MAD to 3.63 MAD (+0.8%) on 1 Oct 2026; "
        "Fresh milk 1 L 4.10 MAD to 4.13 MAD (+0.7%) on 1 Oct 2026. "
        "Smaller supplier cost changes are also recorded in that time."
    )


def test_every_cost_increase_counts_in_the_policy_notes():
    worded = change_answer(CHANGE, MONTHLY_COSTS)
    assert worded.citations == ("PP-03 §2.3", "PP-04 §5", "PP-04 §3.2", "PP-04 §3.1", "PP-04 §3.3")
    assert (
        "UHT milk 1 L, Lben 1 L, Butter 250 g and Plain yogurt 4 x 110 g are Tier B: "
        in worded.answer
    )
    assert "Fresh milk 1 L is Tier A: " in worded.answer
    assert "Cheese spread 8 portions and Fresh cream 200 ml are Tier C: " in worded.answer


def test_the_deepest_promotions_are_shown_and_every_breach_is_cited():
    worded = change_answer(CHANGE, MANY_PROMOTIONS)
    promotions = next(line for line in worded.answer.split("\n\n") if line.startswith("Promo"))
    assert promotions.startswith("Promotions: Butter 250 g 40% off")
    assert "Lben 1 L 35% off" in promotions and "Fresh cream 200 ml 30% off" in promotions
    assert "Plain yogurt" not in promotions and "Drinking yogurt" not in promotions
    assert promotions.endswith("Other promotions also ran in that time.")
    assert "PP-03 §2.3" in worded.citations
    assert (
        "(PP-03 §2.3); Plain yogurt 4 x 110 g's 25% off ran with no supplier funding."
        in worded.answer
    )


def test_a_why_with_no_change_says_so_without_zero_points():
    answer = change_answer(BAKERY, UNCHANGED).answer
    assert answer.startswith(
        "Bakery margin in the North held at 18.1% in September 2026 and October 2026."
    )
    assert "No product's margin changed." in answer
    assert "0.0" not in answer and "points" not in answer


def test_more_than_five_price_changes_go_to_the_llm_path():
    price = PriceChange(
        sku="DAI-002",
        product_name="UHT milk 1 L",
        effective_date=date(2026, 10, 2),
        old_price_mad=Decimal("7.00"),
        new_price_mad=Decimal("7.25"),
        change_pct=Decimal("3.6"),
        reason_code="COST",
    )
    assert change_answer(CHANGE, STORY.model_copy(update={"price_changes": [price] * 6})) is None


@pytest.mark.parametrize("section", ["products", "cost_changes", "promotions"])
def test_a_blank_product_name_goes_to_the_llm_path(section):
    rows = {"products": STORY.products, "cost_changes": [UHT_COST], "promotions": [YOGURT_PROMO]}
    blank = [rows[section][0].model_copy(update={"product_name": " "}), *rows[section][1:]]
    assert change_answer(CHANGE, STORY.model_copy(update={section: blank})) is None
    assert raise_answer(RAISE, verdict(product="  ")) is None


def test_a_raise_within_the_managers_limit_says_yes_with_the_limit():
    worded = raise_answer(RAISE, WITHIN)
    assert worded.answer.startswith("Yes.")
    assert "4%" in worded.answer and "7.00 MAD" in worded.answer and "7.25 MAD" in worded.answer
    assert {"PP-02 §2", "PP-04 §3.2", "PP-04 §2.2"} <= set(worded.citations)
    assert "director" not in worded.answer.lower()


def test_a_raise_over_the_managers_limit_needs_the_director():
    worded = raise_answer(RAISE, OVER)
    assert worded.answer.startswith("Not on your own:")
    assert "above 4% need pricing director approval" in worded.answer
    assert "+6% needs the pricing director's approval" in worded.answer


def test_a_directors_raise_says_the_director_holds_the_approval():
    answer = raise_answer(RAISE, DIRECTOR).answer
    assert answer.startswith("Yes, with pricing director approval, which you hold.")
    assert "+6% takes it from 7.00 MAD to 7.42 MAD" in answer


def test_a_raise_over_the_cap_is_not_allowed():
    worded = raise_answer(RAISE, CAPPED)
    assert worded.answer.startswith("No.")
    assert "may never exceed 10%" in worded.answer and "nobody may approve it" in worded.answer


def test_a_tier_a_raise_names_the_price_index():
    worded = raise_answer(RAISE, SUGAR)
    assert "102" in worded.answer and "PP-04 §3.1" in worded.citations
    assert worded.citations == ("PP-02 §1", "PP-04 §3.1", "PP-04 §2.2", "PP-04 §2.3")


@pytest.mark.parametrize(
    ("product", "tier", "outcome", "approver", "clause", "limit"),
    [
        ("Tomatoes 1 kg", "A", "needs_director", "director", "PP-04 §3.4", None),
        # A Ramadan verdict (PP-07) is never worded with PP-04's limits.
        ("Flour 1 kg", "A", "not_allowed", None, "PP-07 §2", None),
        ("Dates 500 g", "C", "needs_director", "director", "PP-07 §3", None),
        # With real limits, so only the clause check keeps PP-07 away from PP-04's sentences.
        ("Dates 500 g", "C", "needs_director", "director", "PP-07 §3", Decimal(8)),
    ],
)
def test_a_clause_the_templates_dont_know_goes_to_the_llm_path(
    product, tier, outcome, approver, clause, limit
):
    unknown = verdict(
        product=product,
        tier=tier,
        verdict=outcome,
        approver=approver,
        manager_limit_pct=limit,
        cap_pct=None,
        clause=clause,
    )
    assert raise_answer(RAISE, unknown) is None


def percents_marked(result):
    """The reply as an answer may quote it: a `_pct` field's value is a percentage."""
    return re.sub(r'"(\w+_pct)":"?(-?[\d.]+)"?', r'"\1":"\2%"', result.model_dump_json())


def ungrounded(question, result, answer, citations):
    """Only the clauses the answer cites may ground it, so another clause's limit can't. An ID
    quoted inside a cited clause (PP-04 §5 names PP-04 §3) counts as known."""
    quoted = [CLAUSES[clause] for clause in citations if clause in CLAUSES]
    sources = [percents_marked(result), question, *quoted]
    known = " ".join([*citations, *quoted])
    return ungrounded_numbers(answer, sources) + unknown_citations(answer, [known])


@pytest.mark.parametrize(
    ("question", "result", "worded"),
    [
        (MARGIN_Q, FIGURES, margin_answer(MARGIN, FIGURES)),
        (
            SOUTH_Q,
            MarginResult(refusal="no_access"),
            margin_answer(SOUTH, MarginResult(refusal="no_access")),
        ),
        (
            MARGIN_Q,
            MarginResult(refusal="no_data"),
            margin_answer(MARGIN, MarginResult(refusal="no_data")),
        ),
        (CHANGE_Q, STORY, change_answer(CHANGE, STORY)),
        (CHANGE_Q, MONTHLY_COSTS, change_answer(CHANGE, MONTHLY_COSTS)),
        (CHANGE_Q, MANY_PROMOTIONS, change_answer(CHANGE, MANY_PROMOTIONS)),
        (BAKERY_Q, UNCHANGED, change_answer(BAKERY, UNCHANGED)),
        (PRODUCE_Q, TOMATOES, change_answer(PRODUCE, TOMATOES)),
        (RAISE_Q, WITHIN, raise_answer(RAISE, WITHIN)),
        (OVER_Q, OVER, raise_answer(RAISE, OVER)),
        (OVER_Q, DIRECTOR, raise_answer(RAISE, DIRECTOR)),
        (CAPPED_Q, CAPPED, raise_answer(RAISE, CAPPED)),
        (SUGAR_Q, SUGAR, raise_answer(RAISE, SUGAR)),
    ],
)
def test_every_number_in_a_fast_answer_comes_from_its_tool_or_a_quoted_clause(
    question, result, worded
):
    assert ungrounded(question, result, worded.answer, worded.citations) == []
    assert set(worded.citations) <= {*CLAUSES, *TIER_CLAUSES.values()}


@pytest.mark.parametrize(
    ("question", "result", "worded"),
    [
        (RAISE_Q, WITHIN, raise_answer(RAISE, WITHIN)),
        (CHANGE_Q, STORY, change_answer(CHANGE, STORY)),
    ],
)
def test_the_grounding_check_catches_another_tiers_limit(question, result, worded):
    assert "up to 4%" in worded.answer
    wrong = worded.answer.replace("up to 4%", "up to 8%")  # Tier C's limit in a Tier B answer
    assert ungrounded(question, result, wrong, worded.citations) == ["8%"]


def test_the_templates_quote_only_clauses_every_user_may_read():
    for clause in [*CLAUSES, *TIER_CLAUSES.values()]:
        assert clause.startswith(("PP-02 ", "PP-03 ", "PP-04 "))
