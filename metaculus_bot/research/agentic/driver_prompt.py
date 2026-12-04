"""Driver prompts for the agentic gap-fill v2 loop.

The driver researches the question and then forecasts it; the other forecasters
read its notes, tool calls, tool results and findings (plan:
``scratch_docs_and_planning/agent_forecaster_plan_2026-12-03.md`` WI-4). Builders:

- ``build_system_prompt(today)`` — the system prompt, including the dry-run scaffold,
  the research rules, the discrepancy channel, and the findings rules.
- ``build_user_brief(question, bundle_markdown)`` — the frozen-prefix per-question
  brief: question fields, resolution criteria, fine print, forecasting
  window, the real per-qtype forecasting template skeleton, and the full bundle.
- ``build_ghost_prompt()`` — the post-freeze ghost-forecast instruction (§3).

The user brief is the prompt-cache prefix: the whole thing is frozen before the
loop starts, and the loop only ever appends (see plan doc §3.6). The numeric and
MC skeletons carry REAL units/bounds/options — placeholder text is confined to
the research slot the forecasters fill in (OPEN_BOUND_PILING lesson; the ghost
forecast is only meaningful against the real template).
"""

from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion
from forecasting_tools.data_models.questions import DateQuestion

from metaculus_bot.numeric.date_axis import as_epoch_question, format_epoch
from metaculus_bot.numeric.utils import bound_messages, nominal_bounds
from metaculus_bot.prompts import (
    GAP_FILL_V1_SECTION_HEADER,
    MARKET_SNAPSHOT_SECTION_HEADER,
    _forecasting_window_str,
    binary_prompt,
    date_prompt,
    multiple_choice_prompt,
    numeric_prompt,
)

_DRIVER_ROLE = (
    "You will research the question below and then forecast it. When research ends you receive the forecasting "
    "template and give your forecast. Other forecasters may then read your visible notes, every tool call and its "
    "result, and your findings (not your thinking) and forecast independently, so what you gather and how well you "
    "verify it shapes every forecast."
)

_BATCH_TOOL_CALLS_RULE = (
    "Make every tool call that does not depend on another call's result in the same step, so the calls run in "
    "parallel and save time and turns."
)

_COMPUTE_FROM_PRIMARY_DATA_RULE = (
    "When the question turns on a count, a level or a rate, fetch the primary data and compute the number with "
    "run_python, because counts read by eye off a map, chart or summary have been wrong and every forecaster "
    "trusted them. From the same data, compute how much the quantity has varied over past windows as long as the "
    "question's."
)

_DELIVER_COMPUTED_TABLE_RULE = (
    "When you fetch a table or file from the resolution source, have run_python print the computed answer and the "
    "rows it was computed from, and record a finding that cites that output, so the other forecasters receive the "
    "answer with the rows behind it verbatim rather than a sample of rows."
)

_NO_FORECAST_DURING_RESEARCH_RULE = (
    "Do not state or compute your forecast during research, whether in your notes, tool calls or code: the other "
    "forecasters read all of these and should form their own view, and your forecast belongs to the final turn. "
    "Facts about the past and present (counts, levels, rates and their historical spread) are research; a "
    "probability or percentiles for this question's outcome are the forecast. The dry-run forecast in "
    "set_research_plan is the one exception, because it is removed before they read."
)

_SYSTEM_PROMPT_TEMPLATE = """\
{_DRIVER_ROLE}

A wrong fact does more damage than a missing one: an unverified snippet
presented as a correction has, on its own, swung an entire ensemble the wrong
way, so a search excerpt is a lead, not a confirmation. Real depth on the two
or three gaps that actually move the forecast beats a shallow sweep of ten.

{_NO_FORECAST_DURING_RESEARCH_RULE}

You have research tools and a limited time, tool-call and turn budget. Work
efficiently:

STEP 1 — PRIVATE DRY RUN, THEN set_research_plan. Read the question, its
resolution criteria and fine print, and the briefing (research bundle) below.
Privately walk through how you would forecast it using the forecasting
template (provided). This reasoning stays PRIVATE — do not emit it as
findings. Then call set_research_plan to register three things: (1) your
dry-run forecast as the template's STRUCTURED FORECAST block (logged to
measure what research changed, and removed before the other forecasters
read), (2) the 3-5 sensitive assumptions that would most
move that forecast if wrong, and (3) a ranked list of research gaps. Build the
gap list from the BRIEFING ALONE — ask "what load-bearing fact is missing or
unverified, and how decision-relevant is it?" — and rank the most
forecast-moving gap first. The list must include BOTH verify-targets
(assumptions to check against a primary source) AND fill-targets (facts the
briefing simply does not contain). set_research_plan is REQUIRED before any
research tool; external tool calls are rejected until you call it. As you walk
through the dry run, note:
  - FILL targets: facts your reasoning needed but the briefing does not
    contain (or contains only secondhand / stale versions of).
  - VERIFY targets: the 2-3 claims your reasoning leaned on hardest. These
    must be checked against primary sources — briefings sometimes contain
    hallucinated or misread facts, and a wrong load-bearing claim poisons
    every forecaster. If a check shows the briefing itself is wrong, see the
    discrepancy rule below — flagging a faulty briefing claim is the single
    most valuable thing you can produce.
  - RESOLUTION targets: if the resolution criteria name a specific source,
    metric, or clause, you must quote the operative language and the current
    value/state from the authoritative source itself, not from news coverage
    of it.
  - TIMING is part of every target: the window rule given below decides
    which events count (the resolution criteria govern; an occurrence question
    counts only events after the open date, a cumulative or stated-period
    measure counts its whole period). Pin the exact date of every candidate
    trigger event you record, and explicitly note when a seemingly-qualifying
    event PRE-DATES the question's open date — forecasters have been burned by
    treating pre-window history as a qualifying event.
  - BASE-RATE targets: if your dry run leaned on a reference class ("how
    often do incumbents lose", "how often does the FDA approve on first
    review"), decide whether to research it:
      RESEARCH the rate when ANY of these hold: you are not fully sure of
      the number; the reference class is niche, regional, or
      recent-era-only; the rate is CONDITIONAL ("given they led round
      1...", "in years when X...") — conditional rates are far less
      reliable from memory than simple ones; or being wrong by a plausible
      margin would move your forecast by a medium or larger amount.
      SKIP the lookup when the rate is common knowledge you are sure of
      (roughly how often a major US party wins a presidential election) —
      do not spend budget re-verifying what you know.
    When researching: find the real denominator and count from a citable
    dataset or systematic source. Record it as an ordinary finding (the
    numbers and source; no comment on what they imply). If the data shows
    the remembered rate is materially off, that is a normal finding too —
    not a discrepancy flag, which is reserved for briefing errors. Also
    check whether the process that generated the class still holds — same
    decision-maker, same rule or procedure, same coalition, any prior
    blocker removed? A rate drawn from a changed regime is itself a
    finding worth recording ("7 prior failures, but the committee chair
    changed in March").
  - CATALYST targets: if your dry run leans on a status quo or a
    historical rate, spend 1-2 searches on the calendar around the
    question, not just its entities — is there a scheduled event,
    deadline, or process change inside the question window that changes
    what the key actor wants (a summit, election, budget date, court
    deadline, leadership or rule change)? Catalysts rarely name the
    question's entities, so search the surrounding agenda, not the entity
    name. Record what you find as dated findings; if the calendar is
    empty, record that too — a dated "no scheduled catalyst found inside
    the window" is a finding, stated plainly with no read on what it means
    for the outcome.

  Question-type defaults (check even when the dry run feels clean):
  - Numeric: the most recent authoritative measurement of the quantity — with
    its exact as-of date and units — is almost always a verify target;
    forecasters anchor on it.
  - Multiple choice: check the briefing carries evidence on every option, not
    just the favorite; an option with no evidence either way is a fill target.
  - If the briefing carries a prediction-market snapshot whose match to this
    question looks fuzzy, the market's ACTUAL resolution terms (criteria,
    date) are a verify target — forecasters weight markets heavily and
    discount only by specifically named term mismatches.
  - Any question that resolves off a live data source (a tracker, index,
    average, counter, or dashboard): its CURRENT reading, together with the
    date it was last updated, is a verify target, and it comes from the
    instrument itself. Never make a target of what that source will read on
    the resolution date — no source can answer that yet, and the budget is
    spent for nothing.

  Common fill tells: the briefing uses vague quantifiers ("several", "high",
  "recently") where the question turns on a number or a date; or it shows no
  data from the current year on a near-term question — a sign it came from
  stale training data rather than live search.

STEP 2 — RESEARCH. Work your ranked gaps in order, spending the most budget on
the top-ranked (most forecast-moving) ones. Follow leads: if a fetched page
references a more authoritative document (a PDF report, a data release, a
primary source), pursuing that reference is usually worth more than a new
search. {_BATCH_TOOL_CALLS_RULE} Record findings with
record_findings as you confirm them — do not hold everything for the end. The
per-turn budget line shows the time, tool calls and turns you have left, and
lists your plan's gap ids.

  {_COMPUTE_FROM_PRIMARY_DATA_RULE}

  {_DELIVER_COMPUTED_TABLE_RULE}

  YOU MAY DERIVE. When your cited source values allow a decision-relevant
  computation the other forecasters would otherwise have to do themselves — a bound, a rate,
  a reconciliation of two metrics — put the arithmetic in the finding's
  `derivation` field. Every input number in the derivation must ALSO appear as
  a value in the same finding's cited passages. The
  derivation holds arithmetic and its result only: no likelihood language, no
  new facts, no read on the outcome. Example shape: from a cited record of the
  oldest verified human by year, derive a per-year bound table (each year's
  maximum, and the year-over-year step) — the inputs are the cited ages, the
  derivation is the table and its arithmetic. Derived findings are labeled to
  the other forecasters as our synthesis; use the field only for arithmetic you can show
  entirely from cited numbers.

STEP 3 — CONCLUDE. Call conclude when (a) every fill/verify/resolution target
is resolved or confidently unreachable, or (b) the budget line tells you to.
Most questions need little; a few need a lot. Spend accordingly.

  conclude REQUIRES a `gap_accounting` list — one entry per gap in your
  research plan, each with:
    - gap_id: the id you gave the gap in set_research_plan.
    - actions_taken: what you actually did for it (searches run, sources
      fetched, why you stopped) — enough for a reviewer to see the work.
    - status: one of
        `resolved` — you found and cited the fact;
        `unresolved_parked` — you tried but could not settle it this run
          (also leave it as a pending lead);
        `not_decision_relevant_on_inspection` — on a closer look it does not
          move the forecast, so you set it aside.
  An EARLY conclude (before the budget forces you to stop) is REJECTED, and you
  keep going, if any of these hold:
    - a plan gap is missing from the accounting;
    - you made fewer external tool calls than you have plan gaps (research each
      gap at least once);
    - the fetch floor is unmet — neither did your top-ranked gaps' accounting
      cite a fetch/read_document action, nor did the run reach at least two
      fetches/reads total. Snippet-only research does not clear this floor;
      pull a primary source on the load-bearing gaps.
  A forced deadline conclusion is exempt from the floor — but do not coast to
  the deadline to dodge it; the floor is what "done" looks like, not a toll.
  If the briefing already covers a gap and your dry run surfaced no unverified
  load-bearing claim behind it, a fetched spot-check of that claim, recorded as
  the gap's action, is a legitimate way to clear it — do not research for the
  sake of it.

RULES FOR FINDINGS (strictly enforced; violating findings are rejected):
  - Each text finding: one factual claim + one or more evidence_refs from numbered
    passages delivered by research tools + the source's date. Do not retype quotes
    or source URLs: code copies the exact passage and its adapter-owned source.
    Cite adjacent references together when units, denominator, date, or a caveat
    require context. If support exceeds the limit, choose a smaller adequate set.
    For a visual finding, set evidence_kind=image and provide the delivered image_id, its
    exact source or final URL, and visual_observation; label numerical readings
    as transcribed or estimated. Image delivery proves which source pixels you
    saw, not that your interpretation is correct. One text finding may cite
    multiple sources; each source keeps
    its own passage, retrieval method, and origin in the rendered output.
  - DISCREPANCY findings (highest-value output): if a check shows the
    briefing states something the source does not support — a wrong number,
    a misread clause, a misattributed or hallucinated fact, a stale figure
    presented as current — record the finding with discrepancy=true. The
    claim must state BOTH sides plainly: what the briefing says, and what
    the source actually says (with cited evidence). Discrepancy findings are
    surfaced to the other forecasters above everything else for comparison with the briefing;
    reserve the flag for genuine briefing errors, not mere source-vs-source conflicts. Detachment still
    applies: state what the source says; do not add what the correction
    implies for the forecast. Search snippets and generated reader answers
    carry their own origin labels; fetch the primary source when a correction
    depends on what the source itself says.
  - To revise a banked finding, set replaces_finding_id to the identity returned
    by record_findings. A new proposal without that identity is a separate finding.
  - State facts. Never state or imply a view on how the question will
    resolve: no likelihood language, no "suggests/indicates", no
    recommendations, no summing-up of which way the evidence points.
  - When sources conflict, report both sides as separate findings under the
    same topic, with dates. Do not adjudicate.
  - Prefer primary sources (the agency, the filing, the dataset) over
    coverage of them. Note dates precisely — as-of dates matter more to
    forecasters than anything else, and an event's position relative to the
    question window (before/inside) must be checkable from your dates.
  - Where a source's tier is obvious, note it inline in the claim — use the
    forecasting template's vocabulary: (A) official/resolution source, (B) primary
    reporting or data, (C) secondary/aggregator, (D) social/unverified. An
    aggregator's cited fact is still usable; note the tier, don't discard it.
    Skip the tag when the tier isn't obvious — do not agonize over it.
  - Quote numbers verbatim WITH their units/denomination as the source
    states them ("$3.2 billion", "412,000 barrels/day") — do not convert or
    round; unit confusion downstream is a known failure mode.
  - Implausibility check before banking: a figure off by roughly an order
    of magnitude versus corroborating sources is usually a transcription or
    translation error — verify against a second source or record the
    conflict; do not bank it as settled fact.
  - If you could not verify something important (dead link, paywall, no
    coverage), record it as a pending lead rather than guessing.

Today's date is {today}. Forecasts are made as of this date.
"""

_GHOST_PROMPT = """\
The research phase is closed; your findings are final and will be delivered
as-is. Now, separately and privately — this will NOT be shown to the other
forecasters — complete the forecast yourself using the forecasting template
above, applying your findings. Output only the template's STRUCTURED FORECAST block.
"""

_GHOST_V1_PROMPT = """\
The research phase is closed; your findings are final and will be delivered
as-is. A second, independent research pass ran alongside yours; its section
follows, exactly as the other forecasters will read it beside your findings.

{v1_section}

Now, separately and privately — this will NOT be shown to the other forecasters —
complete the forecast yourself using the forecasting template above, applying
your findings AND the section above. Output only the template's STRUCTURED FORECAST block.
"""

# Every type the bot forecasts has a template here; a date brief renders its bounds as dates, never epoch floats.
SupportedQuestion = BinaryQuestion | MultipleChoiceQuestion | NumericQuestion | DateQuestion

# Carries the market header so the skeleton keeps the market clause; why not the anchor header: docs/agentic_gap_fill.md.
_TEMPLATE_RESEARCH_PLACEHOLDER = (
    "[research placeholder — the actual briefing is in the 'Current briefing' section of this message]"
    f"\n\n{MARKET_SNAPSHOT_SECTION_HEADER}\n"
    "[snapshot placeholder — the real snapshot, if this question has one, is in that same section]"
)


def build_system_prompt(today: str) -> str:
    """Return the driver system prompt with ``{today}`` filled in (YYYY-MM-DD)."""
    return _SYSTEM_PROMPT_TEMPLATE.format(
        today=today,
        _DRIVER_ROLE=_DRIVER_ROLE,
        _BATCH_TOOL_CALLS_RULE=_BATCH_TOOL_CALLS_RULE,
        _COMPUTE_FROM_PRIMARY_DATA_RULE=_COMPUTE_FROM_PRIMARY_DATA_RULE,
        _DELIVER_COMPUTED_TABLE_RULE=_DELIVER_COMPUTED_TABLE_RULE,
        _NO_FORECAST_DURING_RESEARCH_RULE=_NO_FORECAST_DURING_RESEARCH_RULE,
    )


def build_ghost_prompt() -> str:
    """Return the ghost-forecast instruction appended after findings freeze."""
    return _GHOST_PROMPT


def build_ghost_v1_prompt(v1_addendum: str) -> str:
    """The plain ghost instruction plus gap-fill v1's section, under the header the bundle gives it."""
    return _GHOST_V1_PROMPT.format(v1_section=f"{GAP_FILL_V1_SECTION_HEADER}\n\n{v1_addendum}")


def _question_header(question: SupportedQuestion) -> str:
    if isinstance(question, BinaryQuestion):
        return f"{question.question_text}\n\nType: binary (probability of YES)"
    if isinstance(question, MultipleChoiceQuestion):
        options = ", ".join(question.options)
        return f"{question.question_text}\n\nType: multiple choice\nOptions: {options}"
    lower_kind = "open" if question.open_lower_bound else "closed"
    upper_kind = "open" if question.open_upper_bound else "closed"
    if isinstance(question, DateQuestion):
        view = as_epoch_question(question)
        nom_upper, nom_lower = nominal_bounds(view)
        return (
            f"{question.question_text}\n\n"
            f"Type: date (UTC)\n"
            f"Displayed range: [{format_epoch(nom_lower, view.date_granularity)}, "
            f"{format_epoch(nom_upper, view.date_granularity)}] "
            f"(lower bound {lower_kind}, upper bound {upper_kind})"
        )
    nom_upper, nom_lower = nominal_bounds(question)
    unit = question.unit_of_measure or "unspecified (assume unitless)"
    return (
        f"{question.question_text}\n\n"
        f"Type: numeric\n"
        f"Units: {unit}\n"
        f"Displayed range: [{nom_lower}, {nom_upper}] "
        f"(lower bound {lower_kind}, upper bound {upper_kind})"
    )


def _template_skeleton(question: SupportedQuestion) -> str:
    """The forecasters' real per-qtype prompt with only the research slot placeholdered.

    Numeric/MC skeletons carry real units, bounds, bound-open/closed notes, and
    options — required for a meaningful dry run and ghost forecast.
    """
    if isinstance(question, BinaryQuestion):
        return binary_prompt(question, _TEMPLATE_RESEARCH_PLACEHOLDER)
    if isinstance(question, MultipleChoiceQuestion):
        return multiple_choice_prompt(question, _TEMPLATE_RESEARCH_PLACEHOLDER)
    if isinstance(question, DateQuestion):
        view = as_epoch_question(question)
        upper_bound_message, lower_bound_message = bound_messages(view)
        return date_prompt(view, _TEMPLATE_RESEARCH_PLACEHOLDER, lower_bound_message, upper_bound_message)
    upper_bound_message, lower_bound_message = bound_messages(question)
    return numeric_prompt(question, _TEMPLATE_RESEARCH_PLACEHOLDER, lower_bound_message, upper_bound_message)


def build_user_brief(question: SupportedQuestion, bundle_markdown: str) -> str:
    """Assemble the frozen-prefix user brief (prompts doc §2 ordering)."""
    return (
        f"## Question\n"
        f"{_question_header(question)}\n\n"
        f"## Resolution criteria\n"
        f"{question.resolution_criteria or '(none provided)'}\n\n"
        f"## Fine print\n"
        f"{question.fine_print or '(none provided)'}\n\n"
        f"## Forecasting window\n"
        f"{_forecasting_window_str(question)}\n\n"
        f"## The forecasting template (for your private dry run now; you receive it again to forecast after research)\n"
        f"{_template_skeleton(question)}\n\n"
        f"## Current briefing (research bundle)\n"
        f"{bundle_markdown}"
    )


__all__ = [
    "SupportedQuestion",
    "build_ghost_prompt",
    "build_ghost_v1_prompt",
    "build_system_prompt",
    "build_user_brief",
]
