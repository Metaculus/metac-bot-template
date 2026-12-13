import argparse
import asyncio
import json
import logging
import re
from datetime import datetime, timezone
from typing import Literal, get_args

import dotenv

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (
    AskNewsSearcher,
    BinaryQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    DateQuestion,
    DatePercentile,
    Percentile,
    ConditionalQuestion,
    ConditionalPrediction,
    PredictionTypes,
    PredictionAffirmed,
    BinaryPrediction,
    PredictedOptionList,
    ReasonedPrediction,
    SmartSearcher,
    clean_indents,
    structure_output,
)
from integrations.keenable_searcher import KeenableSearcher
from integrations.exa_before_date import (
    fetch_before_many,
    format_pages,
    search_before,
    search_before_many,
)
from integrations.claude_code_llm import ClaudeCodeLlm
from integrations.gemini_cli_llm import GeminiCliLlm

import litellm

dotenv.load_dotenv()
logger = logging.getLogger(__name__)

# The binary prompt asks the forecaster to end with "Probability: ZZ%".
_PROBABILITY_LINE = re.compile(r"Probability:\s*\**\s*(\d+(?:\.\d+)?)\s*%", re.I)


def read_probability(text: str) -> float | None:
    """The last "Probability: NN%" in a forecast, as a decimal, or None.
    Checked on 620 stored forecasts: matched the LLM parser on all 614 that
    had the line; the other 6 ended with "...at **68%**" instead."""
    matches = _PROBABILITY_LINE.findall(text)
    return float(matches[-1]) / 100 if matches else None


# v2 versions: the forecaster answers in JSON with this shape. "reasoning"
# comes first, so the model reasons before it commits to a number.
FORECAST_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "description": "Your rationale, covering (a) to (d)."},
        "probability": {"type": "number", "description": "Final probability of Yes, in percent (0-100)."},
    },
    "required": ["reasoning", "probability"],
    "additionalProperties": False,
}
# v3 versions: structured superforecasting output. Each analytical step has its
# own field before "probability", removing the template's status-quo bias.
FORECAST_V3_SCHEMA = {
    "type": "object",
    "properties": {
        "outside_view": {
            "type": "string",
            "description": "Time remaining, reference class, and historical base rate.",
        },
        "key_evidence": {
            "type": "string",
            "description": "Most relevant date-stamped facts, polls, numbers, or expert views from the research.",
        },
        "case_for_yes": {
            "type": "string",
            "description": "Strongest concrete evidence and scenario for a Yes outcome.",
        },
        "case_for_no": {
            "type": "string",
            "description": "Strongest concrete evidence and scenario for a No outcome.",
        },
        "calibration_check": {
            "type": "string",
            "description": "Key uncertainties, why the apparent favorite could still lose, and how you combine base rate and evidence.",
        },
        "probability": {
            "type": "number",
            "description": "Final calibrated probability of Yes, in percent (0-100).",
        },
    },
    "required": [
        "outside_view",
        "key_evidence",
        "case_for_yes",
        "case_for_no",
        "calibration_check",
        "probability",
    ],
    "additionalProperties": False,
}
# v2/v3 versions: the search queries the model writes for a question.
QUERIES_SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
    "additionalProperties": False,
}

# litellm's price table has no entry for these models, so forecasting-tools
# cannot track their cost. Register the OpenRouter prices (USD per token,
# from https://openrouter.ai/api/v1/models on 2026-12-08).
# Not tracked: perplexity/sonar also charges $0.005 per search request.
litellm.register_model(
    {
        "openrouter/openai/gpt-6-luna": {
            "input_cost_per_token": 0.0000001,
            "output_cost_per_token": 0.0000005,
            "litellm_provider": "openrouter",
            "mode": "chat",
        },
        "openrouter/perplexity/sonar": {
            "input_cost_per_token": 0.000001,
            "output_cost_per_token": 0.000001,
            "litellm_provider": "openrouter",
            "mode": "chat",
        },
    }
)


class FallTemplateBot2026(ForecastBot):
    """
    This is the template bot for the Fall 2026 FutureEval Bot Tournament.
    This is a copy of what is used by Metaculus to run the Metac Bots in our benchmark, provided as a template for new bot makers.
    This template is given as-is, and is use-at-your-own-risk.
    We have covered most test cases in forecasting-tools it may be worth double checking key components locally.
    So far our track record has been 1 mentionable bug per season (affecting forecasts for 1-2% of total questions)

    This bot is identical to SummerTemplateBot2026.

    The main entry point of this bot is `bot.forecast_on_tournament(tournament_id)` in the parent class.
    See the script at the bottom of the file for more details on how to run the bot.
    Ignoring the finer details, the general flow is:
    - Load questions from Metaculus
    - For each question
        - Execute run_research a number of times equal to research_reports_per_question
        - Execute respective run_forecast function `predictions_per_research_report * research_reports_per_question` times
        - Aggregate the predictions
        - Submit prediction (if publish_reports_to_metaculus is True)
    - Return a list of ForecastReport objects

    Alternatively, you can use the MetaculusClient to make a custom filter of questions to forecast on
    and forecast them with `bot.forecast_questions(questions)`

    Only the research and forecast functions need to be implemented in ForecastBot subclasses,
    though you may want to override other ForecastBot functions.
    In this example, you can change the prompts to be whatever you want since,
    structure_output uses an LLM to intelligently reformat the output into the needed structure.

    By default (i.e. 'tournament' mode), when you run this script, it will forecast on any open questions in the
    primary bot tournament and MiniBench. If you want to forecast on only one or the other, you can remove one
    of them from the 'tournament' mode code at the bottom of the file.

    You can experiment with what models work best with your bot by using the `llms` parameter when initializing the bot.
    You can initialize the bot with any number of models. For example,
    ```python
    my_bot = MyBot(
        ...
        llms={  # choose your model names or GeneralLlm llms here, otherwise defaults will be chosen for you
            "default": GeneralLlm(
                model="openrouter/openai/gpt-4o", # "anthropic/claude-sonnet-4-20250514", etc (see docs for litellm)
                temperature=0.3,
                timeout=40,
                allowed_tries=2,
            ),
            "summarizer": "openai/gpt-4o-mini",
            "researcher": "asknews/news-summaries",
            "parser": "openai/gpt-4o-mini",
        },
    )
    ```

    Then you can access the model in custom functions like this:
    ```python
    research_strategy = self.get_llm("researcher", "model_name")
    if research_strategy == "asknews/news-summaries":
        ...
    # OR
    summarizer = await self.get_llm("summarizer", "llm").invoke(prompt)
    # OR
    reasoning = await self.get_llm("default", "llm").invoke(prompt)
    ```

    If you end up having trouble with rate limits and want to try a more sophisticated rate limiter try:
    ```python
    from forecasting_tools import RefreshingBucketRateLimiter
    rate_limiter = RefreshingBucketRateLimiter(
        capacity=2,
        refresh_rate=1,
    ) # Allows 1 request per second on average with a burst of 2 requests initially. Set this as a class variable
    await self.rate_limiter.wait_till_able_to_acquire_resources(1) # 1 because it's consuming 1 request (use more if you are adding a token limit)
    ```
    Additionally OpenRouter has large rate limits immediately on account creation
    """

    _max_concurrent_questions = (
        1  # Set this to whatever works for your search-provider/ai-model rate limits
    )
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    _structure_output_validation_samples = 2

    # The date the prompts call "today" (YYYY-MM-DD). None means the real date.
    # compare_versions.py sets it to a past question's freeze date, so the bot
    # reasons as of that day and not with hindsight.
    today_override: str | None = None

    # Set by make_bot for the v2/v3 versions; None keeps the template's flow.
    # json_forecaster answers yes/no questions in JSON (v2 or v3 schema);
    # query_writer writes the Exa search queries (QUERIES_SCHEMA);
    # evidence_extractor distills raw Exa snippets into a compact brief (v3).
    json_forecaster: GeneralLlm | None = None
    query_writer: GeneralLlm | None = None
    evidence_extractor: GeneralLlm | None = None
    use_v3_prompt: bool = False
    use_v4_prompt: bool = False
    # False for the _nosq versions: the yes/no prompt leaves out the
    # template's "put extra weight on the status quo" instruction.
    status_quo_weight: bool = True

    # Opt-in "+market" (backtests only): the market price on the freeze date
    # is added to the research. compare_versions.py fills market_prices,
    # keyed by question text. Live, Metaculus hides the community forecast,
    # so there is no price to give.
    show_market_price: bool = False
    market_prices: dict[str, float] = {}

    # Opt-in "+frozen" (backtests only): skip the search and use the research
    # stored by freeze_research.py, so versions differ only in their prompt.
    # compare_versions.py fills frozen_research, keyed by question text.
    use_frozen_research: bool = False
    frozen_research: dict[str, str] = {}
    # Opt-in "+baserate": the yes/no prompt asks for a base rate first.
    ask_base_rate: bool = False
    # Opt-in "+critique": adversarial second pass that argues against the first forecast.
    use_critique_pass: bool = False

    def _today(self) -> str:
        return self.today_override or datetime.now().strftime("%Y-%m-%d")

    ##################################### RESEARCH #####################################

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            research = ""
            researcher = self.get_llm("researcher")

            prompt = self._get_research_prompt(question, researcher)

            if self.use_frozen_research:
                # A missing entry raises, so a frozen run never searches by accident.
                research = self.frozen_research[question.question_text]
            elif isinstance(researcher, GeneralLlm):
                research = await researcher.invoke(prompt)
            elif (
                researcher == "asknews/news-summaries"
                or researcher == "asknews/deep-research/low-depth"
                or researcher == "asknews/deep-research/medium-depth"
                or researcher == "asknews/deep-research/high-depth"
            ):
                research = await AskNewsSearcher().call_preconfigured_version(
                    researcher, prompt
                )
            elif researcher.startswith("smart-searcher"):
                model_name = researcher.removeprefix("smart-searcher/")
                searcher = SmartSearcher(
                    model=model_name,
                    temperature=0,
                    num_searches_to_run=2,
                    num_sites_per_search=10,
                    use_advanced_filters=False,
                )
                research = await searcher.invoke(prompt)
            elif researcher == "exa_before_date":
                # only pages published before "today" (the freeze date in backtests)
                research = await search_before(question.question_text, self._today())
            elif researcher == "exa_queries":
                # v2: the model writes a few short queries; one Exa search
                # each, same date checks, results merged.
                queries = await self._write_queries(question)
                research = f"Search queries used: {queries}\n\n" + await search_before_many(
                    queries, self._today()
                )
            elif researcher == "exa_queries_v3":
                # v3: cap raw snippet size so giant articles don't flood the
                # context, then extract a compact, date-stamped evidence brief.
                queries = await self._write_queries(question)
                raw_results = await search_before_many(
                    queries,
                    self._today(),
                    max_chars_per_page=1500,
                    max_total_chars=24000,
                )
                brief = await self._synthesize_evidence(question, raw_results)
                research = f"Search queries used: {queries}\n\n{brief}"
            elif researcher == "exa_queries_v4":
                # v4: 2-hop adaptive Exa search (hop 1 news + hop 2 general web
                # targeting missing facts/polls/base-rate stats), full snippets.
                queries1 = await self._write_queries(question)
                pages1 = await fetch_before_many(
                    queries1, self._today(), num_results=6, category="news"
                )
                preview = format_pages(
                    pages1, self._today(), max_chars_per_page=800, max_total_chars=12000
                )
                queries2 = await self._write_followup_queries(question, queries1, preview)
                pages2 = (
                    await fetch_before_many(
                        queries2, self._today(), num_results=6, category=None
                    )
                    if queries2
                    else []
                )
                merged = format_pages(pages1 + pages2, self._today())
                research = (
                    f"Search queries used (hop 1): {queries1}\n"
                    f"Search queries used (hop 2): {queries2}\n\n{merged}"
                )
            elif researcher == "keenable":
                research = await KeenableSearcher().invoke(question.question_text)
            elif not researcher or researcher == "None" or researcher == "no_research":
                # "model alone" version: no search. Say so plainly, so the
                # forecaster does not read an empty report as missing news.
                research = "No research was done for this question. Rely only on what you already know."
            else:
                research = await self.get_llm("researcher", "llm").invoke(prompt)
            if self.show_market_price and question.question_text in self.market_prices:
                price = self.market_prices[question.question_text]
                research += f"\n\nOn {self._today()}, a prediction market priced this question at {price:.0%} Yes."
            logger.info(f"Found Research for URL {question.page_url}:\n{research}")
            return research

    async def _write_queries(self, question: MetaculusQuestion) -> list[str]:
        """v2: ask the model for 3 short news search queries for the question.
        Falls back to the question text if the answer is not usable."""
        prompt = clean_indents(
            f"""
            You help a forecaster find news. Write 3 short web search queries
            (a few words each, like a person would type into a news search)
            that would find the most useful recent news for forecasting the
            question below. Cover different angles, e.g. the latest status,
            polls or data, and what experts expect. Do not answer the question.

            Question:
            {question.question_text}

            Background:
            {question.background_info}

            Resolution criteria:
            {question.resolution_criteria}

            Today is {self._today()}.
            """
        )
        assert self.query_writer is not None
        raw = await self.query_writer.invoke(prompt)
        try:
            queries = [q.strip() for q in json.loads(raw)["queries"] if q.strip()][:3]
        except (ValueError, KeyError, TypeError, AttributeError):
            queries = []
        if not queries:
            logger.warning(f"Query writer gave no usable queries: {raw!r}")
            queries = [question.question_text]
        return queries

    async def _write_followup_queries(
        self,
        question: MetaculusQuestion,
        initial_queries: list[str],
        initial_preview: str,
    ) -> list[str]:
        """v4: inspect hop-1 news snippets and write 2 targeted follow-up web
        queries for missing polls, historical stats, or resolution-source numbers."""
        prompt = clean_indents(
            f"""
            You help a forecaster fill gaps after an initial news search.
            Read the question, resolution criteria, and hop-1 search excerpts below.
            Write 2 short, specific web search queries (different from the hop-1 queries)
            to find the highest-value missing information: e.g. the exact current metric
            from the resolution source, recent polls/ratings, or historical base-rate
            results (such as past election margins or prior-year chart dates).
            Do not answer the question.

            Question:
            {question.question_text}

            Resolution criteria:
            {question.resolution_criteria}

            Today is {self._today()}.

            Hop-1 queries already run:
            {initial_queries}

            Hop-1 excerpts:
            {initial_preview}
            """
        )
        assert self.query_writer is not None
        try:
            raw = await self.query_writer.invoke(prompt)
            seen = {q.lower() for q in initial_queries}
            queries = [
                q.strip()
                for q in json.loads(raw)["queries"]
                if isinstance(q, str) and q.strip() and q.strip().lower() not in seen
            ][:2]
        except Exception as e:
            logger.warning(f"Follow-up query writer failed: {e}")
            queries = []
        return queries

    async def _synthesize_evidence(
        self, question: MetaculusQuestion, raw_results: str
    ) -> str:
        """v3: distill raw Exa excerpts into a concise, date-stamped evidence brief
        tied to the resolution criteria. Falls back to raw_results on error."""
        if (
            self.evidence_extractor is None
            or raw_results.startswith("No search results published before")
        ):
            return raw_results
        prompt = clean_indents(
            f"""
            You are a neutral research analyst preparing a brief for a forecaster.
            Extract only concrete, verifiable facts from the search results below
            that help evaluate the question and its exact resolution criteria.

            Rules:
            - Organize as short date-stamped bullet points grouped into:
              (1) Latest status & recent developments
              (2) Quantitative data, polls, forecasts, or expert estimates
              (3) Conflicting evidence or key information gaps
            - Keep exact numbers, dates, names, and sources where given.
            - Drop boilerplate, ads, and off-topic articles completely.
            - Do NOT invent facts not in the excerpts and do NOT give a probability.
            - Keep the entire brief concise (under 400 words).

            Question:
            {question.question_text}

            Resolution criteria:
            {question.resolution_criteria}

            Today is {self._today()}.

            Search results:
            {raw_results}
            """
        )
        try:
            brief = (await self.evidence_extractor.invoke(prompt)).strip()
            return brief if brief else raw_results
        except Exception as e:
            logger.warning(f"Evidence extraction failed, using raw excerpts: {e}")
            return raw_results

    @staticmethod
    def _get_research_prompt(
        question: MetaculusQuestion, researcher: str | GeneralLlm
    ) -> str:
        if GeneralLlm.to_model_name(researcher) == "asknews/news-summaries":
            return question.question_text

        prompt = clean_indents(
            f"""
            You are an assistant to a superforecaster.
            The superforecaster will give you a question they intend to forecast on.
            To be a great assistant, you generate a concise but detailed rundown of the most relevant news, including if the question would resolve Yes or No based on current information.
            You do not produce forecasts yourself.

            Question:
            {question.question_text}

            This question's outcome will be determined by the specific criteria below:
            {question.resolution_criteria}

            {question.fine_print}
            """
        )
        return prompt

    ##################################### BINARY QUESTIONS #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        if self.use_v3_prompt:
            prompt = clean_indents(
                f"""
                You are a calibrated superforecaster estimating the probability of a future event.

                Question:
                {question.question_text}

                Background:
                {question.background_info}

                Resolution criteria (not yet satisfied as of today):
                {question.resolution_criteria}

                {question.fine_print}

                Research brief (information available up to {self._today()}):
                {research}

                Today is {self._today()}.

                Follow this forecasting discipline carefully:
                1. Outside view: Note the exact time remaining until resolution and establish a reasonable historical base rate / reference class for similar events.
                2. Inside view: Weight the most recent, concrete evidence in the research brief (polls, data, trends, expert consensus, institutional facts) directly against the exact resolution criteria. Do NOT reflexively default to "nothing changes" or "status quo" when current evidence points to change or a close contest.
                3. Balanced cases: Write the strongest realistic case for Yes and the strongest realistic case for No.
                4. Calibration check: Account for uncertainty, polling/forecast error, and remaining time. Avoid extreme probabilities (<10% or >90%) unless the evidence is overwhelming and little time or uncertainty remains; when polls or evidence are close, keep probabilities appropriately moderate.
                {self._get_conditional_disclaimer_if_necessary(question)}

                Answer in JSON with keys "outside_view", "key_evidence", "case_for_yes", "case_for_no", "calibration_check", and "probability" (your final probability of Yes, 0-100).
                """
            )
            return await self._binary_prompt_to_forecast(question, prompt)

        if self.use_v4_prompt:
            prompt = clean_indents(
                f"""
                You are a careful, well-calibrated forecaster.

                Question:
                {question.question_text}

                Question background:
                {question.background_info}

                This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
                {question.resolution_criteria}

                {question.fine_print}

                Your research assistant says:
                {research}

                Today is {self._today()}.

                Before giving your probability, write:
                (a) The time left until the outcome is known, and the historical base rate for comparable past cases (the starting probability before reading today's news).
                (b) The most recent concrete numbers, polls, ratings, or facts directly tied to the resolution criteria — distinguishing preliminary talks, rumors, or intentions from concrete completed actions.
                (c) A brief scenario that results in a No outcome.
                (d) A brief scenario that results in a Yes outcome.

                Combine the base rate with the concrete evidence; update only as far as the evidence genuinely warrants, and verify before answering that your probability is for the exact **Yes** resolution criterion (not its opposite).
                {self._get_conditional_disclaimer_if_necessary(question)}

                {self._final_answer_instruction()}
                """
            )
            return await self._binary_prompt_to_forecast(question, prompt)

        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Question background:
            {question.background_info}


            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {self._today()}.
            {self._base_rate_instruction()}
            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A brief description of a scenario that results in a No outcome.
            (d) A brief description of a scenario that results in a Yes outcome.

            {self._status_quo_instruction()}
            {self._get_conditional_disclaimer_if_necessary(question)}

            {self._final_answer_instruction()}
            """
        )

        initial = await self._binary_prompt_to_forecast(question, prompt)
        if not self.use_critique_pass:
            return initial
        return await self._critique_binary_forecast(question, research, initial)

    async def _critique_binary_forecast(
        self,
        question: BinaryQuestion,
        research: str,
        initial: ReasonedPrediction[float],
    ) -> ReasonedPrediction[float]:
        """Adversarial second pass: argues against the initial forecast and revises
        only when a concrete flaw in evidence, criteria, or base rate is found."""
        init_pct = initial.prediction_value * 100
        critique_prompt = clean_indents(
            f"""
            You are an adversarial reviewer stress-testing a colleague's probability forecast.

            Question:
            {question.question_text}

            Resolution criteria (not yet satisfied as of today):
            {question.resolution_criteria}

            {question.fine_print}

            Research available as of {self._today()}:
            {research}

            Today is {self._today()}.

            Your colleague's initial forecast: {init_pct:.1f}% Yes
            Your colleague's reasoning:
            {initial.reasoning}

            Task:
            1. Write the strongest concrete argument AGAINST your colleague's forecast, checking specifically for:
               - Overreacting to headlines (treating preliminary talks, rumors, or intentions as completed actions before the deadline).
               - Overlooking or discounting a concrete number, poll, rating, or date in the research.
               - Misreading the exact Yes resolution threshold or remaining time / historical base rate.
            2. Decide on your final probability of Yes (0-100). Only move away from {init_pct:.1f}% if your critique uncovered a real flaw or missed evidence; do NOT shrink a well-supported forecast toward 50% just for the sake of moderation.
            3. Double-check that your final probability is for the exact **Yes** resolution criterion.
            {self._get_conditional_disclaimer_if_necessary(question)}

            {self._final_answer_instruction()}
            """
        )
        revised = await self._binary_prompt_to_forecast(question, critique_prompt)
        combined = (
            f"### Initial Forecast ({init_pct:.1f}%)\n{initial.reasoning}\n\n"
            f"### Adversarial Critique & Final Forecast ({revised.prediction_value * 100:.1f}%)\n"
            f"{revised.reasoning}"
        )
        return ReasonedPrediction(
            prediction_value=revised.prediction_value,
            reasoning=combined,
        )

    def _base_rate_instruction(self) -> str:
        if not self.ask_base_rate:
            return ""
        return (
            "\nFirst, before using the research, write the base rate: how often events "
            "like this one happen in comparable past cases, and the starting "
            "probability that suggests. Then adjust from that starting point using "
            "the research, and say how far the news moves you and why.\n"
        )

    def _status_quo_instruction(self) -> str:
        if not self.status_quo_weight:
            return ""
        return "You write your rationale remembering that good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time."

    def _final_answer_instruction(self) -> str:
        if self.json_forecaster is not None:
            return (
                'Answer in JSON: your rationale as "reasoning", and your final '
                'probability of Yes, in percent from 0 to 100, as "probability".'
            )
        return 'The last thing you write is your final answer as: "Probability: ZZ%", 0-100'

    async def _binary_prompt_to_forecast(
        self,
        question: BinaryQuestion,
        prompt: str,
    ) -> ReasonedPrediction[float]:
        probability = None
        if self.json_forecaster is not None:
            # v2/v3: structured output, so the number needs no parsing. The
            # report keeps readable text, ending with the usual line.
            raw = await self.json_forecaster.invoke(prompt)
            try:
                answer = json.loads(raw)
                pct = float(answer["probability"])
                probability = pct / 100
                if "reasoning" in answer:
                    body = answer["reasoning"].strip()
                else:
                    sections = [
                        ("Outside view", answer["outside_view"]),
                        ("Key evidence", answer["key_evidence"]),
                        ("Case for Yes", answer["case_for_yes"]),
                        ("Case for No", answer["case_for_no"]),
                        ("Calibration check", answer["calibration_check"]),
                    ]
                    body = "\n\n".join(f"**{k}:** {v.strip()}" for k, v in sections)
                reasoning = f"{body}\n\nProbability: {pct:g}%"
            except (ValueError, KeyError, TypeError, AttributeError):
                logger.warning(f"Forecaster JSON not usable, falling back: {raw[:300]!r}")
                reasoning = raw
        else:
            reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        # Read "Probability: NN%" directly; only if the forecaster did not
        # write it, ask the parser LLM (once). The template always called the
        # parser twice, which tripled the calls per question for nothing.
        if probability is None:
            probability = read_probability(reasoning)
        if probability is None:
            parsing_instructions = clean_indents(
                f"""
                The text given to you is trying to give a probability forecast for a binary question.
                {self._create_resolved_question_parsing_message()}
                """
            )
            binary_prediction: BinaryPrediction = await structure_output(
                reasoning,
                BinaryPrediction,
                model=self.get_llm("parser", "llm"),
                num_validation_samples=1,
                additional_instructions=parsing_instructions,
            )
            probability = binary_prediction.prediction_in_decimal
        decimal_pred = max(0.01, min(0.99, probability))

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {decimal_pred}."
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    ##################################### MULTIPLE CHOICE QUESTIONS #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            The options are: {question.options}


            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {self._today()}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A description of a scenario that results in an unexpected outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You write your rationale remembering that (1) good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time, and (2) good forecasters leave some moderate probability on most options to account for unexpected outcomes.

            The last thing you write is your final probabilities for the N options in this order {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        return await self._multiple_choice_prompt_to_forecast(question, prompt)

    async def _multiple_choice_prompt_to_forecast(
        self,
        question: MultipleChoiceQuestion,
        prompt: str,
    ) -> ReasonedPrediction[PredictedOptionList]:
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please do not skip options with 0% but rather make it an entry in your final list with 0% probability.
            {self._create_resolved_question_parsing_message()}
            """
        )
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        predicted_option_list: PredictedOptionList = await structure_output(
            text_to_structure=reasoning,
            output_type=PredictedOptionList,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {predicted_option_list}."
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=reasoning
        )

    ##################################### NUMERIC QUESTIONS #####################################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer this)"}

            Your research assistant says:
            {research}

            Today is {self._today()}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - Please notice the units requested and give your answer in these units (e.g. whether you represent a number as 1,000,000 or 1 million).
            - Never use scientific notation.
            - Always start with a smaller number (more negative if negative) and then increase from there. The value for percentile 10 should always be less than the value for percentile 20, and so on.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 10: XX (lowest number value)
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX (highest number value)
            "
            """
        )
        return await self._numeric_prompt_to_forecast(question, prompt)

    async def _numeric_prompt_to_forecast(
        self,
        question: NumericQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - When parsing the text, please make sure to give the values (the ones assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim after the numbers your parse.
            - As an example, someone else guessed that the answer will be between {question.lower_bound} {question.unit_of_measure} and {question.upper_bound} {question.unit_of_measure}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you should parse it in the right units. For instance if the answer gives numbers as $500,000,000 and units are "B $" then you should parse the answer as 0.5 (since $500,000,000 is $0.5 billion).
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            """
        )
        percentile_list: list[Percentile] = await structure_output(
            reasoning,
            list[Percentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    ##################################### DATE QUESTIONS #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant says:
            {research}

            Today is {self._today()}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - This is a date question, and as such, the answer must be expressed in terms of dates.
            - The dates must be written in the format of YYYY-MM-DD. If hours matter, please append the date with the hour in UTC and military time: YYYY-MM-DDTHH:MM:SSZ. No other formatting is allowed.
            - Always start with a lower date chronologically and then increase from there.
            - Do NOT forget this. The dates must be written in chronological order starting at the earliest time at percentile 10 and increasing from there.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 10: YYYY-MM-DD (oldest date)
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD (newest date)
            "
            """
        )
        forecast = await self._date_prompt_to_forecast(question, prompt)
        return forecast

    async def _date_prompt_to_forecast(
        self,
        question: DateQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question.
            - This text is trying to answer the question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - As an example, someone else guessed that the answer will be between {question.lower_bound} and {question.upper_bound}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - The output is given as dates/times please format it into a valid datetime parsable string. Assume midnight UTC if no hour is given.
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            """
        )
        date_percentile_list: list[DatePercentile] = await structure_output(
            reasoning,
            list[DatePercentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )

        percentile_list = [
            Percentile(
                percentile=percentile.percentile,
                value=percentile.value.timestamp(),
            )
            for percentile in date_percentile_list
        ]
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _create_resolved_question_parsing_message(self) -> str:
        return "- If the text concludes that the question has already resolved *in the past* (i.e. it treats the question as decided rather than something to forecast), please DO NOT return a parsed output, even if a final forecast is also given. Instead indicate that the answer is not explicitly given in the text.\n"

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain multiple percentile distributions (e.g. forecasts for several related questions/entities, or intermediate drafts before a final answer). You must return exactly ONE distribution: the single final distribution that answers the question stated above.\n"
            "- Never merge or concatenate percentile lists that refer to different entities, options, or scenarios. Each percentile should appear at most once in your output.\n"
            "- If there are multiple final distributions and you cannot tell which one answers the question stated above, do not guess or combine them. Instead indicate that the answer is not explicitly given in the text."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" (one subquestion within a group of related questions). '
                f'If the text gives distributions for multiple subjects, return only the distribution for "{question.group_question_option}".'
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            if question.nominal_upper_bound is not None:
                upper_bound_number = question.nominal_upper_bound
            else:
                upper_bound_number = question.upper_bound
            if question.nominal_lower_bound is not None:
                lower_bound_number = question.nominal_lower_bound
            else:
                lower_bound_number = question.lower_bound
            unit_of_measure = question.unit_of_measure
        elif isinstance(question, DateQuestion):
            upper_bound_number = question.upper_bound.date().isoformat()
            lower_bound_number = question.lower_bound.date().isoformat()
            unit_of_measure = ""
        else:
            raise ValueError()

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the number is likely not higher than {upper_bound_number} {unit_of_measure}."
        else:
            upper_bound_message = f"The outcome can not be higher than {upper_bound_number} {unit_of_measure}."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the number is likely not lower than {lower_bound_number} {unit_of_measure}."
        else:
            lower_bound_message = f"The outcome can not be lower than {lower_bound_number} {unit_of_measure}."
        return upper_bound_message, lower_bound_message

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            # TODO: add option to not affirm current parent/child forecasts, create new forecast
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            As you are given a conditional question with a parent and child, you are to only forecast the **CHILD** question, given the parent question's resolution.
            You never re-forecast the parent question under any circumstances, but you use probabilistic reasoning, strongly considering the parent question's resolution, to forecast the child question.
            """
        )


BotVersion = Literal[
    "news", "news_exa", "model_alone",
    "claude_sub", "claude_sub_exa",
    "gemini_sub", "gemini_sub_exa",
    # v2: model-written search queries + structured (JSON) forecasts
    "news_exa_v2", "claude_sub_exa_v2", "gemini_sub_exa_v2",
    # claude_sub without the prompt's "extra weight on the status quo" line
    "claude_sub_nosq",
    # v3: v2 + capped Exa snippets + focused evidence brief + de-biased superforecasting prompt
    "news_exa_v3", "claude_sub_exa_v3", "gemini_sub_exa_v3",
    # v4: 2-hop adaptive Exa search (news + general web, full snippets) + base-rate/nosq/sign-check 2-field JSON
    "news_exa_v4", "claude_sub_exa_v4", "gemini_sub_exa_v4",
]
BOT_VERSIONS: list[str] = list(get_args(BotVersion))
# Opt-in additions to a version name as "+name" (e.g. "news_exa_v2+market"):
# "market" adds the freeze-date market price to the research (backtests only).
# "+market": show the market price; "+opus": Claude Opus 5.5 in place of Sonnet 5.5.
# "+frozen": use the research stored by freeze_research.py instead of searching (backtests only).
# "+nosq": drop the yes/no prompt's "extra weight on the status quo" line.
# "+baserate": the yes/no prompt asks for a base rate before the news.
# "+critique": second adversarial pass arguing against the first forecast.
VERSION_ADDONS = ["market", "opus", "frozen", "nosq", "baserate", "critique"]
# Reasoning effort levels, added to a version name as "@level" (e.g. "news_exa@high").
LUNA_EFFORTS = ["minimal", "low", "medium", "high"]  # OpenRouter reasoning_effort
CLAUDE_EFFORTS = ["low", "medium", "high", "xhigh", "max"]  # claude --effort
AGY_EFFORTS = ["none", "low", "medium", "high", "xhigh", "max"]  # agy --effort


def split_version(version: str) -> tuple[str, str | None]:
    """"news_exa@high" -> ("news_exa", "high"); "news_exa" -> ("news_exa", None),
    which means the model's default effort. Raises ValueError for unknown names.
    A "#label" at the end only names a repeat run ("news_exa_v2#rerun1") and is ignored here."""
    name, _, effort = version.split("#")[0].partition("@")
    base, *addons = name.split("+")
    for addon in addons:
        if addon not in VERSION_ADDONS:
            raise ValueError(f"unknown addition +{addon}; choose from {VERSION_ADDONS}")
        if addon == "opus" and not base.startswith("claude_sub"):
            raise ValueError("+opus only works with the claude_sub versions")
    if base not in BOT_VERSIONS:
        raise ValueError(f"unknown bot version {base!r}; choose from {BOT_VERSIONS}")
    if effort:
        if base.startswith("claude_sub"):
            allowed = CLAUDE_EFFORTS
        elif base.startswith("gemini_sub"):
            allowed = AGY_EFFORTS
        else:
            allowed = LUNA_EFFORTS
        if effort not in allowed:
            raise ValueError(f"effort {effort!r} not available for {base}; choose from {allowed}")
    return base, effort or None


def version_arg(version: str) -> str:
    """argparse type for a bot version name: checks it, shows why if it is wrong."""
    try:
        split_version(version)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))
    return version


def make_bot(
    bot_version: str,
    publish_to_metaculus: bool,
    folder_to_save_reports_to: str | None,
) -> FallTemplateBot2026:
    """The bot's settings, in one place: main.py (live runs) and
    compare_versions.py (scoring on resolved questions) both build it here.
    bot_version is one of BOT_VERSIONS, optionally with "+addon" and "@effort"."""
    addons = bot_version.split("#")[0].partition("@")[0].split("+")[1:]
    bot_version, effort = split_version(bot_version)
    if bot_version in ("model_alone", "claude_sub", "claude_sub_nosq", "gemini_sub"):
        researcher: str | GeneralLlm = "no_research"
    elif bot_version in ("news_exa", "claude_sub_exa", "gemini_sub_exa"):
        # Exa search limited to pages published before the question date,
        # so it can be backtested without leaking the answer.
        researcher = "exa_before_date"
    elif bot_version in ("news_exa_v2", "claude_sub_exa_v2", "gemini_sub_exa_v2"):
        # The same search, but with queries the model writes.
        researcher = "exa_queries"
    elif bot_version in ("news_exa_v3", "claude_sub_exa_v3", "gemini_sub_exa_v3"):
        # v3: model-written queries + capped Exa snippets + concise evidence brief.
        researcher = "exa_queries_v3"
    elif bot_version in ("news_exa_v4", "claude_sub_exa_v4", "gemini_sub_exa_v4"):
        # v4: 2-hop adaptive Exa search (news + non-news follow-up), full snippets.
        researcher = "exa_queries_v4"
    else:
        # gpt-6-luna has no web search of its own, so research (news search)
        # uses perplexity/sonar. The package default researcher,
        # openai/gpt-4o-search-preview, is no longer served by OpenRouter.
        researcher = GeneralLlm(
            model="openrouter/perplexity/sonar",
            temperature=0.1,
            timeout=120,
            allowed_tries=2,
        )
    is_claude = bot_version.startswith("claude_sub")
    is_gemini = bot_version.startswith("gemini_sub")
    if is_claude:
        # Local testing only: Claude Sonnet 5.5 through your own Claude
        # subscription (the `claude` CLI), in place of gpt-6-luna.
        # Medium effort unless the version name says otherwise.
        effort = effort or "medium"
        cli_model = "claude-opus-5-5" if "opus" in addons else "claude-sonnet-5-5"
        claude = ClaudeCodeLlm(effort=effort, cli_model=cli_model)
        forecaster: str | GeneralLlm = claude
        helper: str | GeneralLlm = claude
    elif is_gemini:
        # Local testing only: Gemini (or other models on your account) through
        # your own Google AI / Antigravity login via the `agy` CLI.
        gemini = GeminiCliLlm(effort=effort)
        forecaster = gemini
        helper = gemini
    else:
        forecaster = GeneralLlm(
            model="openrouter/openai/gpt-6-luna",
            # OpenRouter does not list temperature as supported for
            # gpt-6-luna, so this is probably ignored.
            temperature=0.3,
            timeout=120,
            allowed_tries=2,
            **({"reasoning_effort": effort} if effort else {}),
        )
        helper = "openrouter/openai/gpt-6-luna"

    def json_llm(schema: dict, name: str, effort_override: str | None = None) -> GeneralLlm:
        """The same model as the forecaster, answering in JSON for `schema`."""
        eff = effort_override if effort_override is not None else effort
        if is_claude:
            return ClaudeCodeLlm(effort=eff, json_schema=schema, cli_model=cli_model)
        if is_gemini:
            return GeminiCliLlm(effort=eff, json_schema=schema)
        return GeneralLlm(
            model="openrouter/openai/gpt-6-luna",
            timeout=120,
            allowed_tries=2,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": name, "strict": True, "schema": schema},
            },
            **({"reasoning_effort": eff} if eff else {}),
        )

    bot = FallTemplateBot2026(
        research_reports_per_question=1,
        # One forecast per question. On the stored backtests the median of 5
        # scored within 0.007 Brier of a single forecast, for 5x the calls.
        predictions_per_research_report=1,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish_to_metaculus,
        folder_to_save_reports_to=folder_to_save_reports_to,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        # The summary is not used for forecasting (see above), only shown in
        # the report, so it would be one wasted LLM call per question.
        enable_summarize_research=False,
        llms={
            "researcher": researcher,
            "default": forecaster,
            "summarizer": helper,
            "parser": helper,
        },
    )
    if bot_version.endswith("_nosq"):
        bot.status_quo_weight = False
    if bot_version.endswith("_v2"):
        bot.json_forecaster = json_llm(FORECAST_SCHEMA, "forecast")
        bot.query_writer = json_llm(QUERIES_SCHEMA, "search_queries", effort_override="low")
    elif bot_version.endswith("_v3"):
        bot.use_v3_prompt = True
        bot.json_forecaster = json_llm(FORECAST_V3_SCHEMA, "forecast_v3")
        bot.query_writer = json_llm(QUERIES_SCHEMA, "search_queries", effort_override="low")
        if is_claude:
            bot.evidence_extractor = ClaudeCodeLlm(effort="low", cli_model=cli_model)
        elif is_gemini:
            bot.evidence_extractor = GeminiCliLlm(effort="low")
        else:
            bot.evidence_extractor = GeneralLlm(
                model="openrouter/openai/gpt-6-luna",
                temperature=0.1,
                timeout=120,
                allowed_tries=2,
            )
    elif bot_version.endswith("_v4"):
        bot.use_v4_prompt = True
        bot.json_forecaster = json_llm(FORECAST_SCHEMA, "forecast")
        bot.query_writer = json_llm(QUERIES_SCHEMA, "search_queries", effort_override="low")
    bot.show_market_price = "market" in addons
    bot.use_frozen_research = "frozen" in addons
    bot.ask_base_rate = "baserate" in addons
    bot.use_critique_pass = "critique" in addons
    if "nosq" in addons:
        bot.status_quo_weight = False
    return bot


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run the template forecasting bot")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "metaculus_cup", "test_questions"],
        default="tournament",
        help="What to forecast on (default: tournament)",
    )
    parser.add_argument(
        "--bot-version",
        type=version_arg,
        default="news",
        help="news: perplexity/sonar searches the news first (default). "
        "news_exa: Exa search, only pages published before today. "
        "news_exa_v2: model-written Exa queries + JSON binary forecast. "
        "news_exa_v3: v2 + capped Exa snippets, evidence brief, and de-biased superforecasting prompt. "
        "model_alone: no search, gpt-6-luna forecasts from what it already knows. "
        "claude_sub / claude_sub_nosq / claude_sub_exa / claude_sub_exa_v2 / claude_sub_exa_v3 / claude_sub_exa_v4: "
        "same pipelines using Claude Sonnet 5.5 through your local Claude subscription "
        "(local testing only, needs `claude auth login`). "
        "gemini_sub / gemini_sub_exa / gemini_sub_exa_v2 / gemini_sub_exa_v3 / gemini_sub_exa_v4: "
        "same pipelines using your local Google AI / Antigravity account via the `agy` CLI "
        "(local testing only; override model via AGY_MODEL). "
        f"Add @effort for a reasoning effort (luna: {', '.join(LUNA_EFFORTS)}; "
        f"claude_sub: {', '.join(CLAUDE_EFFORTS)}; gemini_sub: {', '.join(AGY_EFFORTS)}), e.g. news_exa_v3@high.",
    )
    args = parser.parse_args()
    run_mode: Literal["tournament", "metaculus_cup", "test_questions"] = args.mode
    bot_version: str = args.bot_version

    check_environment(strict=True)
    publish_to_metaculus = True
    print_startup_banner(run_mode, will_publish=publish_to_metaculus)

    template_bot = make_bot(
        bot_version,
        publish_to_metaculus=publish_to_metaculus,
        # one JSON file per run, in a folder per version; committed by the workflows
        folder_to_save_reports_to=f"forecast_logs/{bot_version}/",
    )

    # Per-mode tournament URL shown in the summary banner footer. These
    # piggyback on the forecasting_tools SDK constants and need updating
    # whenever those rotate seasons.
    TOURNAMENT_URLS = {
        "tournament": "https://www.metaculus.com/tournament/fall-futureeval-2026/",
        "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/",
        "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
    }

    # Dispatch on mode. Each branch produces a list of ForecastReport (or
    # exceptions, since return_exceptions=True) which then flows into the
    # summary printers below.
    client = MetaculusClient()
    if run_mode == "tournament":
        seasonal_tournament_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_AI_COMPETITION_ID, return_exceptions=True
            )
        )
        minibench_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_MINIBENCH_ID, return_exceptions=True
            )
        )
        forecast_reports = seasonal_tournament_reports + minibench_reports
    elif run_mode == "metaculus_cup":
        # The Metaculus Cup may be uninitialized near the start of a season
        # (Jan/May/Sep). MetaculusClient.ACX_2025_TOURNAMENT = 32564 and
        # MetaculusClient.AI_2027_TOURNAMENT_ID = "ai-2027" are also valid
        # targets here.
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        )
    elif run_mode == "test_questions":
        # The bot-testing-area tournament contains all question types and is
        # the recommended target for smoke-testing your bot.
        # https://www.metaculus.com/tournament/bot-testing-area/
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                "bot-testing-area", return_exceptions=True
            )
        )

    template_bot.log_report_summary(forecast_reports)
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=TOURNAMENT_URLS.get(run_mode),
    )
