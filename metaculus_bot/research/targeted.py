"""Targeted research pipeline for conditional stacking.

When base forecaster models disagree significantly, this module:
1. Extracts the crux of disagreement using a cheap analyzer model.
2. Runs a targeted web search via OpenAI native search to resolve it.

"""

import logging

from forecasting_tools import GeneralLlm

from metaculus_bot.constants import CRUX_SOFT_DEADLINE, NATIVE_SEARCH_WALL_TIMEOUT
from metaculus_bot.llm_retry import invoke_with_broad_retry, invoke_with_transient_retry
from metaculus_bot.prompts import disagreement_crux_prompt, targeted_search_prompt
from metaculus_bot.research.providers import build_native_search_llm

logger = logging.getLogger(__name__)


async def extract_disagreement_crux(
    analyzer_llm: GeneralLlm,
    question_text: str,
    base_prediction_texts: list[str],
) -> str:
    """Identify the core factual disagreement across base forecaster analyses.

    Args:
        analyzer_llm: A cheap, low-effort model used for extraction only (the
            DISAGREEMENT_ANALYZER_LLM slot in llm_configs.py).
        question_text: The full question text being forecasted.
        base_prediction_texts: Reasoning texts from base models (already stripped of model tags).

    Returns:
        A short string describing the factual crux of disagreement.
    """
    prompt = disagreement_crux_prompt(question_text, base_prediction_texts)
    logger.info(f"Extracting disagreement crux from {len(base_prediction_texts)} forecaster analyses")
    # A 30s-gated retry on an allowed_tries=1 analyzer. See docs/research.md "v1 implementation notes".
    crux = await invoke_with_broad_retry(
        lambda: analyzer_llm.invoke(prompt), wall_timeout=CRUX_SOFT_DEADLINE, label="disagreement_crux"
    )
    logger.info(f"Disagreement crux extracted: {len(crux)} chars")
    return crux


async def run_targeted_search(crux: str, question_text: str, *, is_benchmarking: bool = False) -> str:
    """Run a targeted web search to resolve a specific factual disagreement.

    Uses OpenAI native web search via OpenRouter (`build_native_search_llm`) to
    find current, authoritative information about the identified crux.

    Args:
        crux: The factual question(s) driving forecaster disagreement.
        question_text: The full question text being forecasted.
        is_benchmarking: If True, excludes prediction market data to avoid data leakage.

    Returns:
        Search results with inline citations addressing the crux.
    """
    llm = build_native_search_llm(role="targeted_search")
    prompt = targeted_search_prompt(crux, question_text, is_benchmarking=is_benchmarking)
    logger.info(
        f"Running targeted search via {llm.model} for crux: "
        f"{crux[:100]}..."  # HARNESS-SCAN-EXEMPT-subsampling: a log-line preview, not a data reduction
    )
    # The wall is the hard cap; litellm's per-request timeout is not. See docs/research.md "v1 implementation notes".
    result = await invoke_with_transient_retry(
        lambda: llm.invoke(prompt), wall_timeout=NATIVE_SEARCH_WALL_TIMEOUT, label="targeted_search"
    )
    logger.info(f"Targeted search complete: {len(result)} chars")
    return result
