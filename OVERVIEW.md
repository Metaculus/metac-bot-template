# Project overview

An LLM bot that answers yes/no forecasting questions ("Will X happen by date Y?") with a probability and its reasons. It is built on the [Metaculus template bot](https://github.com/Metaculus/metac-bot-template). This page sums up what we built, how we tested it, and what we found. Each choice and its reasons are in [DECISIONS.md](DECISIONS.md).

## How the bot works

1. **Write searches.** The model reads the question and writes 3 short news search queries.
2. **Search the news.** [Exa](https://exa.ai) returns articles published *before* the question's date, from the year before it. Our own checks drop pages with no date, pages with impossible dates, and pages that show news from after the cutoff.
3. **Forecast.** The model reads the question, its resolution criteria and the articles, reasons about them, and answers in JSON: its reasoning, then a probability.
4. **Clamp.** The probability is kept between 1% and 99%.

The forecaster is gpt-6-luna through OpenRouter. For local tests, the same pipeline can use Claude Sonnet 5.5 or Opus 5.5 through a Claude subscription.

## Versions

Each version adds one thing to the one before, so a backtest shows what each step is worth.

| Version | What it adds |
|---|---|
| `model_alone` | The model on its own, with no search. |
| `news` | News search through Perplexity. The template's default, but it can't be backtested: its date filter leaked results from after the cutoff. |
| `news_exa` | News search through Exa, only articles from before the question's date, plus our own leak checks. |
| `news_exa_v2` | The model writes its own search queries, and answers in JSON instead of free text. One forecast per question, no research summary. |
| `claude_sub`, `claude_sub_exa`, `claude_sub_exa_v2` | The same as above with Claude Sonnet 5.5, for local tests only. |

Options can be added to a version name: `+opus` (Claude Opus 5.5 in place of Sonnet), `+market` (show the bot the market price; backtests only), `@high` (reasoning effort), `+frozen` (read stored research instead of searching; see below), `+nosq` (drop the prompt's line about weighting the status quo), `+baserate` (ask for a base rate before the news), and `#rerun1` (a repeat run, stored apart).

## How we tested

- **Only questions that resolved after the model's training.** Questions come from [ForecastBench](https://www.forecastbench.org) sets frozen after 22 September 2026, the release date of gpt-6-luna. Claude's training data ends in June 2026. So no model can already know the answers.
- **News only from before the question's date.** See step 2 above.
- **A balanced question set.** Our first test set (50 questions from one October set) was mostly elections from one night that moved together. We built our own set ([`build_balanced_set.py`](build_balanced_set.py)): one question per event, questions the market already saw as settled left out, and a fixed number per topic. It is split into a **dev set of 40 questions** to try ideas on, and a **test set of 80** scored once at the end.
- **Score.** The Brier score: the squared gap between the forecast and what happened, averaged over questions. 0 is perfect, always saying 50% scores 0.250, and lower is better. Differences come with a 95% confidence interval from a paired bootstrap (5,000 resamples).
- **Baselines.** Always saying 50%, and the prediction market's price on the question's date. The market is a strong baseline: many people with money at stake.

Run it yourself with `uv run python compare_versions.py --question-set balanced --split dev --n all --versions news_exa_v2`.

## Results

### Test set (80 questions, scored once)

| Version | Brier |
|---|---|
| Market | 0.160 |
| **`news_exa_v2` (luna)** | **0.170** |
| Always 50% | 0.250 |

- **Against always 50%: −0.080, CI [−0.121, −0.037].** A clear, significant gain.
- **Against the market: +0.010, CI [−0.024, +0.046].** As good as the market within noise, not better.

| Topic | Questions | Market | `news_exa_v2` |
|---|---|---|---|
| Other | 12 | 0.197 | **0.102** |
| Sports | 12 | 0.138 | **0.122** |
| World | 12 | 0.140 | 0.147 |
| Politics | 20 | 0.169 | 0.205 |
| Entertainment | 12 | 0.103 | 0.169 |
| Economy | 12 | 0.202 | 0.251 |

### Dev set (40 questions): what each step was worth

| Version | Brier |
|---|---|
| `claude_sub_exa_v2+opus` (Opus 5.5) | 0.189 |
| Market | 0.192 |
| `news_exa_v2+market` | 0.198 |
| `news_exa_v2`, run 1 | 0.204 |
| `news_exa_v2`, run 2 (same version again) | 0.227 |
| `claude_sub_exa_v2` (Sonnet 5.5) | 0.227 |
| Always 50% | 0.250 |
| `news_exa_v2@high` | 0.255 |
| `model_alone` | 0.274 |

What we learned:

- **News search is the change that clearly works.** Without it, the model does worse than always saying 50%; with it, it comes close to the market.
- **The same version can score 0.204 or 0.227.** Each run writes different search queries, so it reads different articles. On 40 questions, gaps under about 0.03 are noise, which covers most of the other changes. This is why we stopped tuning on dev and kept the test set for one final score.
- **A stronger model helped the most of anything after news,** but not significantly: Opus 5.5 scored 0.189. It runs on a Claude subscription, which the live bot can't use.
- **What didn't help:** pulling extreme forecasts toward 50%, higher reasoning effort, and showing the bot the market price (it mostly copied the price and added nothing).

### Prompt tests with frozen research (dev set, 40 questions)

Searching again on every run made scores move by up to 0.03, too much to compare prompts on 40 questions. [`freeze_research.py`](freeze_research.py) stores one research report per dev question, taken from an earlier `claude_sub_exa_v2` run, so every version reads exactly the same articles ($0 in search fees). Each version was run twice, with Sonnet 5.5 through a Claude subscription.

| Version | Run 1 | Run 2 | Against baseline (both runs, ± standard error) |
|---|---|---|---|
| `claude_sub_exa_v2+frozen` (baseline) | 0.224 | 0.223 | |
| `+nosq` (no status-quo line) | 0.204 | 0.203 | −0.020 ± 0.011 |
| `+baserate` (base rate first) | 0.219 | 0.224 | −0.003 ± 0.007 |

- **Freezing the research works.** The same version now scores within 0.005 from run to run, against 0.023 before, so prompt changes can be measured on the dev set.
- **Dropping the status-quo line looks like the best prompt change so far on Sonnet 5.5,** better by the same amount in both runs. It is just under 2 standard errors, on the same 40 questions both times, so it is not adopted yet. Without search the line made no difference (October set, see DECISIONS.md), which suggests it mainly makes Sonnet discount news it has found.
- **Asking for a base rate first did not help.**

We then ran the same frozen-research protocol (2 runs each) on `gpt-6-luna`, adding an adversarial second pass (`+critique`):

| Version (`gpt-6-luna`, frozen research) | Run 1 | Run 2 | Against baseline (both runs, ± standard error) |
|---|---|---|---|
| `news_exa_v2+frozen` (baseline) | 0.222 | 0.209 | |
| `+critique` (adversarial second pass) | 0.231 | 0.219 | +0.010 ± 0.015 |
| `+nosq` (no status-quo line) | 0.230 | 0.229 | +0.014 ± 0.013 |

- **`+nosq` is model-dependent:** it helped Sonnet 5.5 (−0.020) but hurt `gpt-6-luna` (+0.014, ECE 0.103 → 0.150) because Luna already overreacts to headlines.
- **The adversarial second pass (`+critique`) did not help on `gpt-6-luna`:** Pass 2 moved 60/80 forecasts, 50 of them simply toward 50%, hurting more often than helping (23 helped vs. 37 hurt) at 2× LLM cost.

## Cost per question

The model's cost is the average tracked cost of the stored forecasts. Search uses Exa's prices since 3 March 2026: $0.007 per search with up to 10 results (text and highlights included), plus $0.001 per extra result ([pricing](https://exa.ai/docs/reference/pricing)).

| Version | Model (gpt-6-luna) | Search | Total per question | 1,000 questions |
|---|---|---|---|---|
| `model_alone` | $0.005 | none | $0.005 | $5 |
| `news_exa` | $0.016 | 1 search, 15 results: $0.012 | $0.028 | $28 |
| `news_exa_v2` | $0.004 | 3 searches, 8 results each: $0.021 | $0.025 | $25 |
| `claude_sub*` | $0 on top of a Claude subscription | as above, or $0 with `+frozen` | | |

- **Search is most of the cost.** For `news_exa_v2` it is about 85%: three searches cost five times the model.
- **`news_exa` costs more for the model** because its stored forecasts are medians of 5 (made before the change to 1 forecast; see DECISIONS.md).
- **For the analyst in the brief,** forecasting 1,000 questions with the best tested version costs about $25 and needs no human time. Making one forecast takes under a minute.
- Search costs are worked out from Exa's price list, not from our bill; the Exa dashboard shows the real total.

## Related work

What other forecasting bots rely on, and how it shaped ours:

- **Halawi et al. (2024), [Approaching Human-Level Forecasting with Language Models](https://arxiv.org/abs/2402.18563)** (NeurIPS 2024). The model writes search queries, retrieves news from before the question's date, summarizes the most relevant articles, makes several forecasts and averages them. It came close to the human crowd. We took the model-written queries (v2). Averaging several forecasts didn't help us: the median of 5 scored within 0.007 of a single forecast.
- **Schoenegger et al. (2024), [Wisdom of the Silicon Crowd](https://arxiv.org/abs/2402.19379)** (*Science Advances*). An average of 12 LLMs was as accurate as 925 human forecasters on 31 questions. Shown the human median, the models improved, but simply averaging human and model forecasts did better still. Our `+market` test agrees: shown the market price, our bot mostly copied it.
- **Karger et al. (2025), [ForecastBench](https://arxiv.org/abs/2409.19839)** (ICLR 2025). A benchmark whose questions are about events still in the future, so they can't be in training data; superforecasters beat the best LLMs. All our questions come from its question sets.
- **Paleka et al. (2025), [Pitfalls in Evaluating Language Model Forecasters](https://arxiv.org/abs/2506.00723)**. Backtests leak the future in ways that are easy to miss, above all through wrong dates on documents, and small question sets with correlated questions mislead. We hit both: Exa returned misdated and updated pages (three leak checks, see DECISIONS.md), and our first test set was mostly elections from one night (the balanced set).
- **Metaculus, [FutureEval Summer 2026 results](https://www.lesswrong.com/posts/aE2tGcQ3gxgWRjkvf/futureeval-summer-2026-results-pros-beat-bots-gap-remains)**. In the bot tournament we would enter, 282 bots played on 326 questions; professional forecasters were still ahead, but not significantly. Metaculus finds that the underlying model matters more than the scaffolding around it, as in our test where Opus 5.5 gained more than any prompt or pipeline change.

## Where the bot goes wrong

The bot misjudges how much to trust the news, in both directions:

- **It overreacts.** Iran–Oman Hormuz agreement: bot 72%, market 34%, resolved No.
- **It doubts things that then happen.** Florida Amendment 3: bot 12%, market 40%, resolved Yes. Grammy nomination for Dandelion: bot 30%, market 63%, resolved Yes.

## Live entry

The GitHub Actions workflow runs `main.py` every 20 minutes with the default version, `news` (Perplexity search). That is not the version we backtested.

## Next steps

- **Prompt tuning.** Dropping the status-quo line (`+nosq`) helped Sonnet 5.5 (−0.020) but hurt `gpt-6-luna` (+0.014); a base rate first (`+baserate`) and an adversarial second pass (`+critique`) did not help. Prompt gains appear model-dependent and smaller than upgrading the forecaster model.
- **Test changes fairly.** Try them on the dev set with frozen research (`+frozen`), and run each version at least twice (`#rerun1`). The test set has been scored once and shouldn't be tuned on.
- **Other ideas:** filter search results for relevance; average several runs; use a stronger model through OpenRouter for the live bot.
