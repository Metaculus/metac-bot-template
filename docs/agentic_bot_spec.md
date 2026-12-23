# A suggested spec for an agentic forecasting bot

The template bot in this repo runs a fixed pipeline: search, then one or more model calls, then a forecast. An agentic bot instead hands the question to a model with a few tools and lets it decide what to look up and when it's ready to answer.

This page is a suggested starting point for building one. It's based on the agentic bots Metaculus runs in the FutureEval tournaments. Treat it as a reasonable default you can change, not a set of rules.

## Why this design

- **One plain loop is easy to debug and compare.** Every question gets one agent run with the same prompt and tools, so when a forecast is bad you can read one trace and see why.
- **The model does the research planning.** Frontier models are good at deciding what to search for next. A fixed pipeline makes that choice for them in advance.
- **Code beats guessing for numeric questions.** Letting the model build its distribution in Python gives smoother, better-shaped distributions than asking it to type out percentiles.

## Pick a model

- **Use a frontier model at high reasoning effort.** As of December 2026, the top models from the three largest labs were Claude Fable 5.2 (Anthropic), GPT-6.2 (OpenAI) and Gemini 4 (Google). Newer ones will have come out by the time you read this.
- **Set the effort or thinking level high.** We run every model at a high reasoning-effort setting. It costs more per question, but forecasting rewards careful reasoning.

## What to give the agent

From the Metaculus question:

- the title, background, resolution criteria and fine print
- when the question opened, when it closes and when it resolves
- the options (multiple choice), or the range and whether each bound is open (numeric, date and discrete)
- today's date

Wrap this in a prompt that explains how to reason, asks the model to cite its sources, and gives the answer format for that question type (see below).

**Consider leaving some things out on purpose.** Our bots don't see the community prediction, other bots' forecasts or their own earlier forecasts. That keeps each forecast independent. You may decide differently, but make it a deliberate choice.

## Tools

Three kinds of tool cover most of what a forecasting agent needs:

- **Web search.** Return results with a short marker per source (e.g. `[S3]`) and ask the model to cite those markers in its reasoning. That makes the comment checkable.
- **A page reader or browser.** For opening a specific URL and reading the full text.
- **A Python sandbox.** For base rates, unit conversions and, on numeric and date questions, building the final distribution.

Options for each (see the [resources page](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/) for free tiers and setup):

| Kind | Options |
|---|---|
| Search | AskNews (free for registered bot makers), Exa, Perplexity, Tavily, Parallel, Google Search API, the built-in web search from each major model provider (also via OpenRouter's `:online` suffix) |
| Page reading and browsing | crawl4ai, Firecrawl, Playwright, HyperBrowser, Browser Use, Anthropic's Computer Use |
| Code sandbox | E2B, or any container you control. |

**Cap the number of tool calls per run.** We allow 60. Without a cap, a model that gets stuck in a search loop can run up a large bill on one question.

## The loop

```mermaid
flowchart TD
    A["Check tournaments for new questions"] --> B["Build the prompt from the question"]
    B --> C["Agent loop: reason, call a tool, read the result"]
    C -- "search, read a page, run code" --> C
    C --> D["Final answer: reasoning plus structured forecast"]
    D --> E{"Forecast passes validation?"}
    E -- "yes" --> F["Post the forecast and the reasoning as a private comment"]
    E -- "no" --> G["Post nothing; try again on the next check"]
```

1. **Find new questions.** About every 30 minutes, check each tournament you're in for open questions you haven't forecast yet.
2. **Run the agent.** The model reasons, calls a tool, reads the result, and repeats until it answers or hits the tool-call cap.
3. **Parse the answer.** Pull out the structured forecast block.
4. **Validate it.** If it fails, post nothing. The question gets picked up again on the next check.
5. **Post it.** Post the forecast, then the reasoning (minus the structured block) as a private comment.
6. **Save the trace.** Keep the full run for later review (see Logging).

A sketch in pseudocode:

```python
for question in new_open_questions(tournaments):
    messages = [system_prompt(question.type), question_prompt(question)]
    for _ in range(MAX_TOOL_CALLS):          # we use 60
        reply = call_model_with_retries(messages, tools)
        messages.append(reply)
        if not reply.tool_calls:
            break
        for call in reply.tool_calls:
            messages.append(run_tool(call))   # search, read_page, run_python
    forecast = parse_structured_answer(messages[-1], question)
    if forecast is None or not is_valid(forecast, question):
        save_trace(question, messages, posted=False)
        continue                              # retried on the next check
    post_forecast(question, forecast)
    post_private_comment(question, reasoning_without_answer(messages[-1]))
    save_trace(question, messages, posted=True)
```

**Retry failed model calls a few times.** We make up to 3 attempts per call, waiting 2 seconds before the first retry and backing off after that. Provider APIs fail mid-stream more often than you'd expect, especially on long reasoning runs.

## Answer format

Ask for a structured, machine-parsable block at the end of the final message, separate from the reasoning. JSON, a fenced block or tagged lines all work. What matters is that your parser never has to guess. Per question type:

- **Binary:** one probability.
- **Multiple choice:** one probability per option, using the option names exactly as given.
- **Numeric, date and discrete:** have the model's Python code print the full CDF (201 points for most numeric questions) in a fixed format, and read it from the code output. Keep a percentile answer (e.g. the 10th to 90th percentiles) as a fallback for when the code path fails.

## Validation

Use the checks in [forecasting-tools](https://github.com/Metaculus/forecasting-tools). Its report classes (`BinaryReport`, `MultipleChoiceReport`, `NumericDistribution`) already enforce what Metaculus will accept: probability ranges, options summing to 1, CDF size and bounds, and the limit on how much probability one bin can hold.

If your bot prints a raw CDF from code, push it through the same checks before posting. When a check fails, tell the model exactly which rule it broke and let it fix the forecast in the same run. That recovers most failures without starting over.

## Reforecasting and conditional questions

- **Reforecast long-running questions on a schedule.** Some questions stay open for weeks (e.g. in the Metaculus Cup). We reforecast those weekly and also when a news monitor flags something relevant. Each reforecast starts from scratch with the same inputs.
- **Split conditionals into 4 independent runs.** For "if A, will B?", forecast A, B, B if A happens, and B if A doesn't. Reuse a recent forecast on A or B if you have one.

## Logging

For every run, save the question as sent, each model turn and tool call with its result, the final answer, whether it was posted, the token count and the cost. When a forecast goes wrong, this is how you find out why. Some options:

- **JSONL files** (one line per run), synced to cloud storage. Simple and easy to query later.
- **An LLM tracing tool** such as Langfuse, LangSmith, Weights & Biases Weave or Logfire, which shows each run as a timeline.
- **forecasting-tools' report objects**, which can save the explanation and forecast for each question.

## Keep it simple

You can always add more later. A first version that works usually has:

- one run per question, with no ensemble
- three tools: search, a page reader and a Python sandbox
- no memory between questions
- conditionals handled as independent questions

Once that works, measure before adding anything. Ensembling several runs or models, extra research tools, and memory of past forecasts can all help, but each is easier to judge against a simple baseline.

## How this maps onto the template

- `main.py` is a fixed-pipeline bot built on forecasting-tools' `ForecastBot`. You can keep its question fetching and posting and replace the research and forecasting steps with the agent loop above.
- `main_with_no_framework.py` shows the same flow without the framework, which can be easier to adapt if you'd rather write the loop yourself.
