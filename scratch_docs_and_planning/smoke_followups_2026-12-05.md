# Smoke follow-ups, 2026-12-05

Repo metaculus-bot, branch prompt-cleanup-ablations-bench (PR 89). Source: the paid Actions smoke run 47547060644
(logs in ~/logs/smoke_47547060644/). Operator asks (2026-12-05): an out-of-credit AskNews should say so and disable
itself so the agent takes another path; avoid rate limits (Wikipedia 429 seen); expected errors are not degradations,
unexpected ones still are; the bot should read image links cited as resolution sources.

## WI-1 AskNews out of credits is an expected state (Codex job A)
- AskNews answers "402001 - Your wallet balance is depleted" when the monthly wallet is empty; it resets monthly and the
  operator considers it fine. Detect exactly that response (the 402001 code / wallet-depleted message), nothing broader.
- On first detection set a process-wide flag beside the existing process-wide AskNews state in research/providers.py,
  and log once a NEW marker ASKNEWS_OUT_OF_CREDITS (spec in scripts/telemetry/markers.py and docs/telemetry_markers.md).
- After that, the AskNews provider returns at once: no 10.1 s phase waits, no retries, "" plus a loss token saying out
  of credits; provider diagnostics read "asknews: disabled (out of credits)".
- The research loop: if the flag is set when the loop builds its tool list, search_news is not offered; if it trips
  mid-loop, search_news returns a plain message that AskNews is out of credits for this month and search_news is
  disabled for the rest of the run, so use search_web. Not counted as a tool error.
- Not alertable, not a research_provider_failure, not a run_status cause; it is an expected note (WI-2). Every other
  AskNews error keeps its current alerting.

## WI-2 Expected source losses are notes, not degradations (Codex job A)
- run_status today records every lost resolution-source token as a provider_failure cause, so a site refusing us makes
  the job summary say "Degraded". Split losses into expected and unexpected.
- Expected (a site's choice or content, nothing we can fix): blocked by the site (401/403/451, bot walls), robots
  disallow, page fetched but does not address the question (no_resolving_content/not_addressed), stale archive capture,
  404 not found, and AskNews out of credits.
- Unexpected (still causes, still flagged): 429 rate limits (we should be polite enough never to hit them), 5xx,
  transport errors and timeouts, undecodable bodies, exceptions in our code, provider API failures, and any token not
  in the expected list (unknown defaults to unexpected).
- status.json gains an additive "expected" list (schema stays backward compatible); scripts/forecast_run_summary.py
  renders it as one informational line, never as a Cause, and outcome stays clean when only expected losses occurred.
- Exit-code (alertable) behaviour changes only where an expected loss was counted; nothing unexpected becomes silent.

## WI-3 Resolution-source images are read (Codex job B)
- Today resolution_source declines images (status unsupported_type, reason image_needs_reader); only the research loop
  can view images. Give resolution_source the same pixels: normalize with research/image_assets.py (the loop's
  normalizer, 2048 px long edge / 2 MP) and read them with the page digest extractor (PAGE_DIGEST_EXTRACTOR_MODEL,
  openrouter/openai/gpt-6-luna, image input listed by OpenRouter's model catalogue 2026-12-05), asking for what the image
  shows that bears on the question's resolution. The text enters the Resolution Source Snapshot like a page digest.
- Size: no new resize constant. Providers downscale to their own optimum (OpenAI to a 768 px short side, Claude to a
  1568 px long edge), so shrinking further to 1024 px would only cost legibility on wide charts.
- Spend is the shared key like every other page_digest_extractor call (fractions of a cent per image).

## WI-4 Wikimedia User-Agent (Codex job C; operator approved the public repo URL as contact, 2026-12-05)
- Wikimedia enforces global rate limits since 2026; browser-like and generic User-Agents get the lowest tier, a
  policy-compliant UA (client name, version, contact URL or email) a higher one. Our fetch sends a Safari UA. Send a
  compliant UA to Wikimedia hosts only: "nostreambot-metaculus-bot/1.0 (https://github.com/No-Stream/nostreambot-metaculus-bot)"
  plus the HTTP library token, on every transport that can dial a Wikimedia host (direct, impersonated, rendered).

## WI-5 Opus effort medium -> high (operator approved 2026-12-05; done by the lead)
- GAP_FILL_V2 driver effort and OPUS_FORECASTER effort. Estimated +$0.15 to $0.30 per question.

## WI-6 Resolution-source images go to the Opus loop as pixels (after job B lands)
- The loop already views images (view_image; fetch/read_document of an image URL deliver pixels through
  research/agentic/image_messages.py). Resolution-source images found before the loop starts are attached to the
  loop's first driver request through that same image-reference mechanism, so Opus sees the literal image without
  spending a tool call. The Luna digest from WI-3 stays: Astra and Sol only read text, and it covers runs where the
  loop is skipped (fast path). Cost: one image is roughly 1,600 input tokens to Opus, about $0.01 once, then cache reads.

## WI-7 Image leads cover unlabelled charts (after WI-6 lands)
- research/image_leads.py lists at most GAP_FILL_IMAGE_MAX_LEADS = 3 images per fetched page, and only those in a
  captioned <figure> or with descriptive alt text. Raise the cap to 8 and also list large unlabelled images, judged by
  the page's own width/height attributes and an informative filename; icons, logos, avatars, sprites and tracking pixels
  stay out. Each lead keeps URL, filename, alt and caption, marked as untrusted metadata with pixels not read.

## WI-8 view_image takes several images in one call (after WI-6 lands)
- Operator, 2026-12-05: images are token-heavy, so ordinary page images are never read by default; the loop sees image
  leads and chooses. Make following up cheap in steps: view_image accepts a list of up to a named constant (4) entries,
  each a URL with an optional crop, delivered in one tool reply through the existing image-reference path. Update
  VIEW_IMAGE_DESCRIPTION and the parameter schema; the single-URL form goes (one input format).

## Done criteria
- Targeted tests while building; make lint, typecheck, lint_imports, format check, then make test once. Behavioural
  tests only (no wording pins). Commit by path, push the branch.
