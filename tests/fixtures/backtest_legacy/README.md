# Legacy backtest fixtures

These fixtures were generated on 2026-12-03 with the legacy probe-bench code as it stood at commit
`e82ca5f370baea531e3272e42097c1d117b13c96`. The generator, `tests/fixtures/backtest_legacy/generate.py`, was committed
in `f7f7d276` and deleted with the legacy scheduler in `71100fc6`; check out `f7f7d276` to rerun it.

The generator reuses `tests/cross_pollination_bench_fakes.py`. All model calls are local fakes; it makes no network or
model calls. It imports the legacy bench packages and is for regeneration on that legacy code only. Its fake model varies each forecast by arm, question, model and call (a
SHA-256 of those fields), so the paired differences between arms and between models are not zero and a parity test
can tell the arms apart.
The generator fixes each question's access timestamp so repeated fixture generation is byte-stable.

`cross_pollination_main/` and `prompt_trim_trimmed/` contain the same six-question manifest: two binary questions, two
multiple-choice questions, one numeric question and one discrete question. The cross-pollination directory contains
the main run's `calls.jsonl`, `run.json`, `results.json`, `paired_rows.jsonl` and `SUMMARY.md`. The prompt-trim report
stores its paired rows in `results.json`, as the legacy report format does, so it has no separate
`paired_rows.jsonl`.

The synthetic numeric and discrete questions use 21-point and 11-point grids. Saved CDFs retain their full grid
shape at those resolutions, and the reports come from the legacy report functions. The generator keeps only the latest
row for each call key, matching the legacy loader's append-only row replay rule.

The parity tests compare `results.json` and `paired_rows.jsonl`. The legacy `SUMMARY.md` can list some table rows
in a different order from one generation to the next, so it is kept for reading, not for byte comparison.

`variants/` contains three small schema examples: a manifest without `type_quota`, run model metadata without
`batch_api`, and a batch journal with an intent, rejected intent, failed batch and completed batch.
