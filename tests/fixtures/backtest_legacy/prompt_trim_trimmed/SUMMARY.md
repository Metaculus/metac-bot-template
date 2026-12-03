# Prompt-trim bench report

Effect sign: trimmed minus current (positive = trimmed better).

## Comparison by model

| Model | Paired | Mean difference | Difference by type | Mean peer points | Binary Brier | Binary forecast minus yes rate | MC resolved probability | Continuous 80% coverage | Completion tokens | Reasoning tokens | Movement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| haiku | 6 | 4.531 | {"binary":{"mean_difference":42.66561238459805,"n":2},"discrete":{"mean_difference":0.0,"n":1},"multiple_choice":{"mean_difference":-22.514080261716256,"n":2},"numeric":{"mean_difference":-13.119370397676084,"n":1}} | {"current":-266.17543495924235,"trimmed":-261.6448193178944} | {"current":0.325217565,"trimmed":0.114451325} | {"current":0.14579999999999993,"trimmed":0.02794999999999992} | {"current":0.35179220999156724,"trimmed":0.2603499601834432} | {"current":0.5,"trimmed":0.5} | {"current":300.0,"trimmed":300.0} | {"current":200.0,"trimmed":200.0} | {"binary_signed_shift_percentage_points":{"mean":-11.785000000000007,"median":-11.785000000000007,"n":2},"current_draw_1_vs_draw_2":{"mean":17.90358443184667,"median":13.542772322782596,"n":6},"trimmed_vs_current_draw_1":{"mean":19.444155093097958,"median":21.703643808113046,"n":6}} |
| deepseek | 6 | 0.468 | {"binary":{"mean_difference":72.18286656246939,"n":2},"discrete":{"mean_difference":0.0,"n":1},"multiple_choice":{"mean_difference":-67.8716370464038,"n":2},"numeric":{"mean_difference":-5.814420963177936,"n":1}} | {"current":-255.34024330769932,"trimmed":-254.87223696287379} | {"current":0.30657572499999997,"trimmed":0.01662554} | {"current":-0.16259999999999997,"trimmed":0.020499999999999963} | {"current":0.4499315585505882,"trimmed":0.23468585104685746} | {"current":0.5,"trimmed":0.5} | {"current":300.0,"trimmed":300.0} | {"current":200.0,"trimmed":200.0} | {"binary_signed_shift_percentage_points":{"mean":18.309999999999995,"median":18.309999999999995,"n":2},"current_draw_1_vs_draw_2":{"mean":17.63298485002835,"median":10.361694129302311,"n":6},"trimmed_vs_current_draw_1":{"mean":21.388472252584535,"median":13.661250229338325,"n":6}} |
| glm | 6 | 14.66 | {"binary":{"mean_difference":-0.37793200559674034,"n":2},"discrete":{"mean_difference":0.0,"n":1},"multiple_choice":{"mean_difference":45.59848931439989,"n":2},"numeric":{"mean_difference":-2.4728525505248022,"n":1}} | {"current":-271.9150075069089,"trimmed":-257.25363049572866} | {"current":0.35647051750000003,"trimmed":0.34445645} | {"current":-0.07017500000000004,"trimmed":-0.3539} | {"current":0.31456607804243364,"trimmed":0.4678505458956441} | {"current":0.5,"trimmed":0.5} | {"current":300.0,"trimmed":300.0} | {"current":200.0,"trimmed":200.0} | {"binary_signed_shift_percentage_points":{"mean":-28.372499999999995,"median":-28.372499999999995,"n":2},"current_draw_1_vs_draw_2":{"mean":24.237666555361596,"median":19.518694218215366,"n":6},"trimmed_vs_current_draw_1":{"mean":22.06809318929787,"median":11.243521737701869,"n":6}} |
| ensemble_mean | 6 | 7.325 | {"binary":{"mean_difference":39.57180563798292,"n":2},"discrete":{"mean_difference":0.0,"n":1},"multiple_choice":{"mean_difference":-14.010318693347815,"n":2},"numeric":{"mean_difference":-7.171899588143981,"n":1}} | {"current":-259.0578183459063,"trimmed":-251.7326392957186} | {"current":0.28886804916666664,"trimmed":0.10701508055555553} | {"current":-0.028991666666666693,"trimmed":-0.10181666666666667} | {"current":0.3720966155281964,"trimmed":0.3209621190419816} | {"current":0.5,"trimmed":0.5} | {"current":900.0,"trimmed":900.0} | {"current":600.0,"trimmed":600.0} | {"binary_signed_shift_percentage_points":{"mean":-7.282499999999998,"median":-7.282499999999998,"n":2},"current_draw_1_vs_draw_2":{"mean":12.049351789940928,"median":10.77071154958762,"n":6},"trimmed_vs_current_draw_1":{"mean":14.550764003380065,"median":10.014213746522024,"n":6}} |

## Tail behaviour

Rates count individual scored forecasts or paired questions beyond 30 or 50 peer points. Intervals use an event-level Bayesian bootstrap.

| Scope | Measure | Count | N | Rate or difference | 90% interval |
| --- | --- | --- | --- | --- | --- |
| Pooled across models | current forecasts below_-30 | 12 | 36 | 0.3333 | — |
| Pooled across models | current forecasts above_30 | 6 | 36 | 0.1667 | — |
| Pooled across models | current forecasts below_-50 | 11 | 36 | 0.3056 | — |
| Pooled across models | current forecasts above_50 | 2 | 36 | 0.05556 | — |
| Pooled across models | trimmed forecasts below_-30 | 6 | 18 | 0.3333 | — |
| Pooled across models | trimmed forecasts above_30 | 5 | 18 | 0.2778 | — |
| Pooled across models | trimmed forecasts below_-50 | 6 | 18 | 0.3333 | — |
| Pooled across models | trimmed forecasts above_50 | 3 | 18 | 0.1667 | — |
| Pooled across models | trimmed_minus_current_draw_1 below_-30 | 5 | 18 | 0.2778 | — |
| Pooled across models | trimmed_minus_current_draw_1 above_30 | 5 | 18 | 0.2778 | — |
| Pooled across models | trimmed_minus_current_draw_1 below_-50 | 4 | 18 | 0.2222 | — |
| Pooled across models | trimmed_minus_current_draw_1 above_50 | 5 | 18 | 0.2778 | — |
| Pooled across models | current_draw_2_minus_draw_1 below_-30 | 4 | 18 | 0.2222 | — |
| Pooled across models | current_draw_2_minus_draw_1 above_30 | 5 | 18 | 0.2778 | — |
| Pooled across models | current_draw_2_minus_draw_1 below_-50 | 3 | 18 | 0.1667 | — |
| Pooled across models | current_draw_2_minus_draw_1 above_50 | 3 | 18 | 0.1667 | — |
| Pooled across models | trimmed minus current forecasts below_-30 |  |  | 0 | [-0.12140347158318728,0.09092065366259679] |
| Pooled across models | trimmed minus current forecasts above_30 |  |  | 0.1111 | [-0.01648488207665881,0.2640488569061315] |
| Pooled across models | trimmed minus current forecasts below_-50 |  |  | 0.02778 | [-0.10313323645521424,0.11960721237646042] |
| Pooled across models | trimmed minus current forecasts above_50 |  |  | 0.1111 | [0.02214626844766841,0.2527411884615667] |
| Pooled across models | swing rate minus reference below_-30 |  |  | 0.05556 | [-0.09440681979282113,0.19521577175660593] |
| Pooled across models | swing rate minus reference above_30 |  |  | 0 | [0.0,0.0] |
| Pooled across models | swing rate minus reference below_-50 |  |  | 0.05556 | [-0.0944068197928211,0.19521577175660587] |
| Pooled across models | swing rate minus reference above_50 |  |  | 0.1111 | [0.024873004861683465,0.21936477700771018] |
| haiku | current forecasts below_-30 | 4 | 12 | 0.3333 | — |
| haiku | current forecasts above_30 | 2 | 12 | 0.1667 | — |
| haiku | current forecasts below_-50 | 4 | 12 | 0.3333 | — |
| haiku | current forecasts above_50 | 1 | 12 | 0.08333 | — |
| haiku | trimmed forecasts below_-30 | 2 | 6 | 0.3333 | — |
| haiku | trimmed forecasts above_30 | 1 | 6 | 0.1667 | — |
| haiku | trimmed forecasts below_-50 | 2 | 6 | 0.3333 | — |
| haiku | trimmed forecasts above_50 | 0 | 6 | 0 | — |
| haiku | trimmed_minus_current_draw_1 below_-30 | 2 | 6 | 0.3333 | — |
| haiku | trimmed_minus_current_draw_1 above_30 | 2 | 6 | 0.3333 | — |
| haiku | trimmed_minus_current_draw_1 below_-50 | 1 | 6 | 0.1667 | — |
| haiku | trimmed_minus_current_draw_1 above_50 | 2 | 6 | 0.3333 | — |
| haiku | current_draw_2_minus_draw_1 below_-30 | 2 | 6 | 0.3333 | — |
| haiku | current_draw_2_minus_draw_1 above_30 | 2 | 6 | 0.3333 | — |
| haiku | current_draw_2_minus_draw_1 below_-50 | 1 | 6 | 0.1667 | — |
| haiku | current_draw_2_minus_draw_1 above_50 | 1 | 6 | 0.1667 | — |
| haiku | trimmed minus current forecasts below_-30 |  |  | 0 | [-0.188269034453299,0.18645866596568378] |
| haiku | trimmed minus current forecasts above_30 |  |  | 0 | [-0.17870489562769135,0.1817633964759955] |
| haiku | trimmed minus current forecasts below_-50 |  |  | 0 | [-0.188269034453299,0.18645866596568378] |
| haiku | trimmed minus current forecasts above_50 |  |  | -0.08333 | [-0.22300339904344121,-0.005072016225067451] |
| haiku | swing rate minus reference below_-30 |  |  | 0 | [0.0,0.0] |
| haiku | swing rate minus reference above_30 |  |  | 0 | [0.0,0.0] |
| haiku | swing rate minus reference below_-50 |  |  | 0 | [0.0,0.0] |
| haiku | swing rate minus reference above_50 |  |  | 0.1667 | [0.010354807213159407,0.4609138737696519] |
| deepseek | current forecasts below_-30 | 3 | 12 | 0.25 | — |
| deepseek | current forecasts above_30 | 3 | 12 | 0.25 | — |
| deepseek | current forecasts below_-50 | 3 | 12 | 0.25 | — |
| deepseek | current forecasts above_50 | 1 | 12 | 0.08333 | — |
| deepseek | trimmed forecasts below_-30 | 2 | 6 | 0.3333 | — |
| deepseek | trimmed forecasts above_30 | 2 | 6 | 0.3333 | — |
| deepseek | trimmed forecasts below_-50 | 2 | 6 | 0.3333 | — |
| deepseek | trimmed forecasts above_50 | 2 | 6 | 0.3333 | — |
| deepseek | trimmed_minus_current_draw_1 below_-30 | 2 | 6 | 0.3333 | — |
| deepseek | trimmed_minus_current_draw_1 above_30 | 1 | 6 | 0.1667 | — |
| deepseek | trimmed_minus_current_draw_1 below_-50 | 2 | 6 | 0.3333 | — |
| deepseek | trimmed_minus_current_draw_1 above_50 | 1 | 6 | 0.1667 | — |
| deepseek | current_draw_2_minus_draw_1 below_-30 | 1 | 6 | 0.1667 | — |
| deepseek | current_draw_2_minus_draw_1 above_30 | 1 | 6 | 0.1667 | — |
| deepseek | current_draw_2_minus_draw_1 below_-50 | 1 | 6 | 0.1667 | — |
| deepseek | current_draw_2_minus_draw_1 above_50 | 1 | 6 | 0.1667 | — |
| deepseek | trimmed minus current forecasts below_-30 |  |  | 0.08333 | [-0.15344241565986014,0.39406227673407257] |
| deepseek | trimmed minus current forecasts above_30 |  |  | 0.08333 | [-0.3088286392024137,0.4439955244001121] |
| deepseek | trimmed minus current forecasts below_-50 |  |  | 0.08333 | [-0.15344241565986014,0.39406227673407257] |
| deepseek | trimmed minus current forecasts above_50 |  |  | 0.25 | [0.05366109483869677,0.5183097153273697] |
| deepseek | swing rate minus reference below_-30 |  |  | 0.1667 | [-0.28711098854148276,0.5971801669384154] |
| deepseek | swing rate minus reference above_30 |  |  | 0 | [0.0,0.0] |
| deepseek | swing rate minus reference below_-50 |  |  | 0.1667 | [-0.28711098854148276,0.5971801669384154] |
| deepseek | swing rate minus reference above_50 |  |  | 0 | [0.0,0.0] |
| glm | current forecasts below_-30 | 5 | 12 | 0.4167 | — |
| glm | current forecasts above_30 | 1 | 12 | 0.08333 | — |
| glm | current forecasts below_-50 | 4 | 12 | 0.3333 | — |
| glm | current forecasts above_50 | 0 | 12 | 0 | — |
| glm | trimmed forecasts below_-30 | 2 | 6 | 0.3333 | — |
| glm | trimmed forecasts above_30 | 2 | 6 | 0.3333 | — |
| glm | trimmed forecasts below_-50 | 2 | 6 | 0.3333 | — |
| glm | trimmed forecasts above_50 | 1 | 6 | 0.1667 | — |
| glm | trimmed_minus_current_draw_1 below_-30 | 1 | 6 | 0.1667 | — |
| glm | trimmed_minus_current_draw_1 above_30 | 2 | 6 | 0.3333 | — |
| glm | trimmed_minus_current_draw_1 below_-50 | 1 | 6 | 0.1667 | — |
| glm | trimmed_minus_current_draw_1 above_50 | 2 | 6 | 0.3333 | — |
| glm | current_draw_2_minus_draw_1 below_-30 | 1 | 6 | 0.1667 | — |
| glm | current_draw_2_minus_draw_1 above_30 | 2 | 6 | 0.3333 | — |
| glm | current_draw_2_minus_draw_1 below_-50 | 1 | 6 | 0.1667 | — |
| glm | current_draw_2_minus_draw_1 above_50 | 1 | 6 | 0.1667 | — |
| glm | trimmed minus current forecasts below_-30 |  |  | -0.08333 | [-0.2966207079267776,0.13465837175794448] |
| glm | trimmed minus current forecasts above_30 |  |  | 0.25 | [0.05209600385239595,0.5161367741120684] |
| glm | trimmed minus current forecasts below_-50 |  |  | 0 | [-0.2720260964015522,0.34787077809119976] |
| glm | trimmed minus current forecasts above_50 |  |  | 0.1667 | [0.010354807213159406,0.460913873769652] |
| glm | swing rate minus reference below_-30 |  |  | 0 | [-0.3574097912553827,0.363526792951991] |
| glm | swing rate minus reference above_30 |  |  | 0 | [0.0,0.0] |
| glm | swing rate minus reference below_-50 |  |  | 0 | [-0.3574097912553827,0.363526792951991] |
| glm | swing rate minus reference above_50 |  |  | 0.1667 | [0.010226569540207094,0.4507709607807969] |

## haiku

### Status

| Metric | Value |
| --- | --- |
| current.statuses.scored | 12 |
| current.scored_rungs.block | 12 |
| current.failed_question_ids | [] |
| trimmed.statuses.scored | 6 |
| trimmed.scored_rungs.block | 6 |
| trimmed.failed_question_ids | [] |

### Cost

| Metric | Value |
| --- | --- |
| current.n_calls | 12 |
| current.prompt_tokens.mean | 1000 |
| current.prompt_tokens.median | 1000 |
| current.completion_tokens.mean | 300 |
| current.completion_tokens.median | 300 |
| current.reasoning_tokens.mean | 200 |
| current.reasoning_tokens.median | 200 |
| current.elapsed_s.mean | 0.001 |
| current.elapsed_s.median | 0.001 |
| current.cost_usd.total | 0.012 |
| current.cost_usd.mean | 0.001 |
| current.cost_usd_n | 12 |
| trimmed.n_calls | 6 |
| trimmed.prompt_tokens.mean | 1000 |
| trimmed.prompt_tokens.median | 1000 |
| trimmed.completion_tokens.mean | 300 |
| trimmed.completion_tokens.median | 300 |
| trimmed.reasoning_tokens.mean | 200 |
| trimmed.reasoning_tokens.median | 200 |
| trimmed.elapsed_s.mean | 0.001 |
| trimmed.elapsed_s.median | 0.001 |
| trimmed.cost_usd.total | 0.006 |
| trimmed.cost_usd.mean | 0.001 |
| trimmed.cost_usd_n | 6 |

### Per question

| Question | Batch | Type | Title | Resolution | Current mean | Trimmed | Difference | Trimmed vs draw 1 | Draw 1 vs 2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | — | binary | Same title | False | -43.36 | 23.89 | 67.24 | 35.6 | 9.77 |
| 102 | — | multiple_choice | Multiple choice | A | -35.81 | -59.14 | -23.33 | 27.17 | 30.83 |
| 103 | — | numeric | Numeric | 55.5 | 22.48 | 9.364 | -13.12 | 4.797 | 0.516 |
| 104 | — | discrete | Discrete | above_upper_bound | -1577 | -1577 | 0 | 3.08 | 3.721 |
| 105 | — | multiple_choice | Multiple choice fixture | A | 22.55 | 0.8531 | -21.69 | 16.24 | 17.32 |
| 108 | — | binary | After release | True | 14.24 | 32.32 | 18.09 | 29.78 | 45.27 |

### Paired rows and exclusions

| Paired units | Excluded questions |
| --- | --- |
| 6 | 0 |

### Absolute scores

| Metric | Value |
| --- | --- |
| current.mean_peer_points | -266.2 |
| current.n | 12 |
| current.by_type.binary.n | 4 |
| current.by_type.binary.mean_peer_points | -14.56 |
| current.by_type.multiple_choice.n | 4 |
| current.by_type.multiple_choice.mean_peer_points | -6.631 |
| current.by_type.numeric.n | 2 |
| current.by_type.numeric.mean_peer_points | 22.48 |
| current.by_type.discrete.n | 2 |
| current.by_type.discrete.mean_peer_points | -1577 |
| current.current_draw_1.mean_peer_points | -261.7 |
| current.current_draw_1.n | 6 |
| current.current_mean_of_draws.mean_peer_points | -266.2 |
| current.current_mean_of_draws.n | 6 |
| trimmed.mean_peer_points | -261.6 |
| trimmed.n | 6 |
| trimmed.by_type.binary.n | 2 |
| trimmed.by_type.binary.mean_peer_points | 28.11 |
| trimmed.by_type.multiple_choice.n | 2 |
| trimmed.by_type.multiple_choice.mean_peer_points | -29.15 |
| trimmed.by_type.numeric.n | 1 |
| trimmed.by_type.numeric.mean_peer_points | 9.364 |
| trimmed.by_type.discrete.n | 1 |
| trimmed.by_type.discrete.mean_peer_points | -1577 |
| paired_difference_by_type.binary.mean_difference | 42.67 |
| paired_difference_by_type.binary.n | 2 |
| paired_difference_by_type.discrete.mean_difference | 0 |
| paired_difference_by_type.discrete.n | 1 |
| paired_difference_by_type.multiple_choice.mean_difference | -22.51 |
| paired_difference_by_type.multiple_choice.n | 2 |
| paired_difference_by_type.numeric.mean_difference | -13.12 |
| paired_difference_by_type.numeric.n | 1 |

### Binary

| Metric | Value |
| --- | --- |
| current.draws.mean_brier | 0.3252 |
| current.draws.mean_forecast | 0.6458 |
| current.draws.yes_rate | 0.5 |
| current.draws.forecast_minus_yes_rate | 0.1458 |
| current.draws.n_forecasts | 4 |
| current.draws.reliability | [{"count":0,"lower":0.0,"mean_forecast":null,"observed_frequency":null,"upper":0.2},{"count":1,"lower":0.2,"mean_forecast":0.393,"observed_frequency":1.0,"upper":0.4},{"count":0,"lower":0.4,"mean_forecast":null,"observed_frequency":null,"upper":0.6},{"count":2,"lower":0.6,"mean_forecast":0.67225,"observed_frequency":0.0,"upper":0.8},{"count":1,"lower":0.8,"mean_forecast":0.8457,"observed_frequency":1.0,"upper":1.0}] |
| current.draws.ece | 0.5264 |
| current.draws.n_observations | 4 |
| current.draws.interval_90 | [0.38065,0.67225] |
| current.draws.resamples | 5000 |
| current.draws.bootstrap_unit | question |
| current.per_question_mean.mean_brier | 0.2984 |
| current.per_question_mean.mean_forecast | 0.6458 |
| current.per_question_mean.yes_rate | 0.5 |
| current.per_question_mean.forecast_minus_yes_rate | 0.1458 |
| current.per_question_mean.n_forecasts | 2 |
| current.per_question_mean.reliability | [{"count":0,"lower":0.0,"mean_forecast":null,"observed_frequency":null,"upper":0.2},{"count":0,"lower":0.2,"mean_forecast":null,"observed_frequency":null,"upper":0.4},{"count":0,"lower":0.4,"mean_forecast":null,"observed_frequency":null,"upper":0.6},{"count":2,"lower":0.6,"mean_forecast":0.6458,"observed_frequency":0.5,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| current.per_question_mean.ece | 0.1458 |
| current.per_question_mean.n_observations | 2 |
| current.per_question_mean.interval_90 | [0.14580000000000004,0.67225] |
| current.per_question_mean.resamples | 5000 |
| current.per_question_mean.bootstrap_unit | question |
| trimmed.mean_brier | 0.1145 |
| trimmed.mean_forecast | 0.5279 |
| trimmed.yes_rate | 0.5 |
| trimmed.forecast_minus_yes_rate | 0.02795 |
| trimmed.n_forecasts | 2 |
| trimmed.reliability | [{"count":0,"lower":0.0,"mean_forecast":null,"observed_frequency":null,"upper":0.2},{"count":1,"lower":0.2,"mean_forecast":0.3651,"observed_frequency":0.0,"upper":0.4},{"count":0,"lower":0.4,"mean_forecast":null,"observed_frequency":null,"upper":0.6},{"count":1,"lower":0.6,"mean_forecast":0.6908,"observed_frequency":1.0,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| trimmed.ece | 0.3372 |
| trimmed.n_observations | 2 |
| trimmed.interval_90 | [0.30920000000000003,0.3651] |
| trimmed.resamples | 5000 |
| trimmed.bootstrap_unit | question |

### Multiple choice

| Metric | Value |
| --- | --- |
| current.mean_resolved_probability | 0.3518 |
| current.top_option_hit_rate | 0.5 |
| current.mean_multiclass_brier | 0.6813 |
| current.n_forecasts | 4 |
| current.calibration_observations | 12 |
| current.reliability | [{"count":3,"lower":0.0,"mean_forecast":0.1344395435320385,"observed_frequency":0.3333333333333333,"upper":0.2},{"count":5,"lower":0.2,"mean_forecast":0.3392206121027936,"observed_frequency":0.2,"upper":0.4},{"count":4,"lower":0.4,"mean_forecast":0.4751445772224791,"observed_frequency":0.5,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| current.ece | 0.116 |
| current.n_observations | 12 |
| current.interval_90 | [0.11601717675232799,0.25375762942963] |
| current.resamples | 5000 |
| current.bootstrap_unit | question |
| trimmed.mean_resolved_probability | 0.2603 |
| trimmed.top_option_hit_rate | 0 |
| trimmed.mean_multiclass_brier | 0.832 |
| trimmed.n_forecasts | 2 |
| trimmed.calibration_observations | 6 |
| trimmed.reliability | [{"count":1,"lower":0.0,"mean_forecast":0.18451081687457183,"observed_frequency":1.0,"upper":0.2},{"count":4,"lower":0.2,"mean_forecast":0.34629327379615776,"observed_frequency":0.25,"upper":0.4},{"count":1,"lower":0.4,"mean_forecast":0.4303160879407972,"observed_frequency":0.0,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| trimmed.ece | 0.2718 |
| trimmed.n_observations | 6 |
| trimmed.interval_90 | [0.0,0.543659455416952] |
| trimmed.resamples | 5000 |
| trimmed.bootstrap_unit | question |

### Pooled calibration

| Metric | Value |
| --- | --- |
| current.reliability | [{"count":3,"lower":0.0,"mean_forecast":0.1344395435320385,"observed_frequency":0.3333333333333333,"upper":0.2},{"count":6,"lower":0.2,"mean_forecast":0.3481838434189947,"observed_frequency":0.3333333333333333,"upper":0.4},{"count":4,"lower":0.4,"mean_forecast":0.4751445772224791,"observed_frequency":0.5,"upper":0.6},{"count":2,"lower":0.6,"mean_forecast":0.67225,"observed_frequency":0.0,"upper":0.8},{"count":1,"lower":0.8,"mean_forecast":0.8457,"observed_frequency":1.0,"upper":1.0}] |
| current.ece | 0.1428 |
| current.n_observations | 16 |
| current.interval_90 | [0.09516250000000001,0.463003814714815] |
| current.resamples | 5000 |
| current.bootstrap_unit | question |
| trimmed.reliability | [{"count":1,"lower":0.0,"mean_forecast":0.18451081687457183,"observed_frequency":1.0,"upper":0.2},{"count":5,"lower":0.2,"mean_forecast":0.3500546190369262,"observed_frequency":0.2,"upper":0.4},{"count":1,"lower":0.4,"mean_forecast":0.4303160879407972,"observed_frequency":0.0,"upper":0.6},{"count":1,"lower":0.6,"mean_forecast":0.6908,"observed_frequency":1.0,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| trimmed.ece | 0.2882 |
| trimmed.n_observations | 8 |
| trimmed.interval_90 | [0.07730000000000001,0.4990195915627141] |
| trimmed.resamples | 5000 |
| trimmed.bootstrap_unit | question |

### Continuous forecasts

| Metric | Value |
| --- | --- |
| current.overall.pits | [0.6019881250175004,0.6093388029237017,1.0,1.0] |
| current.overall.mean_absolute_deviation_from_half | 0.3028 |
| current.overall.coverage.50 | 0.5 |
| current.overall.coverage.80 | 0.5 |
| current.overall.coverage.90 | 0.5 |
| current.overall.histogram_5_bins | [0,0,0,2,2] |
| current.overall.n | 4 |
| current.by_type.discrete.pits | [1.0,1.0] |
| current.by_type.discrete.mean_absolute_deviation_from_half | 0.5 |
| current.by_type.discrete.coverage.50 | 0 |
| current.by_type.discrete.coverage.80 | 0 |
| current.by_type.discrete.coverage.90 | 0 |
| current.by_type.discrete.histogram_5_bins | [0,0,0,0,2] |
| current.by_type.discrete.n | 2 |
| current.by_type.numeric.pits | [0.6019881250175004,0.6093388029237017] |
| current.by_type.numeric.mean_absolute_deviation_from_half | 0.1057 |
| current.by_type.numeric.coverage.50 | 1 |
| current.by_type.numeric.coverage.80 | 1 |
| current.by_type.numeric.coverage.90 | 1 |
| current.by_type.numeric.histogram_5_bins | [0,0,0,2,0] |
| current.by_type.numeric.n | 2 |
| trimmed.overall.pits | [0.5568352703149029,1.0] |
| trimmed.overall.mean_absolute_deviation_from_half | 0.2784 |
| trimmed.overall.coverage.50 | 0.5 |
| trimmed.overall.coverage.80 | 0.5 |
| trimmed.overall.coverage.90 | 0.5 |
| trimmed.overall.histogram_5_bins | [0,0,1,0,1] |
| trimmed.overall.n | 2 |
| trimmed.by_type.discrete.pits | [1.0] |
| trimmed.by_type.discrete.mean_absolute_deviation_from_half | 0.5 |
| trimmed.by_type.discrete.coverage.50 | 0 |
| trimmed.by_type.discrete.coverage.80 | 0 |
| trimmed.by_type.discrete.coverage.90 | 0 |
| trimmed.by_type.discrete.histogram_5_bins | [0,0,0,0,1] |
| trimmed.by_type.discrete.n | 1 |
| trimmed.by_type.numeric.pits | [0.5568352703149029] |
| trimmed.by_type.numeric.mean_absolute_deviation_from_half | 0.05684 |
| trimmed.by_type.numeric.coverage.50 | 1 |
| trimmed.by_type.numeric.coverage.80 | 1 |
| trimmed.by_type.numeric.coverage.90 | 1 |
| trimmed.by_type.numeric.histogram_5_bins | [0,0,1,0,0] |
| trimmed.by_type.numeric.n | 1 |

### Movement

| Metric | Value |
| --- | --- |
| overall.trimmed_vs_current_draw_1.n | 6 |
| overall.trimmed_vs_current_draw_1.mean | 19.44 |
| overall.trimmed_vs_current_draw_1.median | 21.7 |
| overall.current_draw_1_vs_draw_2.n | 6 |
| overall.current_draw_1_vs_draw_2.mean | 17.9 |
| overall.current_draw_1_vs_draw_2.median | 13.54 |
| overall.binary_signed_shift_percentage_points.n | 2 |
| overall.binary_signed_shift_percentage_points.mean | -11.79 |
| overall.binary_signed_shift_percentage_points.median | -11.79 |
| binary.trimmed_vs_current_draw_1.n | 2 |
| binary.trimmed_vs_current_draw_1.mean | 32.69 |
| binary.trimmed_vs_current_draw_1.median | 32.69 |
| binary.current_draw_1_vs_draw_2.n | 2 |
| binary.current_draw_1_vs_draw_2.mean | 27.52 |
| binary.current_draw_1_vs_draw_2.median | 27.52 |
| binary.binary_signed_shift_percentage_points.n | 2 |
| binary.binary_signed_shift_percentage_points.mean | -11.79 |
| binary.binary_signed_shift_percentage_points.median | -11.79 |
| multiple_choice.trimmed_vs_current_draw_1.n | 2 |
| multiple_choice.trimmed_vs_current_draw_1.mean | 21.7 |
| multiple_choice.trimmed_vs_current_draw_1.median | 21.7 |
| multiple_choice.current_draw_1_vs_draw_2.n | 2 |
| multiple_choice.current_draw_1_vs_draw_2.mean | 24.07 |
| multiple_choice.current_draw_1_vs_draw_2.median | 24.07 |
| multiple_choice.binary_signed_shift_percentage_points | — |
| numeric.trimmed_vs_current_draw_1.n | 1 |
| numeric.trimmed_vs_current_draw_1.mean | 4.797 |
| numeric.trimmed_vs_current_draw_1.median | 4.797 |
| numeric.current_draw_1_vs_draw_2.n | 1 |
| numeric.current_draw_1_vs_draw_2.mean | 0.516 |
| numeric.current_draw_1_vs_draw_2.median | 0.516 |
| numeric.binary_signed_shift_percentage_points | — |
| discrete.trimmed_vs_current_draw_1.n | 1 |
| discrete.trimmed_vs_current_draw_1.mean | 3.08 |
| discrete.trimmed_vs_current_draw_1.median | 3.08 |
| discrete.current_draw_1_vs_draw_2.n | 1 |
| discrete.current_draw_1_vs_draw_2.mean | 3.721 |
| discrete.current_draw_1_vs_draw_2.median | 3.721 |
| discrete.binary_signed_shift_percentage_points | — |

## deepseek

### Status

| Metric | Value |
| --- | --- |
| current.statuses.scored | 12 |
| current.scored_rungs.block | 12 |
| current.failed_question_ids | [] |
| trimmed.statuses.scored | 6 |
| trimmed.scored_rungs.block | 6 |
| trimmed.failed_question_ids | [] |

### Cost

| Metric | Value |
| --- | --- |
| current.n_calls | 12 |
| current.prompt_tokens.mean | 1000 |
| current.prompt_tokens.median | 1000 |
| current.completion_tokens.mean | 300 |
| current.completion_tokens.median | 300 |
| current.reasoning_tokens.mean | 200 |
| current.reasoning_tokens.median | 200 |
| current.elapsed_s.mean | 0.001 |
| current.elapsed_s.median | 0.001 |
| current.cost_usd.total | 0.012 |
| current.cost_usd.mean | 0.001 |
| current.cost_usd_n | 12 |
| trimmed.n_calls | 6 |
| trimmed.prompt_tokens.mean | 1000 |
| trimmed.prompt_tokens.median | 1000 |
| trimmed.completion_tokens.mean | 300 |
| trimmed.completion_tokens.median | 300 |
| trimmed.reasoning_tokens.mean | 200 |
| trimmed.reasoning_tokens.median | 200 |
| trimmed.elapsed_s.mean | 0.001 |
| trimmed.elapsed_s.median | 0.001 |
| trimmed.cost_usd.total | 0.006 |
| trimmed.cost_usd.mean | 0.001 |
| trimmed.cost_usd_n | 6 |

### Per question

| Question | Batch | Type | Title | Resolution | Current mean | Trimmed | Difference | Trimmed vs draw 1 | Draw 1 vs 2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | — | binary | Same title | False | 25.41 | 53.32 | 27.91 | 2.47 | 40.3 |
| 102 | — | multiple_choice | Multiple choice | A | 41.94 | -11.57 | -53.51 | 20.24 | 11.4 |
| 103 | — | numeric | Numeric | 55.5 | 19.86 | 14.05 | -5.814 | 2.546 | 1.159 |
| 104 | — | discrete | Discrete | above_upper_bound | -1577 | -1577 | 0 | 7.081 | 1.215 |
| 105 | — | multiple_choice | Multiple choice fixture | A | 16.33 | -65.9 | -82.23 | 20.49 | 9.319 |
| 108 | — | binary | After release | True | -58.43 | 58.02 | 116.5 | 75.5 | 42.4 |

### Paired rows and exclusions

| Paired units | Excluded questions |
| --- | --- |
| 6 | 0 |

### Absolute scores

| Metric | Value |
| --- | --- |
| current.mean_peer_points | -255.3 |
| current.n | 12 |
| current.by_type.binary.n | 4 |
| current.by_type.binary.mean_peer_points | -16.51 |
| current.by_type.multiple_choice.n | 4 |
| current.by_type.multiple_choice.mean_peer_points | 29.14 |
| current.by_type.numeric.n | 2 |
| current.by_type.numeric.mean_peer_points | 19.86 |
| current.by_type.discrete.n | 2 |
| current.by_type.discrete.mean_peer_points | -1577 |
| current.current_draw_1.mean_peer_points | -263.1 |
| current.current_draw_1.n | 6 |
| current.current_mean_of_draws.mean_peer_points | -255.3 |
| current.current_mean_of_draws.n | 6 |
| trimmed.mean_peer_points | -254.9 |
| trimmed.n | 6 |
| trimmed.by_type.binary.n | 2 |
| trimmed.by_type.binary.mean_peer_points | 55.67 |
| trimmed.by_type.multiple_choice.n | 2 |
| trimmed.by_type.multiple_choice.mean_peer_points | -38.74 |
| trimmed.by_type.numeric.n | 1 |
| trimmed.by_type.numeric.mean_peer_points | 14.05 |
| trimmed.by_type.discrete.n | 1 |
| trimmed.by_type.discrete.mean_peer_points | -1577 |
| paired_difference_by_type.binary.mean_difference | 72.18 |
| paired_difference_by_type.binary.n | 2 |
| paired_difference_by_type.discrete.mean_difference | 0 |
| paired_difference_by_type.discrete.n | 1 |
| paired_difference_by_type.multiple_choice.mean_difference | -67.87 |
| paired_difference_by_type.multiple_choice.n | 2 |
| paired_difference_by_type.numeric.mean_difference | -5.814 |
| paired_difference_by_type.numeric.n | 1 |

### Binary

| Metric | Value |
| --- | --- |
| current.draws.mean_brier | 0.3066 |
| current.draws.mean_forecast | 0.3374 |
| current.draws.yes_rate | 0.5 |
| current.draws.forecast_minus_yes_rate | -0.1626 |
| current.draws.n_forecasts | 4 |
| current.draws.reliability | [{"count":2,"lower":0.0,"mean_forecast":0.13065,"observed_frequency":0.5,"upper":0.2},{"count":0,"lower":0.2,"mean_forecast":null,"observed_frequency":null,"upper":0.4},{"count":2,"lower":0.4,"mean_forecast":0.54415,"observed_frequency":0.5,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| current.draws.ece | 0.2068 |
| current.draws.n_observations | 4 |
| current.draws.interval_90 | [0.20675000000000002,0.6497999999999999] |
| current.draws.resamples | 5000 |
| current.draws.bootstrap_unit | question |
| current.per_question_mean.mean_brier | 0.2638 |
| current.per_question_mean.mean_forecast | 0.3374 |
| current.per_question_mean.yes_rate | 0.5 |
| current.per_question_mean.forecast_minus_yes_rate | -0.1626 |
| current.per_question_mean.n_forecasts | 2 |
| current.per_question_mean.reliability | [{"count":0,"lower":0.0,"mean_forecast":null,"observed_frequency":null,"upper":0.2},{"count":2,"lower":0.2,"mean_forecast":0.33740000000000003,"observed_frequency":0.5,"upper":0.4},{"count":0,"lower":0.4,"mean_forecast":null,"observed_frequency":null,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| current.per_question_mean.ece | 0.1626 |
| current.per_question_mean.n_observations | 2 |
| current.per_question_mean.interval_90 | [0.16259999999999997,0.6497999999999999] |
| current.per_question_mean.resamples | 5000 |
| current.per_question_mean.bootstrap_unit | question |
| trimmed.mean_brier | 0.01663 |
| trimmed.mean_forecast | 0.5205 |
| trimmed.yes_rate | 0.5 |
| trimmed.forecast_minus_yes_rate | 0.0205 |
| trimmed.n_forecasts | 2 |
| trimmed.reliability | [{"count":1,"lower":0.0,"mean_forecast":0.1478,"observed_frequency":0.0,"upper":0.2},{"count":0,"lower":0.2,"mean_forecast":null,"observed_frequency":null,"upper":0.4},{"count":0,"lower":0.4,"mean_forecast":null,"observed_frequency":null,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":1,"lower":0.8,"mean_forecast":0.8932,"observed_frequency":1.0,"upper":1.0}] |
| trimmed.ece | 0.1273 |
| trimmed.n_observations | 2 |
| trimmed.interval_90 | [0.1068,0.1478] |
| trimmed.resamples | 5000 |
| trimmed.bootstrap_unit | question |

### Multiple choice

| Metric | Value |
| --- | --- |
| current.mean_resolved_probability | 0.4499 |
| current.top_option_hit_rate | 1 |
| current.mean_multiclass_brier | 0.4658 |
| current.n_forecasts | 4 |
| current.calibration_observations | 12 |
| current.reliability | [{"count":1,"lower":0.0,"mean_forecast":0.1403888462376028,"observed_frequency":0.0,"upper":0.2},{"count":8,"lower":0.2,"mean_forecast":0.3046373174280882,"observed_frequency":0.125,"upper":0.4},{"count":3,"lower":0.4,"mean_forecast":0.4741708714458972,"observed_frequency":1.0,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| current.ece | 0.2629 |
| current.n_observations | 12 |
| current.interval_90 | [0.19722646313966022,0.3286026654144426] |
| current.resamples | 5000 |
| current.bootstrap_unit | question |
| trimmed.mean_resolved_probability | 0.2347 |
| trimmed.top_option_hit_rate | 0 |
| trimmed.mean_multiclass_brier | 0.8967 |
| trimmed.n_forecasts | 2 |
| trimmed.calibration_observations | 6 |
| trimmed.reliability | [{"count":1,"lower":0.0,"mean_forecast":0.17245282366958287,"observed_frequency":1.0,"upper":0.2},{"count":3,"lower":0.2,"mean_forecast":0.30378307907363894,"observed_frequency":0.3333333333333333,"upper":0.4},{"count":2,"lower":0.4,"mean_forecast":0.45809896955475016,"observed_frequency":0.0,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| trimmed.ece | 0.3054 |
| trimmed.n_observations | 6 |
| trimmed.interval_90 | [0.2988958234286636,0.5516981175536114] |
| trimmed.resamples | 5000 |
| trimmed.bootstrap_unit | question |

### Pooled calibration

| Metric | Value |
| --- | --- |
| current.reliability | [{"count":3,"lower":0.0,"mean_forecast":0.13389628207920093,"observed_frequency":0.3333333333333333,"upper":0.2},{"count":8,"lower":0.2,"mean_forecast":0.3046373174280882,"observed_frequency":0.125,"upper":0.4},{"count":5,"lower":0.4,"mean_forecast":0.5021625228675383,"observed_frequency":0.8,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| current.ece | 0.2203 |
| current.n_observations | 16 |
| current.interval_90 | [0.10250000000000002,0.4062] |
| current.resamples | 5000 |
| current.bootstrap_unit | question |
| trimmed.reliability | [{"count":2,"lower":0.0,"mean_forecast":0.16012641183479143,"observed_frequency":0.5,"upper":0.2},{"count":3,"lower":0.2,"mean_forecast":0.30378307907363894,"observed_frequency":0.3333333333333333,"upper":0.4},{"count":2,"lower":0.4,"mean_forecast":0.45809896955475016,"observed_frequency":0.0,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":1,"lower":0.8,"mean_forecast":0.8932,"observed_frequency":1.0,"upper":1.0}] |
| trimmed.ece | 0.2239 |
| trimmed.n_observations | 8 |
| trimmed.interval_90 | [0.13755,0.4404735881652086] |
| trimmed.resamples | 5000 |
| trimmed.bootstrap_unit | question |

### Continuous forecasts

| Metric | Value |
| --- | --- |
| current.overall.pits | [0.6239794289036499,0.622077739405166,1.0,1.0] |
| current.overall.mean_absolute_deviation_from_half | 0.3115 |
| current.overall.coverage.50 | 0.5 |
| current.overall.coverage.80 | 0.5 |
| current.overall.coverage.90 | 0.5 |
| current.overall.histogram_5_bins | [0,0,0,2,2] |
| current.overall.n | 4 |
| current.by_type.discrete.pits | [1.0,1.0] |
| current.by_type.discrete.mean_absolute_deviation_from_half | 0.5 |
| current.by_type.discrete.coverage.50 | 0 |
| current.by_type.discrete.coverage.80 | 0 |
| current.by_type.discrete.coverage.90 | 0 |
| current.by_type.discrete.histogram_5_bins | [0,0,0,0,2] |
| current.by_type.discrete.n | 2 |
| current.by_type.numeric.pits | [0.6239794289036499,0.622077739405166] |
| current.by_type.numeric.mean_absolute_deviation_from_half | 0.123 |
| current.by_type.numeric.coverage.50 | 1 |
| current.by_type.numeric.coverage.80 | 1 |
| current.by_type.numeric.coverage.90 | 1 |
| current.by_type.numeric.histogram_5_bins | [0,0,0,2,0] |
| current.by_type.numeric.n | 2 |
| trimmed.overall.pits | [0.5796593138879008,1.0] |
| trimmed.overall.mean_absolute_deviation_from_half | 0.2898 |
| trimmed.overall.coverage.50 | 0.5 |
| trimmed.overall.coverage.80 | 0.5 |
| trimmed.overall.coverage.90 | 0.5 |
| trimmed.overall.histogram_5_bins | [0,0,1,0,1] |
| trimmed.overall.n | 2 |
| trimmed.by_type.discrete.pits | [1.0] |
| trimmed.by_type.discrete.mean_absolute_deviation_from_half | 0.5 |
| trimmed.by_type.discrete.coverage.50 | 0 |
| trimmed.by_type.discrete.coverage.80 | 0 |
| trimmed.by_type.discrete.coverage.90 | 0 |
| trimmed.by_type.discrete.histogram_5_bins | [0,0,0,0,1] |
| trimmed.by_type.discrete.n | 1 |
| trimmed.by_type.numeric.pits | [0.5796593138879008] |
| trimmed.by_type.numeric.mean_absolute_deviation_from_half | 0.07966 |
| trimmed.by_type.numeric.coverage.50 | 1 |
| trimmed.by_type.numeric.coverage.80 | 1 |
| trimmed.by_type.numeric.coverage.90 | 1 |
| trimmed.by_type.numeric.histogram_5_bins | [0,0,1,0,0] |
| trimmed.by_type.numeric.n | 1 |

### Movement

| Metric | Value |
| --- | --- |
| overall.trimmed_vs_current_draw_1.n | 6 |
| overall.trimmed_vs_current_draw_1.mean | 21.39 |
| overall.trimmed_vs_current_draw_1.median | 13.66 |
| overall.current_draw_1_vs_draw_2.n | 6 |
| overall.current_draw_1_vs_draw_2.mean | 17.63 |
| overall.current_draw_1_vs_draw_2.median | 10.36 |
| overall.binary_signed_shift_percentage_points.n | 2 |
| overall.binary_signed_shift_percentage_points.mean | 18.31 |
| overall.binary_signed_shift_percentage_points.median | 18.31 |
| binary.trimmed_vs_current_draw_1.n | 2 |
| binary.trimmed_vs_current_draw_1.mean | 38.98 |
| binary.trimmed_vs_current_draw_1.median | 38.98 |
| binary.current_draw_1_vs_draw_2.n | 2 |
| binary.current_draw_1_vs_draw_2.mean | 41.35 |
| binary.current_draw_1_vs_draw_2.median | 41.35 |
| binary.binary_signed_shift_percentage_points.n | 2 |
| binary.binary_signed_shift_percentage_points.mean | 18.31 |
| binary.binary_signed_shift_percentage_points.median | 18.31 |
| multiple_choice.trimmed_vs_current_draw_1.n | 2 |
| multiple_choice.trimmed_vs_current_draw_1.mean | 20.37 |
| multiple_choice.trimmed_vs_current_draw_1.median | 20.37 |
| multiple_choice.current_draw_1_vs_draw_2.n | 2 |
| multiple_choice.current_draw_1_vs_draw_2.mean | 10.36 |
| multiple_choice.current_draw_1_vs_draw_2.median | 10.36 |
| multiple_choice.binary_signed_shift_percentage_points | — |
| numeric.trimmed_vs_current_draw_1.n | 1 |
| numeric.trimmed_vs_current_draw_1.mean | 2.546 |
| numeric.trimmed_vs_current_draw_1.median | 2.546 |
| numeric.current_draw_1_vs_draw_2.n | 1 |
| numeric.current_draw_1_vs_draw_2.mean | 1.159 |
| numeric.current_draw_1_vs_draw_2.median | 1.159 |
| numeric.binary_signed_shift_percentage_points | — |
| discrete.trimmed_vs_current_draw_1.n | 1 |
| discrete.trimmed_vs_current_draw_1.mean | 7.081 |
| discrete.trimmed_vs_current_draw_1.median | 7.081 |
| discrete.current_draw_1_vs_draw_2.n | 1 |
| discrete.current_draw_1_vs_draw_2.mean | 1.215 |
| discrete.current_draw_1_vs_draw_2.median | 1.215 |
| discrete.binary_signed_shift_percentage_points | — |

## glm

### Status

| Metric | Value |
| --- | --- |
| current.statuses.scored | 12 |
| current.scored_rungs.block | 12 |
| current.failed_question_ids | [] |
| trimmed.statuses.scored | 6 |
| trimmed.scored_rungs.block | 6 |
| trimmed.failed_question_ids | [] |

### Cost

| Metric | Value |
| --- | --- |
| current.n_calls | 12 |
| current.prompt_tokens.mean | 1000 |
| current.prompt_tokens.median | 1000 |
| current.completion_tokens.mean | 300 |
| current.completion_tokens.median | 300 |
| current.reasoning_tokens.mean | 200 |
| current.reasoning_tokens.median | 200 |
| current.elapsed_s.mean | 0.001 |
| current.elapsed_s.median | 0.001 |
| current.cost_usd.total | 0.012 |
| current.cost_usd.mean | 0.001 |
| current.cost_usd_n | 12 |
| trimmed.n_calls | 6 |
| trimmed.prompt_tokens.mean | 1000 |
| trimmed.prompt_tokens.median | 1000 |
| trimmed.completion_tokens.mean | 300 |
| trimmed.completion_tokens.median | 300 |
| trimmed.reasoning_tokens.mean | 200 |
| trimmed.reasoning_tokens.median | 200 |
| trimmed.elapsed_s.mean | 0.001 |
| trimmed.elapsed_s.median | 0.001 |
| trimmed.cost_usd.total | 0.006 |
| trimmed.cost_usd.mean | 0.001 |
| trimmed.cost_usd_n | 6 |

### Per question

| Question | Batch | Type | Title | Resolution | Current mean | Trimmed | Difference | Trimmed vs draw 1 | Draw 1 vs 2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | — | binary | Same title | False | -14.89 | 57.18 | 72.06 | 64.83 | 54.45 |
| 102 | — | multiple_choice | Multiple choice | A | -3.201 | 49.6 | 52.8 | 38.04 | 42.3 |
| 103 | — | numeric | Numeric | 55.5 | 17.4 | 14.92 | -2.473 | 2.865 | 4.763 |
| 104 | — | discrete | Discrete | above_upper_bound | -1577 | -1577 | 0 | 4.183 | 7.584 |
| 105 | — | multiple_choice | Multiple choice fixture | A | -23.13 | 15.27 | 38.4 | 5.787 | 31.45 |
| 108 | — | binary | After release | True | -30.52 | -103.3 | -72.82 | 16.7 | 4.88 |

### Paired rows and exclusions

| Paired units | Excluded questions |
| --- | --- |
| 6 | 0 |

### Absolute scores

| Metric | Value |
| --- | --- |
| current.mean_peer_points | -271.9 |
| current.n | 12 |
| current.by_type.binary.n | 4 |
| current.by_type.binary.mean_peer_points | -22.7 |
| current.by_type.multiple_choice.n | 4 |
| current.by_type.multiple_choice.mean_peer_points | -13.16 |
| current.by_type.numeric.n | 2 |
| current.by_type.numeric.mean_peer_points | 17.4 |
| current.by_type.discrete.n | 2 |
| current.by_type.discrete.mean_peer_points | -1577 |
| current.current_draw_1.mean_peer_points | -276.4 |
| current.current_draw_1.n | 6 |
| current.current_mean_of_draws.mean_peer_points | -271.9 |
| current.current_mean_of_draws.n | 6 |
| trimmed.mean_peer_points | -257.3 |
| trimmed.n | 6 |
| trimmed.by_type.binary.n | 2 |
| trimmed.by_type.binary.mean_peer_points | -23.08 |
| trimmed.by_type.multiple_choice.n | 2 |
| trimmed.by_type.multiple_choice.mean_peer_points | 32.43 |
| trimmed.by_type.numeric.n | 1 |
| trimmed.by_type.numeric.mean_peer_points | 14.92 |
| trimmed.by_type.discrete.n | 1 |
| trimmed.by_type.discrete.mean_peer_points | -1577 |
| paired_difference_by_type.binary.mean_difference | -0.3779 |
| paired_difference_by_type.binary.n | 2 |
| paired_difference_by_type.discrete.mean_difference | 0 |
| paired_difference_by_type.discrete.n | 1 |
| paired_difference_by_type.multiple_choice.mean_difference | 45.6 |
| paired_difference_by_type.multiple_choice.n | 2 |
| paired_difference_by_type.numeric.mean_difference | -2.473 |
| paired_difference_by_type.numeric.n | 1 |

### Binary

| Metric | Value |
| --- | --- |
| current.draws.mean_brier | 0.3565 |
| current.draws.mean_forecast | 0.4298 |
| current.draws.yes_rate | 0.5 |
| current.draws.forecast_minus_yes_rate | -0.07018 |
| current.draws.n_forecasts | 4 |
| current.draws.reliability | [{"count":0,"lower":0.0,"mean_forecast":null,"observed_frequency":null,"upper":0.2},{"count":3,"lower":0.2,"mean_forecast":0.3189,"observed_frequency":0.6666666666666666,"upper":0.4},{"count":0,"lower":0.4,"mean_forecast":null,"observed_frequency":null,"upper":0.6},{"count":1,"lower":0.6,"mean_forecast":0.7626,"observed_frequency":0.0,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| current.draws.ece | 0.4515 |
| current.draws.n_observations | 4 |
| current.draws.interval_90 | [0.45147499999999996,0.6307] |
| current.draws.resamples | 5000 |
| current.draws.bootstrap_unit | question |
| current.per_question_mean.mean_brier | 0.3191 |
| current.per_question_mean.mean_forecast | 0.4298 |
| current.per_question_mean.yes_rate | 0.5 |
| current.per_question_mean.forecast_minus_yes_rate | -0.07018 |
| current.per_question_mean.n_forecasts | 2 |
| current.per_question_mean.reliability | [{"count":0,"lower":0.0,"mean_forecast":null,"observed_frequency":null,"upper":0.2},{"count":1,"lower":0.2,"mean_forecast":0.36929999999999996,"observed_frequency":1.0,"upper":0.4},{"count":1,"lower":0.4,"mean_forecast":0.49034999999999995,"observed_frequency":0.0,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| current.per_question_mean.ece | 0.5605 |
| current.per_question_mean.n_observations | 2 |
| current.per_question_mean.interval_90 | [0.49034999999999995,0.6307] |
| current.per_question_mean.resamples | 5000 |
| current.per_question_mean.bootstrap_unit | question |
| trimmed.mean_brier | 0.3445 |
| trimmed.mean_forecast | 0.1461 |
| trimmed.yes_rate | 0.5 |
| trimmed.forecast_minus_yes_rate | -0.3539 |
| trimmed.n_forecasts | 2 |
| trimmed.reliability | [{"count":2,"lower":0.0,"mean_forecast":0.1461,"observed_frequency":0.5,"upper":0.2},{"count":0,"lower":0.2,"mean_forecast":null,"observed_frequency":null,"upper":0.4},{"count":0,"lower":0.4,"mean_forecast":null,"observed_frequency":null,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| trimmed.ece | 0.3539 |
| trimmed.n_observations | 2 |
| trimmed.interval_90 | [0.1143,0.8221] |
| trimmed.resamples | 5000 |
| trimmed.bootstrap_unit | question |

### Multiple choice

| Metric | Value |
| --- | --- |
| current.mean_resolved_probability | 0.3146 |
| current.top_option_hit_rate | 0.25 |
| current.mean_multiclass_brier | 0.7688 |
| current.n_forecasts | 4 |
| current.calibration_observations | 12 |
| current.reliability | [{"count":4,"lower":0.0,"mean_forecast":0.14624337914592356,"observed_frequency":0.25,"upper":0.2},{"count":2,"lower":0.2,"mean_forecast":0.32762957935946535,"observed_frequency":1.0,"upper":0.4},{"count":6,"lower":0.4,"mean_forecast":0.45996122078289586,"observed_frequency":0.16666666666666666,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| current.ece | 0.2933 |
| current.n_observations | 12 |
| current.interval_90 | [0.2400989963839297,0.44824694709368973] |
| current.resamples | 5000 |
| current.bootstrap_unit | question |
| trimmed.mean_resolved_probability | 0.4679 |
| trimmed.top_option_hit_rate | 0.5 |
| trimmed.mean_multiclass_brier | 0.4554 |
| trimmed.n_forecasts | 2 |
| trimmed.calibration_observations | 6 |
| trimmed.reliability | [{"count":2,"lower":0.0,"mean_forecast":0.1727083151387226,"observed_frequency":0.0,"upper":0.2},{"count":2,"lower":0.2,"mean_forecast":0.3325110954431052,"observed_frequency":0.5,"upper":0.4},{"count":2,"lower":0.4,"mean_forecast":0.49478058941817216,"observed_frequency":0.5,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| trimmed.ece | 0.1151 |
| trimmed.n_observations | 6 |
| trimmed.interval_90 | [0.1151388767591484,0.4077786003126116] |
| trimmed.resamples | 5000 |
| trimmed.bootstrap_unit | question |

### Pooled calibration

| Metric | Value |
| --- | --- |
| current.reliability | [{"count":4,"lower":0.0,"mean_forecast":0.14624337914592356,"observed_frequency":0.25,"upper":0.2},{"count":5,"lower":0.2,"mean_forecast":0.3223918317437861,"observed_frequency":0.8,"upper":0.4},{"count":6,"lower":0.4,"mean_forecast":0.45996122078289586,"observed_frequency":0.16666666666666666,"upper":0.6},{"count":1,"lower":0.6,"mean_forecast":0.7626,"observed_frequency":0.0,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| current.ece | 0.3328 |
| current.n_observations | 16 |
| current.interval_90 | [0.2752314313849164,0.4938602103202674] |
| current.resamples | 5000 |
| current.bootstrap_unit | question |
| trimmed.reliability | [{"count":4,"lower":0.0,"mean_forecast":0.1594041575693613,"observed_frequency":0.25,"upper":0.2},{"count":2,"lower":0.2,"mean_forecast":0.3325110954431052,"observed_frequency":0.5,"upper":0.4},{"count":2,"lower":0.4,"mean_forecast":0.49478058941817216,"observed_frequency":0.5,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| trimmed.ece | 0.08848 |
| trimmed.n_observations | 8 |
| trimmed.interval_90 | [0.08847500000000001,0.5032800304517092] |
| trimmed.resamples | 5000 |
| trimmed.bootstrap_unit | question |

### Continuous forecasts

| Metric | Value |
| --- | --- |
| current.overall.pits | [0.6225570924071657,0.5412411325831674,1.0,1.0] |
| current.overall.mean_absolute_deviation_from_half | 0.2909 |
| current.overall.coverage.50 | 0.5 |
| current.overall.coverage.80 | 0.5 |
| current.overall.coverage.90 | 0.5 |
| current.overall.histogram_5_bins | [0,0,1,1,2] |
| current.overall.n | 4 |
| current.by_type.discrete.pits | [1.0,1.0] |
| current.by_type.discrete.mean_absolute_deviation_from_half | 0.5 |
| current.by_type.discrete.coverage.50 | 0 |
| current.by_type.discrete.coverage.80 | 0 |
| current.by_type.discrete.coverage.90 | 0 |
| current.by_type.discrete.histogram_5_bins | [0,0,0,0,2] |
| current.by_type.discrete.n | 2 |
| current.by_type.numeric.pits | [0.6225570924071657,0.5412411325831674] |
| current.by_type.numeric.mean_absolute_deviation_from_half | 0.0819 |
| current.by_type.numeric.coverage.50 | 1 |
| current.by_type.numeric.coverage.80 | 1 |
| current.by_type.numeric.coverage.90 | 1 |
| current.by_type.numeric.histogram_5_bins | [0,0,1,1,0] |
| current.by_type.numeric.n | 2 |
| trimmed.overall.pits | [0.5732067156349465,1.0] |
| trimmed.overall.mean_absolute_deviation_from_half | 0.2866 |
| trimmed.overall.coverage.50 | 0.5 |
| trimmed.overall.coverage.80 | 0.5 |
| trimmed.overall.coverage.90 | 0.5 |
| trimmed.overall.histogram_5_bins | [0,0,1,0,1] |
| trimmed.overall.n | 2 |
| trimmed.by_type.discrete.pits | [1.0] |
| trimmed.by_type.discrete.mean_absolute_deviation_from_half | 0.5 |
| trimmed.by_type.discrete.coverage.50 | 0 |
| trimmed.by_type.discrete.coverage.80 | 0 |
| trimmed.by_type.discrete.coverage.90 | 0 |
| trimmed.by_type.discrete.histogram_5_bins | [0,0,0,0,1] |
| trimmed.by_type.discrete.n | 1 |
| trimmed.by_type.numeric.pits | [0.5732067156349465] |
| trimmed.by_type.numeric.mean_absolute_deviation_from_half | 0.07321 |
| trimmed.by_type.numeric.coverage.50 | 1 |
| trimmed.by_type.numeric.coverage.80 | 1 |
| trimmed.by_type.numeric.coverage.90 | 1 |
| trimmed.by_type.numeric.histogram_5_bins | [0,0,1,0,0] |
| trimmed.by_type.numeric.n | 1 |

### Movement

| Metric | Value |
| --- | --- |
| overall.trimmed_vs_current_draw_1.n | 6 |
| overall.trimmed_vs_current_draw_1.mean | 22.07 |
| overall.trimmed_vs_current_draw_1.median | 11.24 |
| overall.current_draw_1_vs_draw_2.n | 6 |
| overall.current_draw_1_vs_draw_2.mean | 24.24 |
| overall.current_draw_1_vs_draw_2.median | 19.52 |
| overall.binary_signed_shift_percentage_points.n | 2 |
| overall.binary_signed_shift_percentage_points.mean | -28.37 |
| overall.binary_signed_shift_percentage_points.median | -28.37 |
| binary.trimmed_vs_current_draw_1.n | 2 |
| binary.trimmed_vs_current_draw_1.mean | 40.77 |
| binary.trimmed_vs_current_draw_1.median | 40.77 |
| binary.current_draw_1_vs_draw_2.n | 2 |
| binary.current_draw_1_vs_draw_2.mean | 29.66 |
| binary.current_draw_1_vs_draw_2.median | 29.66 |
| binary.binary_signed_shift_percentage_points.n | 2 |
| binary.binary_signed_shift_percentage_points.mean | -28.37 |
| binary.binary_signed_shift_percentage_points.median | -28.37 |
| multiple_choice.trimmed_vs_current_draw_1.n | 2 |
| multiple_choice.trimmed_vs_current_draw_1.mean | 21.92 |
| multiple_choice.trimmed_vs_current_draw_1.median | 21.92 |
| multiple_choice.current_draw_1_vs_draw_2.n | 2 |
| multiple_choice.current_draw_1_vs_draw_2.mean | 36.87 |
| multiple_choice.current_draw_1_vs_draw_2.median | 36.87 |
| multiple_choice.binary_signed_shift_percentage_points | — |
| numeric.trimmed_vs_current_draw_1.n | 1 |
| numeric.trimmed_vs_current_draw_1.mean | 2.865 |
| numeric.trimmed_vs_current_draw_1.median | 2.865 |
| numeric.current_draw_1_vs_draw_2.n | 1 |
| numeric.current_draw_1_vs_draw_2.mean | 4.763 |
| numeric.current_draw_1_vs_draw_2.median | 4.763 |
| numeric.binary_signed_shift_percentage_points | — |
| discrete.trimmed_vs_current_draw_1.n | 1 |
| discrete.trimmed_vs_current_draw_1.mean | 4.183 |
| discrete.trimmed_vs_current_draw_1.median | 4.183 |
| discrete.current_draw_1_vs_draw_2.n | 1 |
| discrete.current_draw_1_vs_draw_2.mean | 7.584 |
| discrete.current_draw_1_vs_draw_2.median | 7.584 |
| discrete.binary_signed_shift_percentage_points | — |

## ensemble_mean

### Status

| Metric | Value |
| --- | --- |
| current.statuses.scored | 12 |
| current.scored_rungs.aggregate | 12 |
| current.failed_question_ids | [] |
| trimmed.statuses.scored | 6 |
| trimmed.scored_rungs.aggregate | 6 |
| trimmed.failed_question_ids | [] |

### Cost

| Metric | Value |
| --- | --- |
| current.n_calls | 12 |
| current.prompt_tokens.mean | 3000 |
| current.prompt_tokens.median | 3000 |
| current.completion_tokens.mean | 900 |
| current.completion_tokens.median | 900 |
| current.reasoning_tokens.mean | 600 |
| current.reasoning_tokens.median | 600 |
| current.elapsed_s.mean | 0.003 |
| current.elapsed_s.median | 0.003 |
| current.cost_usd.total | 0.036 |
| current.cost_usd.mean | 0.003 |
| current.cost_usd_n | 12 |
| trimmed.n_calls | 6 |
| trimmed.prompt_tokens.mean | 3000 |
| trimmed.prompt_tokens.median | 3000 |
| trimmed.completion_tokens.mean | 900 |
| trimmed.completion_tokens.median | 900 |
| trimmed.reasoning_tokens.mean | 600 |
| trimmed.reasoning_tokens.median | 600 |
| trimmed.elapsed_s.mean | 0.003 |
| trimmed.elapsed_s.median | 0.003 |
| trimmed.cost_usd.total | 0.018 |
| trimmed.cost_usd.mean | 0.003 |
| trimmed.cost_usd_n | 6 |

### Per question

| Question | Batch | Type | Title | Resolution | Current mean | Trimmed | Difference | Trimmed vs draw 1 | Draw 1 vs 2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | — | binary | Same title | False | 0.5362 | 45.86 | 45.32 | 32.65 | 7.973 |
| 102 | — | multiple_choice | Multiple choice | A | 10.47 | 2.839 | -7.634 | 5.861 | 15.74 |
| 103 | — | numeric | Numeric | 55.5 | 20.01 | 12.84 | -7.172 | 3.175 | 1.645 |
| 104 | — | discrete | Discrete | above_upper_bound | -1577 | -1577 | 0 | 1.922 | 2.517 |
| 105 | — | multiple_choice | Multiple choice fixture | A | 9.514 | -10.87 | -20.39 | 14.17 | 13.57 |
| 108 | — | binary | After release | True | -17.73 | 16.09 | 33.82 | 29.53 | 30.85 |

### Paired rows and exclusions

| Paired units | Excluded questions |
| --- | --- |
| 6 | 0 |

### Absolute scores

| Metric | Value |
| --- | --- |
| current.mean_peer_points | -259.1 |
| current.n | 12 |
| current.by_type.binary.n | 4 |
| current.by_type.binary.mean_peer_points | -8.595 |
| current.by_type.multiple_choice.n | 4 |
| current.by_type.multiple_choice.mean_peer_points | 9.993 |
| current.by_type.numeric.n | 2 |
| current.by_type.numeric.mean_peer_points | 20.01 |
| current.by_type.discrete.n | 2 |
| current.by_type.discrete.mean_peer_points | -1577 |
| current.current_draw_1.mean_peer_points | -261.8 |
| current.current_draw_1.n | 6 |
| current.current_mean_of_draws.mean_peer_points | -259.1 |
| current.current_mean_of_draws.n | 6 |
| trimmed.mean_peer_points | -251.7 |
| trimmed.n | 6 |
| trimmed.by_type.binary.n | 2 |
| trimmed.by_type.binary.mean_peer_points | 30.98 |
| trimmed.by_type.multiple_choice.n | 2 |
| trimmed.by_type.multiple_choice.mean_peer_points | -4.017 |
| trimmed.by_type.numeric.n | 1 |
| trimmed.by_type.numeric.mean_peer_points | 12.84 |
| trimmed.by_type.discrete.n | 1 |
| trimmed.by_type.discrete.mean_peer_points | -1577 |
| paired_difference_by_type.binary.mean_difference | 39.57 |
| paired_difference_by_type.binary.n | 2 |
| paired_difference_by_type.discrete.mean_difference | 0 |
| paired_difference_by_type.discrete.n | 1 |
| paired_difference_by_type.multiple_choice.mean_difference | -14.01 |
| paired_difference_by_type.multiple_choice.n | 2 |
| paired_difference_by_type.numeric.mean_difference | -7.172 |
| paired_difference_by_type.numeric.n | 1 |

### Binary

| Metric | Value |
| --- | --- |
| current.draws.mean_brier | 0.2889 |
| current.draws.mean_forecast | 0.471 |
| current.draws.yes_rate | 0.5 |
| current.draws.forecast_minus_yes_rate | -0.02899 |
| current.draws.n_forecasts | 4 |
| current.draws.reliability | [{"count":0,"lower":0.0,"mean_forecast":null,"observed_frequency":null,"upper":0.2},{"count":1,"lower":0.2,"mean_forecast":0.2920333333333333,"observed_frequency":1.0,"upper":0.4},{"count":2,"lower":0.4,"mean_forecast":0.4957333333333333,"observed_frequency":0.0,"upper":0.6},{"count":1,"lower":0.6,"mean_forecast":0.6005333333333334,"observed_frequency":1.0,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| current.draws.ece | 0.5247 |
| current.draws.n_observations | 4 |
| current.draws.interval_90 | [0.4957333333333333,0.5537166666666666] |
| current.draws.resamples | 5000 |
| current.draws.bootstrap_unit | question |
| current.per_question_mean.mean_brier | 0.2762 |
| current.per_question_mean.mean_forecast | 0.471 |
| current.per_question_mean.yes_rate | 0.5 |
| current.per_question_mean.forecast_minus_yes_rate | -0.02899 |
| current.per_question_mean.n_forecasts | 2 |
| current.per_question_mean.reliability | [{"count":0,"lower":0.0,"mean_forecast":null,"observed_frequency":null,"upper":0.2},{"count":0,"lower":0.2,"mean_forecast":null,"observed_frequency":null,"upper":0.4},{"count":2,"lower":0.4,"mean_forecast":0.47100833333333336,"observed_frequency":0.5,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| current.per_question_mean.ece | 0.02899 |
| current.per_question_mean.n_observations | 2 |
| current.per_question_mean.interval_90 | [0.028991666666666638,0.5537166666666666] |
| current.per_question_mean.resamples | 5000 |
| current.per_question_mean.bootstrap_unit | question |
| trimmed.mean_brier | 0.107 |
| trimmed.mean_forecast | 0.3982 |
| trimmed.yes_rate | 0.5 |
| trimmed.forecast_minus_yes_rate | -0.1018 |
| trimmed.n_forecasts | 2 |
| trimmed.reliability | [{"count":0,"lower":0.0,"mean_forecast":null,"observed_frequency":null,"upper":0.2},{"count":1,"lower":0.2,"mean_forecast":0.20906666666666665,"observed_frequency":0.0,"upper":0.4},{"count":1,"lower":0.4,"mean_forecast":0.5873,"observed_frequency":1.0,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| trimmed.ece | 0.3109 |
| trimmed.n_observations | 2 |
| trimmed.interval_90 | [0.20906666666666665,0.41269999999999996] |
| trimmed.resamples | 5000 |
| trimmed.bootstrap_unit | question |

### Multiple choice

| Metric | Value |
| --- | --- |
| current.mean_resolved_probability | 0.3721 |
| current.top_option_hit_rate | 0.5 |
| current.mean_multiclass_brier | 0.6046 |
| current.n_forecasts | 4 |
| current.calibration_observations | 12 |
| current.reliability | [{"count":0,"lower":0.0,"mean_forecast":null,"observed_frequency":null,"upper":0.2},{"count":9,"lower":0.2,"mean_forecast":0.30111239614878565,"observed_frequency":0.2222222222222222,"upper":0.4},{"count":3,"lower":0.4,"mean_forecast":0.42999614488697646,"observed_frequency":0.6666666666666666,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| current.ece | 0.1183 |
| current.n_observations | 12 |
| current.interval_90 | [0.0502262419774714,0.18644427980221878] |
| current.resamples | 5000 |
| current.bootstrap_unit | question |
| trimmed.mean_resolved_probability | 0.321 |
| trimmed.top_option_hit_rate | 0.5 |
| trimmed.mean_multiclass_brier | 0.6987 |
| trimmed.n_forecasts | 2 |
| trimmed.calibration_observations | 6 |
| trimmed.reliability | [{"count":0,"lower":0.0,"mean_forecast":null,"observed_frequency":null,"upper":0.2},{"count":5,"lower":0.2,"mean_forecast":0.3140385203603747,"observed_frequency":0.4,"upper":0.4},{"count":1,"lower":0.4,"mean_forecast":0.42980739819812636,"observed_frequency":0.0,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| trimmed.ece | 0.1433 |
| trimmed.n_observations | 6 |
| trimmed.interval_90 | [0.0,0.2865382654654175] |
| trimmed.resamples | 5000 |
| trimmed.bootstrap_unit | question |

### Pooled calibration

| Metric | Value |
| --- | --- |
| current.reliability | [{"count":0,"lower":0.0,"mean_forecast":null,"observed_frequency":null,"upper":0.2},{"count":10,"lower":0.2,"mean_forecast":0.30020448986724035,"observed_frequency":0.3,"upper":0.4},{"count":5,"lower":0.4,"mean_forecast":0.45629102026551915,"observed_frequency":0.4,"upper":0.6},{"count":1,"lower":0.6,"mean_forecast":0.6005333333333334,"observed_frequency":1.0,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| current.ece | 0.04269 |
| current.n_observations | 16 |
| current.interval_90 | [0.04268541666666662,0.5102291666666666] |
| current.resamples | 5000 |
| current.bootstrap_unit | question |
| trimmed.reliability | [{"count":0,"lower":0.0,"mean_forecast":null,"observed_frequency":null,"upper":0.2},{"count":6,"lower":0.2,"mean_forecast":0.29654321141142337,"observed_frequency":0.3333333333333333,"upper":0.4},{"count":2,"lower":0.4,"mean_forecast":0.5085536990990632,"observed_frequency":0.5,"upper":0.6},{"count":0,"lower":0.6,"mean_forecast":null,"observed_frequency":null,"upper":0.8},{"count":0,"lower":0.8,"mean_forecast":null,"observed_frequency":null,"upper":1.0}] |
| trimmed.ece | 0.02973 |
| trimmed.n_observations | 8 |
| trimmed.interval_90 | [0.004796910510486585,0.25997499999999996] |
| trimmed.resamples | 5000 |
| trimmed.bootstrap_unit | question |

### Continuous forecasts

| Metric | Value |
| --- | --- |
| current.overall.pits | [0.6161748821094386,0.590885891637345,1.0,1.0] |
| current.overall.mean_absolute_deviation_from_half | 0.3018 |
| current.overall.coverage.50 | 0.5 |
| current.overall.coverage.80 | 0.5 |
| current.overall.coverage.90 | 0.5 |
| current.overall.histogram_5_bins | [0,0,1,1,2] |
| current.overall.n | 4 |
| current.by_type.discrete.pits | [1.0,1.0] |
| current.by_type.discrete.mean_absolute_deviation_from_half | 0.5 |
| current.by_type.discrete.coverage.50 | 0 |
| current.by_type.discrete.coverage.80 | 0 |
| current.by_type.discrete.coverage.90 | 0 |
| current.by_type.discrete.histogram_5_bins | [0,0,0,0,2] |
| current.by_type.discrete.n | 2 |
| current.by_type.numeric.pits | [0.6161748821094386,0.590885891637345] |
| current.by_type.numeric.mean_absolute_deviation_from_half | 0.1035 |
| current.by_type.numeric.coverage.50 | 1 |
| current.by_type.numeric.coverage.80 | 1 |
| current.by_type.numeric.coverage.90 | 1 |
| current.by_type.numeric.histogram_5_bins | [0,0,1,1,0] |
| current.by_type.numeric.n | 2 |
| trimmed.overall.pits | [0.5699004332792501,1.0] |
| trimmed.overall.mean_absolute_deviation_from_half | 0.285 |
| trimmed.overall.coverage.50 | 0.5 |
| trimmed.overall.coverage.80 | 0.5 |
| trimmed.overall.coverage.90 | 0.5 |
| trimmed.overall.histogram_5_bins | [0,0,1,0,1] |
| trimmed.overall.n | 2 |
| trimmed.by_type.discrete.pits | [1.0] |
| trimmed.by_type.discrete.mean_absolute_deviation_from_half | 0.5 |
| trimmed.by_type.discrete.coverage.50 | 0 |
| trimmed.by_type.discrete.coverage.80 | 0 |
| trimmed.by_type.discrete.coverage.90 | 0 |
| trimmed.by_type.discrete.histogram_5_bins | [0,0,0,0,1] |
| trimmed.by_type.discrete.n | 1 |
| trimmed.by_type.numeric.pits | [0.5699004332792501] |
| trimmed.by_type.numeric.mean_absolute_deviation_from_half | 0.0699 |
| trimmed.by_type.numeric.coverage.50 | 1 |
| trimmed.by_type.numeric.coverage.80 | 1 |
| trimmed.by_type.numeric.coverage.90 | 1 |
| trimmed.by_type.numeric.histogram_5_bins | [0,0,1,0,0] |
| trimmed.by_type.numeric.n | 1 |

### Movement

| Metric | Value |
| --- | --- |
| overall.trimmed_vs_current_draw_1.n | 6 |
| overall.trimmed_vs_current_draw_1.mean | 14.55 |
| overall.trimmed_vs_current_draw_1.median | 10.01 |
| overall.current_draw_1_vs_draw_2.n | 6 |
| overall.current_draw_1_vs_draw_2.mean | 12.05 |
| overall.current_draw_1_vs_draw_2.median | 10.77 |
| overall.binary_signed_shift_percentage_points.n | 2 |
| overall.binary_signed_shift_percentage_points.mean | -7.282 |
| overall.binary_signed_shift_percentage_points.median | -7.282 |
| binary.trimmed_vs_current_draw_1.n | 2 |
| binary.trimmed_vs_current_draw_1.mean | 31.09 |
| binary.trimmed_vs_current_draw_1.median | 31.09 |
| binary.current_draw_1_vs_draw_2.n | 2 |
| binary.current_draw_1_vs_draw_2.mean | 19.41 |
| binary.current_draw_1_vs_draw_2.median | 19.41 |
| binary.binary_signed_shift_percentage_points.n | 2 |
| binary.binary_signed_shift_percentage_points.mean | -7.282 |
| binary.binary_signed_shift_percentage_points.median | -7.282 |
| multiple_choice.trimmed_vs_current_draw_1.n | 2 |
| multiple_choice.trimmed_vs_current_draw_1.mean | 10.01 |
| multiple_choice.trimmed_vs_current_draw_1.median | 10.01 |
| multiple_choice.current_draw_1_vs_draw_2.n | 2 |
| multiple_choice.current_draw_1_vs_draw_2.mean | 14.66 |
| multiple_choice.current_draw_1_vs_draw_2.median | 14.66 |
| multiple_choice.binary_signed_shift_percentage_points | — |
| numeric.trimmed_vs_current_draw_1.n | 1 |
| numeric.trimmed_vs_current_draw_1.mean | 3.175 |
| numeric.trimmed_vs_current_draw_1.median | 3.175 |
| numeric.current_draw_1_vs_draw_2.n | 1 |
| numeric.current_draw_1_vs_draw_2.mean | 1.645 |
| numeric.current_draw_1_vs_draw_2.median | 1.645 |
| numeric.binary_signed_shift_percentage_points | — |
| discrete.trimmed_vs_current_draw_1.n | 1 |
| discrete.trimmed_vs_current_draw_1.mean | 1.922 |
| discrete.trimmed_vs_current_draw_1.median | 1.922 |
| discrete.current_draw_1_vs_draw_2.n | 1 |
| discrete.current_draw_1_vs_draw_2.mean | 2.517 |
| discrete.current_draw_1_vs_draw_2.median | 2.517 |
| discrete.binary_signed_shift_percentage_points | — |
