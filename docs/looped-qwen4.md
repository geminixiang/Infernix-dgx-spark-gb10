# Looped Qwen4-35B-A3B (recurrent depth sidecar)

Runs [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) on the
Qwen4-35B-A3B artifact: the core layers `[12, 28)` (4 `[3 GDN + 1 QSA]` macro-blocks) run `T` times per token, the
extra passes entering through a workspace entry and mixing the previous pass's core exit before layers 15/19/23/27.

## Use

```bash
hf download sliderforthewin/Looped-Qwen4-35B-A3B --include "sushi/default_t3/*" --local-dir ./looped
INFERNIX_LOOP_DIR=./looped/sushi/default_t3 INFERNIX_LOOP_DEPTH=3 ./tools/run_qwen4_35b.sh
```

- `INFERNIX_LOOP_DIR`: a sushi-compat `looped_qwen4_exp_v1` sidecar directory (`loop_adapter_mlx.{json,safetensors}`).
  Only that export is accepted (folded `tanh` gates, `delta_rms_match`, `rms_match`, core-exit mixers, no LoRAs, no
  LoopCD); anything else is refused at load.
- `INFERNIX_LOOP_DEPTH`: passes `T` (default: the sidecar's `num_passes`, at most `max_trained_passes`). `T = 1` is
  the stock model.
- `INFERNIX_LOOP_MAX_COLUMNS` (default 32768): the largest call; the anchor and state buffers are sized for it.

## How it is wired

- `TextConfig::loop` (config.cpp `apply_loop`): pass `p >= 1` of core layer `l` is the virtual layer
  `40 + (p - 1) * 16 + (l - 12)`, appended to `layer_types` and `compact_layer_indices`. Every per-layer state
  (GDN recurrent + conv state, QSA KV pages and tails, verification replay records, prefix-cache state groups and
  their restore events) is sized and indexed through those, so each pass keeps its own state while sharing the
  physical layer's weights. KV per token grows by `(T - 1) * 4 / 10` attention layers (1.8x at `T = 3`).
- `Forward::run_looped`: prelude, anchor copy, `T` core passes (`loop_pass_` selects the virtual layer in `mixer()`),
  coda. Entry and mixers are `ops::loop_*` + `lowrank_shrink` / `lowrank_expand` (src/ops/loop_adapter), applied in
  1024-column chunks.
- Turned off when looped: the verify head/tail split, the prefill layer walk and the cross-layer pre-norm handoff.
- `gdn_replay_fold` registers the looped GDN geometries (42 and 54 layers of 16x32 heads).

## Verification

`INFERNIX_LOOP_DUMP=DIR` makes the first eager call write every entry/mixer operand; `tools/loop_check.py DIR SIDECAR`
recomputes them in float64 from the sidecar (transcribing `looped_qwen_next/mlx_sidecar.py`). On real activations
99.95-99.99% of the BF16 outputs are within 1 ulp of the correctly rounded reference, against 80-95% for deliberately
wrong references (other pass's gates, no delta, identity), and the error equals the BF16 rounding floor.

## Measured (1x DGX Spark GB10, eugene-kamenev FastQ-RHT16 artifact, MTP + n-gram speculation, int8 KV, 2026-12-06)

Same build, same artifact, `T = 1` (stock) vs `T = 3` (looped):

| | T = 1 | T = 3 |
|---|---|---|
| AIME 2026 (MathArena, 30 problems x 4 samples, thinking, temp 1.0) | 82/120 = 68.3% | **90/120 = 75.0%** |
| AIME per problem (mean of 4 samples) | better on 3 | better on 8 (19 ties; sign test p = 0.23) |
| LiveCodeBench v6 (60-problem stratified subset, all private tests) | 32/60 | 31/60 |
| pi coding-agent bug-fix tasks (4 tasks x 2) | 8/8 | 8/8 |
| Needle in a haystack, 100K and 1.03M tokens x 3 depths | 6/6 | 6/6 |
| Decode, code / prose (single stream) | 147 / 111 tok/s | 85 / 69 tok/s |
| Prefill, 8K-127K tokens | ~5,400 tok/s | ~2,870 tok/s |
| Aggregate decode, 8 streams | 263 tok/s | 169 tok/s |
| int8 KV for 1M tokens | ~12 GiB | ~21 GiB |

AIME trends towards the looped model but is not significant at this size; LiveCodeBench shows no difference.
The adapter author's own numbers (H100, vLLM, official FP8 weights) are larger; this artifact quantizes the DiT
differently, which may matter for an adapter trained on FP8/BF16 hidden states.

## Controlled replication (2026-12-06, follow-up)

Author's exact suites (LCB v6 60 via Random(42), AIME 2024 + 2025), prompt builders and graders imported from
jasontitus/loopedqwen, author sampler (temp 0.6, top_p .95, top_k 20, min_p 0, seed 42+i, xhigh, 28,672 cap,
stop-only), and no engine interventions (`--reasoning-loop off --no-thinking-answer-room`, verify-time draft expert
pruning 0). 2x2 over depth and routed-expert activation precision:

| arm | LCB | AIME24 | AIME25 | total | length-capped |
|---|---|---|---|---|---|
| T1, A4 experts | 35/60 | 27/30 | 26/30 | 88/120 | 22 |
| T3, A4 experts | 35/60 | 26/30 | 27/30 | 88/120 | 23 |
| T1, A16 experts | 37/60 | 27/30 | 27/30 | 91/120 | 22 |
| T3, A16 experts | 35/60 | 26/30 | 22/30 | 83/120 | 28 |
| author T1 / T3 (H100 vLLM FP8) | 29 / 40 | 26 / 28 | 26 / 27 | 81 / 95 | |

Paired T1 -> T3: A4 6 gains / 6 losses; A16 4 / 12 (sign p = 0.08). Teacher-forced NLL on 86K tokens of the stock
model's own reasoning traces (held-out problems): T3 lowers NLL by 0.7 % (A4) and 0.3 % (A16), against 4.7 % on the
author's validation set. The adapter acts in the trained direction but its effect is far too small here to move task
scores; this engine's stock T1 already scores near the author's T3. Not a wiring problem (ops verified to the BF16
floor, schedule audited against the scorecard backend); A16 experts do not rescue it, so W4A4 alone is not the cause.
The loader now refuses a depth other than the sidecar's folded `num_passes` (except the T=1 bypass) and any tensor it
does not consume. `tools/run_qwen4_35b.sh` appends `$EXTRA_ARGS`.

### Author's own engine (2026-12-07)

Same suites/sampler on the author's stack: vLLM (`vllm/vllm-openai:qwen4`) + `Qwen/Qwen4-35B-A3B-FP8` + the author's
`vllm_looped_qwen4_exp` plugin (looped-qwen-next e3c3dff; the older `vllm_looped_qwen38` plugin cannot load
`ckpt_best`: it expects flat, non-zero-centred norm weights), FP8 KV, no prefix cache, no MTP, `ckpt_best`, omega 0:

| arm | LCB | AIME24 | AIME25 | total |
|---|---|---|---|---|
| vLLM FP8 T1 | 34/60 | 27/30 | 28/30 | 89/120 |
| vLLM FP8 T3 | 37/60 | 27/30 | 29/30 | 93/120 |

Paired T1 -> T3: 9 gains / 5 losses (sign p = 0.42). The author's T3 (95) reproduces; the author's T1 (81) does not:
stock T1 scores 88-91 on both engines, so most of the published +14 is baseline sampling variance.
