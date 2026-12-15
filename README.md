# llama-cpp-p100-patches

37 performance patches for [llama.cpp](https://github.com/ggml-org/llama.cpp),
generated against **`v1.1.1`** and developed and measured on a
**Tesla P100 (GP100, sm_60)**.

日本語版: [README.ja.md](README.ja.md)

```console
$ nix build github:peruginia/llama-cpp-p100-patches#llama-cpp-sm60
```

GP100 is the reason this exists. Alone among Pascal chips it has no DP4A and
has full-rate HFMA2 — so llama.cpp's quantized matmul paths fall back to
emulation and cuBLAS, while the one instruction the card is genuinely good at
goes unused. The patches named `sm60` exploit that asymmetry.

**But only 8 of the 37 are gated to Pascal-era hardware.** One more changes an
unconditional constant that every GPU sees. The remaining 28 are not
hardware-scoped at all — kernel fusions, index-arithmetic fixes, two host-side
sampler paths, five scheduler patches, two `top_k` paths that avoid sorting a
whole row, gather kernels whose launch geometry matches the work, and two lookup
tables staged in shared memory — though four of those only fire on gated
delta-net models and one needs a specific model architecture.

Patches 33–47 come from one workload: a 48-layer sparse-attention MoE with its
routed experts in host memory, at a 262,144-token context. Most of them are
**off by default** behind an environment variable, because what they are worth
depends on how much of the model is offloaded. On that model, measured on
`v0.4.0` for 32–46 (47 came later), and with both arms built from this
repository, they are worth **−58.8% on a fresh 40k prefill**
(431 → 177 s) and **−52% on decode at 40k** (about 101 → 49 ms/token) against the
31-patch set — the arms differ in server options too, which is the point of them;
see [docs/patches.md](docs/patches.md).
63 is a later follow-up on the same Qwen4 model: it targets the prompt-processing
expert matmuls rather than attention/offload, and is selected on sm_60 without an
environment switch.
Every row in the table below carries a scope tag, and
[docs/patches.md](docs/patches.md) is grouped by it.

Every patch has a measurement behind it, and the measurements — including the
alternatives that were tried and rejected — are in the comments the patches add
to the source, except for 33–47 and 63, whose measurements are in
[docs/patches.md](docs/patches.md) instead.

## What the set is worth

**The current set is generated against `v1.1.1`, and this is what it is worth on
that tree.** Measured with Qwen3.8-27B UD-Q4_K_XL (`qwen35`, 27.32 B parameters,
16.44 GiB, all layers on the GPUs, `-ngl 99 -fa 1`), on the two P100s in this
machine (layer split, CUDA 12.2, driver 580.178.04), arms interleaved, ≤42 °C
before each run, four rounds with the first discarded:

| Workload | Stock `v1.1.1` | Patched `v1.1.1` | |
|---|---:|---:|---:|
| `llama-bench -p 512 -n 64 -r 3`, pp512 | 142.3 t/s | 142.3 t/s | 0.0% |
| `llama-bench -p 512 -n 64 -r 3`, tg64 | 12.98 t/s | **17.40 t/s** | **+34.0%** |
| `llama-server`, no speculation, decode | 12.95 t/s | **17.37 t/s** | **+34.1%** |
| `llama-server` + MTP (`draft-mtp`, n-max 4, p-min 0.75) | 17.00 t/s | **20.24 t/s** | **+19.0%** |

The server rows are a fixed 256-token generation at temperature 0 (same prompt
both arms), timing taken from the server's own `timings`; the stock MTP figure
is the mean of 17.19 and 16.80. The set is worth the most where the batch is one
token wide: with MTP the verify batch is five wide and the gain drops to +19.0%,
so `llama-bench tg` overstates what the production workload gets. Against the
`v0.6.0` set, on the same model and board, the rebase is not a regression:
`llama-bench` pp512 134.8 → 142.3 t/s (+5.6%, upstream's), tg64 16.60 → 17.40
(+4.8%) and server+MTP 19.5 → 20.2 t/s. The `v1.1.1` set also passes
`test-backend-ops` with no failures on either P100, including the 216 `kv_rows`
cases that stock skips on Pascal — see Status.

**45 is worth the most at long context, where the dense path pays for the whole
used cache.** On Qwen4-35B-A3B IQ4_XS (2xP100, q4_0 cache, one slot,
`llama-server`, prompt processing / decode t/s): 19k 638/39.4 → 634/42.9 (prefill
stays dense below ~40k of used context, where it is still faster), 67k
487/27.9 → **541/39.9**, 134k 356/19.9 → **516/36.3**, 180k 302/16.7 →
**500/33.0**. At 180k the sparse path reads about 2k cells per query where the
dense one reads all 180k behind a mask; what it costs is the index load per row,
which is why the kernel choice (tile for prompt processing, vec for decode)
decides the win. `--spec-type draft-mtp` costs about 20% of prefill and half the
decode at that depth, and more than one server slot keeps the dense prefill, so
the number above is a `--parallel 1` number; both are measured in
[docs/patches.md](docs/patches.md).

**63 attacks the other half of long-context prompt processing: the Qwen4 MoE
expert matmuls.** On sm_60 the experts are computed by `MUL_MAT_ID` through
MMQ, where upstream has no DP4A and emulates every 4×int8 dot with four chained
`vmad`. 63 replaces the int8 MMQ tiles and dot with half2 tiles and HFMA2 for
the three expert types (IQ4_XS, Q4_K, Q5_K), folds the block scales into the
tiles, and converts the F32/BF16 activations directly to half2 instead of
quantizing them to q8_1 first. On Qwen4-35B-A3B IQ4_XS (2×P100, q4_0 KV,
`--parallel 1`, no MTP, `-ub 2048`) the same-session A/B at 67k prefill is
557.0 → **638.1 t/s (+14.6%)** with decode unchanged (39.3 → 39.3 t/s); 16k and
180k prefill are ~756 and ~598 t/s against ~635 and ~500–513 before, and
fixed-text perplexity is slightly lower (6.4293 → **6.3805**). The same path is
gated to sm_60 cc 6.0 and those types; details and tests are in
[docs/patches.md](docs/patches.md).

**Everything below this point is the older, broader measurement**, taken before
`v1.1.0` on the models in the table; read its numbers as the value of each patch
idea, not as what the current tree does.

Against stock on the same card — rows 1 and 2 against `b10133` at the same
server options as the patched arm, row 3 against `v0.4.0` (see below for why its
options differ):

| Model | Stock | Patched | |
|---|---:|---:|---:|
| Qwen3.5 9B dense (Q4_1, MTP head Q4_1) | 76.99 t/s | **136.11 t/s** | **+76.8%** |
| Qwen3.6 35B-A3B MoE (Q2_K_XL, dense layers Q5_1) | 67.01 t/s | **120.57 t/s** | **+79.9%** |
| Qwen3.8-Flash-Next MoE (UD-IQ3_XXS, q4_0 KV, ctx 262,144, 40k deep) | 8.63 t/s | **20.47 t/s** | **+137%** |

End-to-end decode throughput from `llama-server`, geometric mean over three
prompts, MTP speculative decoding (n-max 4, p-min 0.75) and a realistic sampler
(temperature 0.7, top-p 0.8, top-k 20). Arms interleaved, order reversed for the
second half, GPU cooled to ≤58 °C before each arm: six rounds for the dense model
(SD 0.19% stock / 0.08% patched), four for the MoE (0.16% / 0.12%).

The third row is measured differently and is the newest: that model has no MTP
head, so it is plain greedy decode with no speculation, 64 tokens at a 40k-token
depth, best of five reps, two rounds. Both arms run at ctx 262,144 with a q4_0 KV
cache; stock runs the options stock can run (`--n-cpu-moe 44`, ubatch 1024) and
the patched arm runs the ones the patches make reachable (`--n-cpu-moe 48`,
ubatch 6144 and the environment variables in
[docs/patches.md](docs/patches.md), which since `v0.5.0` must include
`LLAMA_QWEN4EXP_HC_FOLD=1` and `GGML_SCHED_SPLIT_INPUTS_CAP=1`) — on this model that *is* the win, since the
configuration is what the code buys. Prefill moves with it: a fresh 40k prompt
takes 413 s stock against **177.5 s** patched (97.6 → **227.4 t/s**, +133%). Of the
decode gain, patches 01–31 account for 8.63 → 9.87 t/s and 32–46 for the rest.
Stock is three rounds there, the patched arm two; the stock prefill spread
(423 / 413 / 403 s) is the host page cache warming to 41 GB of weights.

Both runs predate patches 29 and 30. The dense model is all Q4_1/Q5_1, so it is
unaffected; the MoE model carries 31.7% of its bytes in IQ3_XXS and 47.9% in
IQ2_XS, and picks up about 1% from patch 29 and 1.5% from patch 30 in separate
two-round A/Bs, so its figure is a slight underestimate.

**The table also predates the `v0.2.0` rebase**, and stock-vs-patched has not
been re-taken on `v0.2.0`. What was measured for the rebase is the upgrade
itself — the patched `b10133` build against the patched `v0.2.0` one, on the same
card with `llama-bench` (`-ngl 56 -fa 1`, arms interleaved, first round discarded,
three rounds each): 9B dense pp512 +1.15% / tg64 +0.15%, MoE pp512 −0.03% /
tg64 +0.47%. That bounds the rebase as a non-regression; it does not restate what
the set is worth against stock `v0.2.0`.

**The `v0.4.0`, `v0.5.0` and `v0.6.0` rebases add a further gap**: neither the
stock-vs-patched table above nor the `v0.2.0` non-regression check has been
re-taken against the tree that now ships, so both numbers are three unmeasured
rebases removed from what actually runs. The `v0.5.0` and `v0.6.0` rebases were
measured against the previous set instead, below.

**The `v0.5.0` rebase was measured against the `v0.4.0` set** on the rows 1 and 2
models (`llama-bench -ngl 99 -fa 1 -p 512 -n 64 -r 3`, four rounds, order
reversed every other round, ≤56 °C): 9B pp512 607.4 → 628.1 t/s (+3.4%) and
tg64 73.70 → 73.72 (±0.0%); 35B-A3B pp512 467.8 → 475.0 (+1.5%) and tg64
80.56 → 81.34 (+1.0%). The prompt-processing gain is upstream's (stock `v0.4.0`
→ `v0.5.0` moved it by the same amount). Decode would have lost 1.0% and 1.5%:
upstream stopped using `l2_norm` on gated delta-net models, so 18's L2-norm
fusion no longer fires, and 48 takes its place (with 48 off, tg64 is 72.93 and
79.39). With MTP (n-max 4, p-min 0.75) the 35B-A3B costs 23.86 → 23.80 ms per
draft-verify step. Perplexity on a fixed 80-chunk text is unchanged by the set
on both tags (9B 4.3850 / 4.3850 on `v0.4.0`, 4.3847 / 4.3851 on `v0.5.0`;
35B-A3B 4.0819 / 4.0818 and 4.0808 / 4.0809).

**The `v0.6.0` rebase was measured against the `v0.5.0` set** on one P100. Wikitext
perplexity is identical for the `v0.5.0` set, the `v0.6.0` set and stock `v0.6.0`:
9B 4.3776, 35B-A3B 4.0752, 27B 3.6095. With MTP, greedy output on the 9B and the
35B-A3B is bit-identical between the two sets; the 27B fully on the GPU is
bit-identical too (tg 22.06 → 22.2 t/s). The 27B with CPU offload is already
run-to-run nondeterministic on `v0.5.0`, and its decode is within noise (tg64
median about −1.6%, below that configuration's ±12% run-to-run noise). On the
sparse-attention MoE in a production-style configuration (ctx 262,144): at 40k
depth decode 18.26 → 19.19 t/s (+5.1%), prefill about 270 → 278 t/s, peak VRAM
14,975 → 14,439 MiB; at 210k depth prefill 224.5 → 257.3 t/s (+15%), decode
10.23 → 11.75 t/s, peak VRAM 14,971 → 14,393 MiB. The long-context recall
benchmark (26 questions × 3 haystacks of 40k, 130k and 210k tokens) went 61/78 →
63/78, McNemar exact p = 0.625, i.e. no difference. Greedy output on this model is
not bit-identical to the `v0.5.0` set (2 of 3 prompts diverge after about 30
tokens), because upstream's k-pool replaces 44.

**Rows 1 and 2 also predate patches 32–46**, which were developed on the model in
row 3. Nine of the thirteen are off by default. Of the four that are not, two fire
only on that one model architecture (42, 45), one changes an MMQ tile for
IQ4_NL on no-DP4A cards (40), and one is a host-side change that does nothing
until the expert cache uses it (34) — so on the models in rows 1 and 2 the set
should behave as it did before. Of the two added at `v0.5.0`, 47 is off by default;
48 was on by default and fired on those models' gated delta-net layers (it is in the
`v0.5.0` measurement above), and was deleted at `v0.6.0`.

That was measured rather than assumed, on a dense 27B model this card still has
locally (IQ3_XXS/IQ4_XS, all layers on the GPU, `llama-bench -fa 1 -ctk q4_0
-ctv q4_0`, six rounds with the arm order rotated): against the published
31-patch set, pp512 138.23 → 138.48 t/s and tg64 22.84 → 22.84 t/s, dropping each
arm's first round, where a cold start costs 0.4–2.0% depending on the arm. A third
arm with 43's fusions disabled (on `v0.4.0`, before 43 was deleted) landed in the
same place — that arm bounds the matcher's overhead, not the fusions themselves,
since a model without hyper-connections never matches them. An earlier four-round run that always
measured the arms in the same order had put the patched arm 0.4% behind on tg64;
rotating the order removed it, which is why the rotation is in the protocol.

This is the whole set against no patches. It is **not** the sum of the per-patch
numbers below, which were each measured against the stack as it stood at the
time and do not compose.

## Status

- All 37 patches are generated against llama.cpp **`v1.1.1`**, where they
  apply at **zero fuzz and zero offset** (`nix flake check` verifies both, and
  that the file list matches the ordered list in `nix/patches.nix`). 45's
  CUDA-side gate is checked by `test-backend-ops -o FLASH_ATTN_EXT`
  (8,983/8,983, including all 216 `kv_rows` cases; opening the gate without the
  shape restrictions fails 190 of them). The
  `v0.5.0` rebase deleted 43 `fuse-hc-combine`, which upstream's own
  hyper-connection ops made redundant, and the `v0.6.0` rebase deleted 44
  `qwen4exp-qsa-block-key-cache` (upstream now ships its own k-pool for this
  architecture) and 48 `fuse-rms-norm-scale` (upstream fuses `RMS_NORM` + `SCALE`
  itself); see [docs/patches.md](docs/patches.md).
- The `v1.1.1` rebase deleted 04 `concat-non-cont-flat` (upstream's own flat
  1D kernel for small-`ne0` non-contiguous CONCAT, ggml-org/llama.cpp#33389)
  and moved the graph-fusion rules 18/19/20/23/24/25/27 from `ggml-cuda.cu`
  into `fusion.cu`, where upstream put them; the kernels and the rules are
  unchanged.
- The `v1.1.0` rebase deleted six patches that upstream caught up with: 08
  (`MUL_MAT_ID` always uses MMVQ on sm_60 upstream), 17 (the vectorized
  `RMS_NORM` path keeps the row in registers), 32 (upstream prefetches the next
  split's inputs), 39 (environment-gated GDN lane tuning; the kernel was
  reworked, so the knob no longer exists), 42 (upstream folds `1/hc` into the
  hyper-connection weights, `hc_prescaled`) and 46 (upstream ships
  `llama_moe_cache`). 45 `qwen4exp-qsa-sparse-gather` was **not** in the
  `v1.1.0` set (a version had to be rewritten on top of the new QSA/k-pool
  code); it returns at `v1.1.1` as 45 `qwen4exp-qsa-sparse-rows`.
  The rebase is measured against stock `v1.1.1` and against the `v0.6.0` set
  (see the paragraph above): decode is where the set is worth the most
  (+34.0% in `llama-bench`, +19.0% end to end with MTP), prefill is unchanged.
  The **per-patch** numbers below were all taken before `v1.1.0`, and upstream
  changed several of the kernels the patches touch (MMVQ tables, RMS_NORM, GDN,
  top-k, the scheduler), so a single patch is "not obviously wrong", not
  "still worth what it was".
  Coming from the `v0.4.0` set, two defaults changed: 42's weight fold now needs
  `LLAMA_QWEN4EXP_HC_FOLD=1` (deleted at `v1.1.0`), and on `v0.5.0` the
  offloaded sparse-attention MoE at ctx 262,144 / ubatch 6144 needed
  `GGML_SCHED_SPLIT_INPUTS_CAP=1` (47) to fit on a 16 GiB card.
- Not submitted upstream. Two are straightforward candidates — 11
  `penalties-direct` and 21 `sched-reset-lazy` are architecture-independent,
  bit-identical, and fall back to the original path on any input they do not
  handle. 28 `top-k-partial` is CUDA-only instead: its `__shfl_xor_sync` call
  takes cub's 3-argument form, which the HIP vendor header maps to a
  4-argument macro, and its kernels assume a 32-lane warp throughout, so the
  whole block is guarded off with `#if !defined(GGML_USE_HIP)` and HIP builds
  keep using upstream's own fallback (its radix top-k above `ncols = 1024`, a
  full sort at or under it) untouched (see [docs/patches.md](docs/patches.md)).
  Nothing but time has kept any of them out.
- `test-backend-ops` on a P100 with the full set applied on `v1.1.1` (CUDA 12.2,
  sm_60): patched **22,058/22,058** tests passed (`-b CUDA1`; stock `v1.1.1`
  passed the same suite with no failures in the earlier comparison).
  The suite excludes the cases both builds abort on, an upstream `convert_func`
  assertion on sm_60 for `type_a=nvfp4` and for any strided (`k_v` != 0)
  quantized `MUL_MAT`:
  `-p '^(?!.*type_a=nvfp4)(?!.*k_v=[1-9])'`. `-o FLASH_ATTN_EXT` with
  `GGML_CUDA_FA_F16_KV_CHUNK=256` (the chunked path 31 adds): 0 errors, both
  backends pass. Two `v1.1.1` regressions the suite caught and this rebase fixes:
  the q8_1 activation cache (10) was never cleared per graph, so a graph that
  reused a tensor address got stale activations (192 failures), and the chunked
  flash-attention path (31) mishandled the new indexed per-query bias, so it now
  stays on the unchunked path when that bias is present. Throughput is in the
  paragraph above.
- 63's HFMA2 MMQ path is checked by `test-backend-ops -o MUL_MAT_ID` on the
  three expert types (IQ4_XS 6/6, Q4_K 94/94, Q5_K 5/5); the dense MMQ branch
  is not selected on sm_60, but forcing it locally for validation passed 307
  dense `MUL_MAT` cases with those types (the temporary test hook is not in the
  patch). Fixed-text perplexity on Qwen4-35B-A3B IQ4_XS, four 2048-token chunks
  of `p67k.txt`: 6.4293 ± 0.23792 → **6.3805 ± 0.23634**.
- `test-backend-ops` on a P100 with the full set applied on `v0.6.0`: the full
  suite aborts in both the stock and the patched build on an upstream assertion
  (`convert_func`) in strided (`k_v` ≥ 1) `MUL_MAT` cases of quantized types other
  than q4_0 and q8_0, so that whole family was excluded
  (`-p '^(?!type_a=(?!f32|f16|bf16|q4_0|q8_0)[^,]*,.*k_v=[1-9])'`); its 12 cases at
  `n` ≤ 8, the MMVQ path, pass in both builds. Without the family:
  patched **17,661/17,661**, stock 17,661/17,661, and patched with the
  sparse-attention MoE's runtime environment variables 17,661/17,661;
  `-o FLASH_ATTN_EXT` with `GGML_CUDA_FA_F16_KV_CHUNK=256` 3,991/3,991. On `v0.5.0`
  the full set scored 16,204/16,204 and the unpatched build all of its 16,168;
  there, with the environment variables the sparse-attention MoE runs with, and
  separately with 19/20 opted in, one case failed per full run — an n=1 `MUL_MAT`
  (`q5_1`, `q4_1`) that the unpatched build also failed intermittently (2 of 140
  isolated runs, against 0 of 140 patched). On `v0.4.0` the set scored 14,744 tests with
  two clean runs of three, and an earlier 13,352-test run on `v0.2.0` matched
  its unpatched build.
  Read those counts as *no reproducible failures* rather than *never a red line*:
  the suite draws fresh random inputs every run, and
  `ADD(type=f16,ne=[10,5,4,3],nr=[2,1,1,1],nf=2)` fails intermittently on the
  **unpatched `v0.4.0` build as well** — 5 of 15 runs of the ADD subset there,
  2 of 15 with 31 patches, 1 of 15 with all 44 — so the single red line is a
  tolerance-borderline case, not something the patches introduce.
  `TOPK_MOE(ne=[288,22,1,1],n_expert_used=8,with_norm=0)` behaves the same way at
  a lower rate. Most of 32–47 and 63 additionally have per-patch evidence against the
  model they were written for (bit-identity checks, perplexity, a long-context
  benchmark), and the set as a whole has a non-regression A/B on a dense 27B
  model, in [docs/patches.md](docs/patches.md). One does not: 34 has no effect on
  its own, which its entry says.
- Unless a patch says otherwise, its output is **bit-identical** to the
  unpatched build. A few do change output (09 where K needs three of the four
  warps, 12 at the widths it takes, 15 by design, 31 once the KV cache is
  longer than its chunk length, 35 where a MUL_MAT_ID moves from MMQ to MMVQ,
  36 where a speculative verify batch stops going through cuBLAS, 41 because
  its permutation is index-ascending where the sort it replaces was
  value-descending, 63 because it accumulates the expert dot in fp16) and say so
  with the evidence. Of those, 09, 12, 31 and 63 are
  **on by default**, and 15, 35, 36 and 41 are not. 22 is the one whose bit-identity is **measured rather than
  argued**: its `n_tokens <= 4` default comes from a dense and an MoE model
  staying identical there, not from a proof that a different compute-buffer
  layout cannot change a fusion decision. 47, off by default, caps the inputs
  of a split when enabled, which moves split boundaries and can move that
  layout too, so it makes no bit-identity claim. 19 and 20 are **off by default** and
  excluded from that default build: enabled, they are bit-identical on a dense
  model but produce non-deterministic MoE decode output (see docs/patches.md).
- **This repository is expected to shrink.** Anything upstream fixes should be
  deleted here rather than carried forward; the value is in the measurements as
  much as in the code.

## What's in it

Percentages are end-to-end throughput on the setup described below. Cells
giving µs, launch counts or ratios are **kernel-level only** — those patches
were individually at or below the end-to-end noise floor, and their entries in
[docs/patches.md](docs/patches.md) say so. The numbers are **not additive**:
each was measured against the stack as it stood at the time.

| # | Patch | Scope | Effect |
|---:|---|---|---|
| 01 | `vmad-dp4a-sm60` | sm_60 | +6.5–6.8% decode |
| 02 | `mmvq-rows-per-block-sm60` | pre-Turing | +23.0% (llama-bench tg32, Q4_0) |
| 05 | `mmvf-f32-pascal` | pre-Turing | +3.7–4.3% |
| 07 | `mmvq-moe-rows-sm60` | all archs | +1.9% decode |
| 09 | `mmvq-nwarps-small-k-sm60` | pre-Turing | +1.29% MoE decode |
| 10 | `mmvq-q8-1-activation-cache` | CUDA | +1.17% / +0.88%, ~0.5% less in this form |
| 11 | `penalties-direct` | host | +5.3% |
| 12 | `mmvq-f16-sm60` | sm_60 | +9.5% decode |
| 13 | `sampler-prefilter` | host | removes 2.2% of decode from the critical path |
| 14 | `getrows-narrow-rows` | CUDA | 278 µs → negligible |
| 15 | `mtp-draft-vocab` | model | +8.3% to −17.4%, set by coverage |
| 16 | `cpy-fastdiv` | CUDA | −56% kernel, +0.82% |
| 18 | `fuse-sibling-nodes` | CUDA | +1.06% |
| 19 | `fuse-pre-add-rms-norm` | CUDA | +0.70%, **off by default** (`GGML_CUDA_FUSE_PRE_ADD=1`, see docs) |
| 20 | `fuse-add-unary-mul` | CUDA (delta-net) | +0.72%, **off by default** (`GGML_CUDA_FUSE_ADD_UNARY_MUL=1`, see docs) |
| 21 | `sched-reset-lazy` | host | +0.94% |
| 22 | `decode-sched-slots` | host | +0.97% (4 slots) |
| 23 | `fuse-gdn-beta-sigmoid` | CUDA (delta-net) | −4,080 launches |
| 24 | `fuse-gdn-state-gather` | CUDA (delta-net) | 1.4% of decode |
| 25 | `gdn-gather-single-snapshot` | CUDA (delta-net) | −7.3 ms of copies |
| 26 | `cpy-fused-rows` | CUDA | 1.9× kernel |
| 27 | `fuse-concat-gather` | CUDA (delta-net) | +0.74% |
| 28 | `top-k-partial` | CUDA | 7.6× kernel, ~1.1% of decode |
| 29 | `mmvq-iq3xxs-grid-smem` | CUDA | +3.1–7.6% decode (dense), bit-identical |
| 30 | `mmvq-ksigns-smem` | CUDA | +0.2–1.8% decode, −9.3% IQ3_XXS kernel, bit-identical |
| 31 | `fattn-f16-kv-chunk` | pre-Turing | −960 MiB compute buffer at ctx 262,144 (1,152 → 192), decode unchanged |
| 33 | `sched-weight-prefetch` | host | −4.6–6.6% prefill, −1,222 MiB peak at ctx 262,144, **off by default** (`LLAMA_SCHED_WPF=<MiB>`) |
| 34 | `mul-mat-id-negative-ids` | host | a negative id means "no expert" and must produce zeros, not an assert; no effect on its own |
| 35 | `mmvq-mmid-batch-cap` | CUDA | −4–11% per ubatch with a resident expert cache, **off by default** (`LLAMA_MMVQ_MMID_MAX=<n>`) |
| 36 | `mmvq-chunk-large-batch` | CUDA | −1,166 MiB pool after a speculative batch, **off by default** (`GGML_CUDA_MMVQ_CHUNK_MIN_MIB=<MiB>`) |
| 37 | `getrows-narrow-batched` | CUDA | −9.4% prefill, bit-identical, **off by default** (`GGML_CUDA_GETROWS_FLAT_MAX=<n>`) |
| 38 | `getrows-q4-0-block` | CUDA | −10.1% prefill, bit-identical, **off by default** (`GGML_CUDA_GETROWS_Q4_0_BLK=1`) |
| 40 | `mmq-iq4-nl-threads` | no DP4A | +3–4% on an IQ4_NL MoE down projection, bit-identical |
| 41 | `top-k-radix-select` | CUDA | 133 → 74.8 µs at k = 2,051, −2.3% decode (before `v0.6.0`), **off by default** (`GGML_CUDA_TOP_K_SELECT=1`) |
| 45 | `qwen4exp-qsa-sparse-rows` | model | +66% prefill, +106% decode at 180k (Qwen4-35B-A3B, one slot); kernel picked by batch shape |
| 47 | `sched-split-inputs-cap` | host | compute buffer at ctx 262,144 / ubatch 6144 3,402 → 1,976 MiB, **off by default** (`GGML_SCHED_SPLIT_INPUTS_CAP=1`) |
| 63 | `mmq-hfma2-sm60` | sm_60 | +14.6% prefill at 67k (Qwen4-35B-A3B, one slot), decode unchanged; IQ4_XS/Q4_K/Q5_K; PPL 6.4293 → 6.3805 |

Patches 19 and 20 are off by default. Their per-patch figures above were
measured individually on a dense model; enabling both together is worth
**+2.36% decode on a 35B-A3B MoE** (same build, toggled only by the two
environment variables: 80.82 → 82.73 t/s, prompt processing unchanged).
That is the upper bound on what leaving them off costs, but it is measured
on exactly the configuration `docs/patches.md` reports as non-deterministic
on MoE graphs, so read the hazard note there before treating it as
throughput you can ship.

Deleted because upstream caught up: 04 (at `v1.1.1`), 08, 17, 32, 39, 42 and 46
(at `v1.1.0`).

45 is back at `v1.1.1` in a new form. It used to gather the selected cells with
`get_rows`; it now hands them to flash attention as a row list, which upstream
supports (`kv_rows`) but had gated to Turing. On Qwen4-35B-A3B at 180k that is
**+66% prefill and +106% decode** with one slot, and the kernel that reads the
list is chosen by batch shape — vec for decode, tile for prompt processing —
because they win in opposite directions. It is on by default and only fires with
flash attention and a single stream; see [docs/patches.md](docs/patches.md).

Scope tags, details, kill switches and the rejected alternatives:
**[docs/patches.md](docs/patches.md)**.

## Use it

### Nix

```nix
{
  inputs.llama-cpp-p100-patches.url = "github:peruginia/llama-cpp-p100-patches";
}
```

Either take the ordered patch list and apply it to your own build:

```nix
llama-cpp-patched = pkgs.llama-cpp.overrideAttrs (old: {
  patches = (old.patches or [ ]) ++ inputs.llama-cpp-p100-patches.lib.patches;
});
```

or use the overlay — apply it **last**, and assume it needs a pristine `v1.1.1`
tree, because zero-fuzz patches reject against anything that has already
rewritten the same lines:

```nix
nixpkgs.overlays = [ inputs.llama-cpp-p100-patches.overlays.default ];
```

`#llama-cpp-sm60` builds it for Pascal directly. There is no binary cache, so
that is a from-source CUDA build — hours, not minutes.

nixpkgs' default `cudaCapabilities` starts at 7.5, which leaves no sm_60 code in
the binary and fails at runtime with *"named symbol not found"*. Pascal builds
need `cudaCapabilities = [ "6.0" ]` and **CUDA 12.x** — CUDA 13 dropped Pascal
code generation, so the flake pins `cudaPackages_12`.

### Without Nix

```console
$ git clone --branch v1.1.1 https://github.com/ggml-org/llama.cpp
$ cd llama.cpp
$ for p in ../llama-cpp-p100-patches/patches/*.patch; do
    patch -p1 -F0 < "$p" || { echo "FAILED: $p"; break; }
  done
```

Apply in numeric order and **keep `-F0`**. Fuzzy application is the dangerous
failure mode here: it succeeds while silently landing a hunk in the wrong place.
Stop at the first failure rather than patching onto a half-patched tree.

The set is not all-or-nothing, but you cannot pick freely either — several
patches touch the same lines and later ones build on earlier ones. Dropping one
from the middle generally means rebasing the rest.

### Rebasing onto a newer llama.cpp

1. Bump `llamaCppTag` in `nix/patches.nix` **and** the `llama-cpp-src` input
   in `flake.nix` — they are separate literals and must be changed together.
2. `nix flake check`. It fails on exactly the patches that no longer apply.
3. For each failure decide which it is: **fixed upstream** — delete the patch,
   remove its row here and its entry in `docs/patches.md`, and say so; or
   **moved** — regenerate it against the new tree.
4. Re-run `test-backend-ops` and re-measure. A patch that still applies is not
   the same as a patch that is still worth having: several of these exist only
   because of a value upstream tuned for other hardware, and upstream may have
   retuned it.
5. Land the consumers in the same change. `lib.llamaCppTag` and
   `lib.upstreamTag` are the API: a consumer that reconstructs the tag from
   `llama-cpp.version` breaks silently the moment upstream changes its version
   scheme, which is what happened at `v0.2.0`. `lib.upstreamTag` returns `null`
   for a llama-cpp fetched by `rev`, so handle that rather than interpolating it.

## Where the numbers come from

- Tesla P100-PCIE-16GB (GP100, sm_60), CUDA 12.9, driver 580.x; the `v1.1.1`
  rebase numbers are CUDA 12.2, driver 580.178.04, with two cards under the
  default layer split
- Qwen3.5 9B dense and Qwen3.6 35B-A3B (256 experts, 8 active, 41 layers), Q4_1 /
  Q5_1 / IQ-series weights
- Speculative decoding via MTP, so the hot path is a width-5 verify batch
- End-to-end throughput from `llama-server` over a fixed three-prompt set, with
  a realistic sampler (temperature 0.7, top-p 0.8, top-k 20) — sampler settings
  change conclusions here by several points, see the benchmarking notes
- `llama-batched-bench -npl 5` instead, for changes that alter the output, where
  a fixed prompt set is no longer comparable
- Later measurements report a two-prompt geometric mean: one of the three
  prompts turned out to be bimodal and to carry ~90% of the variance. Entries
  that predate that change say "three prompts"

The measurement discipline this needed — thermal control, resolving effects
below the noise floor, why isolated microbenchmarks mispredicted twice, and the
fusion traps — is written up in
**[docs/benchmarking.md](docs/benchmarking.md)**. That document is probably more
reusable than the patches.

## Caveats

- Tuned for **decode**, specifically single-stream decode with a speculative
  verify batch of 2–5. Large-batch serving was not a target.
- Patches scoped to `sm_60`, `pre-Volta` or `pre-Turing` change values upstream
  tuned for newer hardware, and `pre-Turing` includes Volta, which was not
  measured. Patch 07 is not gated at all. Measure before using any of them on
  Turing and later.
- `CUDA (delta-net)` patches only fire on models with a gated delta-net block
  (Qwen3-Next, Qwen3.5). Elsewhere they never fire; the only cost is the
  per-graph pattern match.
- Everything before `v1.1.1` was measured on a single card, and no patch has
  been measured across several GPUs (the `v1.1.1` decode numbers are the
  exception: two cards, default layer split, no `-sm tensor`). Under `-sm tensor` patch 22 turns its decode slots off,
  since they abort the meta backend (reproduced with a meta device over one
  card). Only the default configuration has been run under `-sm tensor`; the
  opt-in patches have not been tried there.
- `nix flake check` proves that the patches apply, that nixpkgs still carries the
  tag they were generated against, and that the patched tree compiles without
  CUDA. It does not compile the CUDA sources, run llama.cpp's tests, or measure
  anything — those need the card.

## Contributing

Issues and PRs welcome. The most useful contribution is a measurement on
hardware I do not have — P40, GTX 10xx, Maxwell, or anything Turing and later —
since every non-`sm_60` scope tag here is an inference from a single GP100.

## License

MIT, matching llama.cpp. See [LICENSE](LICENSE).
Unofficial, and unaffiliated with the llama.cpp project.
