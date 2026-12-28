# Deployment status — 2026-12-28

Kimi K3.1 Pro, TP16 · DCP16 across c04 (rank 0), c11, c13 and c05, on
http://10.78.202.32:30000/v1 (model `kimi-k3.1-pro`). Stage 3 (DFLASH, 8 draft tokens, radix
prefix cache without HiCache) plus Anthropic web search and thinking budget, with OpenSERP replacing
Exa on 2026-11-17, official weights and a 1,046,528-token context. It runs SGLang 7422c70f with the
model's sampling defaults (temperature 1.0, top_p 0.95), plus Anthropic PDF and text documents. The
server ran from 21:09 UTC on 2026-11-13 (13:09 PST) until 20:05:37 PST (04:05 UTC on 2026-11-14), when an
uncorrectable NVLink error stopped it and left every GPU needing a reset ("Uncorrectable NVLink
error" below). After the nodes were rebooted on 2026-11-14, the server was restarted with OpenSERP on 2026-11-17
and stopped cleanly on 2026-11-18. c05 replaced c14 on 2026-12-28 and the server ran, published
through frp, from about 04:03 to 07:30 PST that day. At the user's request engine and tunnel are now
stopped (graceful, all GPUs free). Every item of
the brief's validation checklist passes for all stages. pqhaz's abliteration overlay served from
2026-11-11 08:36 UTC until it was found to corrupt long structured output in Claude Code ("Claude
Code mess" below); `./modelctl abliterated` brings it back.

| Stage | State |
|---|---|
| 0. Pre-flight | passed |
| Environment (venv) | built on c04, replicated and verified on all four nodes |
| Weights | downloaded on c04, rsynced, verified on all four nodes |
| 1. Baseline launch | serving; functional checks, stress test and bench sweep pass |
| 2. DFLASH | serving; functional checks, stress test and bench sweeps pass |
| 3. Prefix cache | serving with the radix cache; HiCache tried and dropped at the user's decision |
| Anthropic extras | web search (OpenSERP: DuckDuckGo, Bing, Yandex), thinking budget and a medium-effort mapping; all checks pass |
| Abliteration overlay | served 2026-11-11 08:36 UTC to 2026-11-12 04:13 UTC: pqhaz's patch as a 278-tensor overlay; official weights since |
| Engine upgrade | 7422c70f (branch head) serving since 2026-11-12; 8b180ca9 kept for rollback |
| Claude Code mess | reproduced; caused by the abliteration overlay, measured against the official weights |
| PDF and text documents | ported from ds.deploy `bed126d`; serving since 2026-11-12 17:08 UTC; all checks pass |

## c05 replaces c14 (2026-12-28)

Sections below that mention c14 describe the old rank 3. At the user's request its Kimi weights, draft
and `kimi.deploy` were deleted; its logs and load records are in c04's
`logs/c14-retired/c14-kimi-records-20261228.tar.gz`. Other files there (`rl`, `cuda-13.3`, `.local`,
Qwen2.5-0.5B-Instruct) were kept.

- c05 (10.78.202.33) was idle and healthy: 18/18 NVLink links per GPU, same ClusterUUID and clique.
- Provisioned from c04: `~/.local` tools and uv Python, both venvs (`verify_venv.py --gpu` passes),
  the draft (5 files), the weights (112 files, 1.561 TB, all hashes match) and the overlay.
- `STREAMS=16` beside the venv copies made c05's sshd refuse 4 streams (`kex_exchange_identification`);
  the default 8 finished the copy.
- Ready after 707 s; earlier starts took about 351 s. c05 began without a kernel cache, the likely reason.
- `smoke_test.py` passes (`.runs/smoke/20261228-040324.json`); one request decodes at 189.8 tok/s median.
  No NVLink, CUDA or watchdog errors on any node.

## OpenSERP replaces Exa (2026-11-17)

The Anthropic web-search middleware now uses the authenticated OpenSERP service at
`https://dsh.linsyking.com`; SGLang's private Exa client is no longer used. `serving.json` sets
`search_provider: openserp` and `openserp_engines: [duckduckgo, bing, yandex]`. The adapter uses
single-engine `/mega/search` requests in that order, falling back on provider errors or no usable
results. It requests ten organic results, returns up to five after domain filtering, enforces
`allowed_domains`/`blocked_domains` locally, accepts only direct HTTP(S) URLs and does not follow
redirects. Each engine has a 10-second timeout with a 24-second overall deadline. The ten-minute
cache, request coalescing and document-before-search middleware order are unchanged.
`.secrets/openserp-api-key` is mode 0600, read only on rank 0 and never synced, put in the
environment or logged; the old Exa key is unused.

Provider measurements on 2026-11-17 (eight-query suites): DuckDuckGo median 3.30 seconds through
megasearch and 3.34 seconds dedicated, mega-Bing 4.79 seconds, Yandex 5.98 seconds. Mega-Bing kept
the same top result as full multi-engine Bing on all eight queries and was best for official news.
DuckDuckGo was faster on all eight paired queries and had fuller snippets. Yandex was strongest for
some technical details. Baidu and Ecosia returned provider errors and are not enabled; Google is not
in the configured chain.

Validation: the initial 42 web-search/document unit tests, four engine-patch tests and native
document test passed. Independent review then added a full request-I/O deadline, a provider-attempt
log marker and strict hostname validation in the live citation check. The expanded final suite of
52 tests passed, including a slow-response deadline case and domain-lookalike citations. Two direct
adapter checks against the live OpenSERP service passed, including allow-domain filtering. The
graceful restart released every GPU (2-6 MiB on all 16), then became ready after 351 seconds with
official weights. Live `smoke_test.py`, `anthropic_check.py --only
search no-search`, `claude_code_check.py --only search` and all eight `check_documents.py` cases
passed, including streaming search and search with a PDF. The log shows DuckDuckGo serving the
requests and no provider or engine errors. The frp tunnel is running with `start proxy success`.

## Per-request thinking-effort prompt (2026-11-18)

Kimi's template puts an internal `thinking-effort` system message (the stock text "`thinking_effort`
guides on how much to think ... Now the system is invoked with `thinking_effort=<tier>`.") before the
user's system prompt whenever thinking is on. A request can now replace it, with no restart. It does
so through OpenAI `chat_template_kwargs.thinking_effort_prompt`, an Anthropic top-level
`thinking_effort_prompt`, or the percent-encoded `X-Thinking-Effort-Prompt` header (README,
"Thinking-effort prompt"). `{effort}` becomes the rendered tier (low, high or max). A first version
read the prompt from `serving.json` at launch. It was replaced by the per-request override, and
`kimictl` now rejects that key. `effort_prompt.py` carries the value in the request's own
`chat_template_kwargs` and patches the tokenizer's dynamic `encoding_k3` module once the chat
adapter is constructed. Eight tests render the real tokenizer and drive the real request
converters. The six main test files (60 tests) pass, and `test_thinking_budget.py` and
`test_checkpoint_overlay.py` pass on their own. Run in one process together with
`test_documents_native.py`, the thinking-budget test's global fake converter breaks the documents
test.

Two restarts on 2026-11-18, the first with the launch-time option and the second with the
per-request override. Each graceful stop released every GPU (2-8 MiB on all 16), and the server was
ready after 361 and 351 seconds with official weights.

Live checks after the second restart:
- Every override path changed the prompt by the 12 tokens the local tokenizer predicts: OpenAI body
  and header, Anthropic body and header, and `count_tokens` body and header.
- Blank and non-string values returned 400 on OpenAI, on Anthropic, and on Anthropic streaming.
- A codeword put in the override was read back by the model; without it the model answered NONE.
- Requests without an override kept their token counts; no-search stayed at 161 input tokens.
- `smoke_test.py` and `anthropic_check.py --only effort search no-search budget` passed.

The frp tunnel was reopened at 10:58 PST with `start proxy success`.

## Pre-flight (2026-11-10 17:54 UTC)

`check_rack.py` on c04, c11, c13-c14 (reports in `.runs/preflight/`): all four nodes
HEALTHY, 72/72 NVLinks, GPU recovery action None, one fabric domain
(`dedfac56-88ba-46f8-9939-7b7dc85c0dc4`, clique 32766). All 16 GPUs at 0 MiB with no
compute processes; no other users' processes or sessions (`who` showed only this session).
`nvidia-imex` active everywhere (c14 exposes only channel0, as noted in the brief).
`/scratch_local` free: c04 11 TB, c11 11 TB, c13 13 TB, c14 8.2 TB.

Differences from the brief:

- Kernel is `6.6.63.bsk.2-gb.1-rc4-64k-arm64` on the nodes checked (c04, c14), not
  6.14.0-1015-nvidia-64k; the userland is Debian 12 (glibc 2.36) although os-release says
  Ubuntu 22.04. Driver 580.167.08 and gcc-12 are as described.
- tmux, like rsync and uv, exists only in `~/.local/bin` (conda-forge prefix
  `~/.local/opt/sysutils`, not `~/.local/tools` as glm.deploy's notes say).
- c11 has only uv CPython 3.12.13. Its copy, and c13's, are byte-identical to c04's
  (excluding bytecode), so they were left untouched.

## c14 provisioning

Copied from c04 with one `tar | ssh` stream into the empty scratch home (refusing to
overwrite): `~/.local/opt/sysutils` (rsync 3.4.4, tmux 3.8, from conda-forge), `uv`, `uvx`,
`micromamba` and `~/.local/share/uv/python/cpython-3.12.13-linux-aarch64-gnu`. hf, fish and
claude were not installed there; the deployment does not need them.

## Engine source

- `kimi-k3.1-day-0` exists (`8b180ca9e07e`, 2026-11-09); `kimi-k31-pro` does not. The venv
  is built from `8b180ca9e07e`.
- The cookbook's measured image was built from `9ab3c28176` plus one unmerged change, with
  FlashInfer 0.7.2. That commit is not reachable from `main` or any `kimi*` branch (likely
  force-pushed away), so it cannot be reproduced. Since then the branch bumped FlashInfer to
  0.7.3, sgl-deep-gemm 0.2.3.post2 -> 0.2.7 and sgl-flash-mla 1.0.0 -> 1.0.4 (the k31
  Dockerfile's nightly base, 2026-10-24, still had the old pins). The branch's pins are used.
- PR #48178 (route DFLASH target verify to cutedsl_mla under DCP) is not merged into the
  branch, but it targets the Kimi-K3 override path. The branch's K3.1 DCP override already
  forces `speculative_draft_attention_backend=cutedsl_mla` and `speculative_attention_mode=decode`
  for DFLASH (`arg_groups/model_overrides/kimi_k3.py`, `_kimi_k31_dcp_overrides`). The PR's bug:
  under DCP, K3's override sent DFLASH target verify to the prefill kernel (`trtllm_mla`), which
  cannot take the global causal bound that verifying several draft tokens over DCP-sharded KV
  needs; DSPARK and EAGLE3 were already routed to decode. The unfixed K3 override is registered
  for `KimiK3ForConditionalGeneration` only. Checked offline with the stage-2 flags (8 draft
  tokens, no GPU visible, `.runs/dryrun_dflash_resolved.py`): the K3.1 override dispatch declares
  `speculative_attention_mode=decode` and `cutedsl_mla`, and no later hook rewrites the mode.
  SGLang records overrides as declarations, so the server_args dump in `sglang.log` shows the raw
  input (`'speculative_attention_mode': 'prefill'`), not the resolved value.
- Every flag the brief marked untested exists: `--dcp-size`, `--mamba-ssm-dtype`,
  `--enable-linear-replayssm-spec`, `--speculative-use-block-verification`,
  `--speculative-draft-attention-backend`, `--speculative-draft-kv-cache-dtype`,
  `--hicache-mem-layout`, `--mamba-max-states-per-path`. K3.1 DCP also needs the fused v2 DSA
  top-k (`SGLANG_OPT_USE_TOPK_V2`, `SGLANG_DSA_FUSE_TOPK`, both default on).

## Environment

`build_venv.sh` reproduces the Python layer of `docker/k31.Dockerfile` (base nightly solve plus
the K3.1 steps) without containers. Decisions:

- CPython 3.12.13 (the Dockerfile's `PYTHON_VERSION=3.12`; ds.deploy used 3.11).
- `humming-kernels[cu13]` leaves nvcc and cccl unbounded, so the plain solve picked CUDA 13.5
  compilers next to torch's CUDA 13.0 runtime. `constraints-cuda130.txt` keeps nvcc, crt,
  nvvm, nvjitlink and cccl on 13.0 (13.0.88 / 13.0.85), matching torch 2.14.1+cu130, the
  image's CUDA 13.0.3 and driver 580. No other package changed.
- `UV_LINK_MODE=copy`: uv's default hardlinks would have carried the in-place FlashInfer
  DynBlock edits into uv's cache. The first build attempt used hardlinks and was stopped
  before the patch step ran.
- SGLang installed non-editable from the checkout with all five Rust extensions built by
  Rust 1.92.0 (conda-forge, `~/.local/opt/rust`, c04 only). In a non-checkout install the
  loader trusts the bundled modules; launches also set `SGLANG_RUST_BUILD_MODE=never` as the
  image does, so workers never need Cargo.
- flashinfer-jit-cache 0.7.3 is a meta-package over per-architecture providers; only
  `flashinfer-jit-cache-sm100a` is installed (GB200 is compute 10.0). The image would pull all
  eight. The DynBlock patch (`DynBlockKernelMaxNumExperts` 512 -> 1024, still 512 in 0.7.3) and
  the rebuild of `fused_moe_trtllm_sm100` and `trtllm_gen_routing` were applied.
- Not installed (not needed for this deployment): the Prims-TS overlay (opt-in DSA backend;
  its script requires FlashInfer 0.7.2), Dynamo, Mooncake, MSCCL++, NIXL, the `all` extra
  (diffusion etc.), dev tools.

Two more gaps surfaced while building, both fixed in `build_venv.sh`:

- `--no-deps` on the jit-cache meta-package (as the Dockerfile does) installs no provider, so
  the DynBlock rebuild found nothing to rebuild. The sm100a provider is now installed with it.
- The pip CUDA tree (`nvidia/cu13`) has `lib/` with versioned sonames only, while FlashInfer's
  JIT links `-L$CUDA_HOME/lib64 -lcudart`. The build adds `lib64 -> lib` and unversioned
  `lib*.so` links inside the venv (outside any wheel's RECORD), the layout a full toolkit has;
  serve-time JIT builds on every node rely on the same links.

Result (`.runs/build/build_venv.log`; earlier attempts kept beside it): sglang
`0.5.24.dev1106+g8b180ca9e`, 17 GB venv. `verify_venv.py --gpu` passes on c04, c11, c13 and
c14: all pins, `KimiK31ForConditionalGeneration` registered, bundled Rust TreeCore,
DynBlock header at 1024 and both modules rebuilt for sm_100a and loadable through tvm_ffi,
nvcc 13.0.88, torch CUDA 13.0 on driver 580 (no compatibility errors), 4 GB200s at compute
10.0, a bf16 matmul, NCCL 2.30.7. `replicate_venv.sh` copied it in 43 s with rsync; c11 and
c13 already had the identical uv Python, c14 got c04's earlier.

## Endpoint

`serving.json` binds `10.78.202.32:30000` (c04's bond0) rather than the brief's `0.0.0.0`:
every c04 interface is private, but `0.0.0.0` would also listen on the 10.78.203.x management
network. The API key was generated with `kimictl init-key` into `.secrets/` (mode 0600;
ds.deploy's secrets are not reused).

With only `--api-key`, SGLang accepts that key on its admin endpoints too (weight updates, memory
release, pause, profiling, `/flush_cache`), and the key is shared and published through frp. Since
the 20:32 UTC restart a separate admin key (`.secrets/admin-api-key`, mode 0600, not shared) is
set through the same auth config; the admin endpoints then accept only it. Checked: the API key
gets 401 on an admin endpoint, the admin key passes auth there and gets 401 on `/v1/models`.
`/health` and `/metrics` answer without a key (SGLang always allows them).

## Weights

Manifests fetched from the HF API with the brief's token (anonymous calls were rate-limited
on the shared egress IP, as was the GitHub API):

- moonshotai/Kimi-K3.1-Pro @ d9e99b0792a5e93b78ea9bea62a68167e36ddd9e: 112 files, 96
  safetensors, 1.561 TB (1.420 TiB), not gated.
- RadixArk/Kimi-K3.1-Dflash2-Preview @ ea257b38a8ee755b65287bb8ccd0938b519ce26b: 5 files,
  1 safetensors, 5.57 GB, not gated.

`stage_weights.sh` downloaded both once on c04 (flat `--local-dir`, hf_xet, about 4.3 GB/s),
rsynced them to c11, c13 and c14 over bond0 (8 streams per node, AES-GCM), and verified every
file on every node against the manifests: Pro 112 files / 1,561,355,966,953 bytes and the draft
5 files / 5,569,652,493 bytes on all four nodes (`.kimi-verified.json`, 19:05 UTC). The whole
chain took about 19 minutes.

## GB200: page cache in HBM

After staging, nvidia-smi showed memory "used" on idle GPUs with no processes: up to 95.9 GiB of
page cache sat in one GPU's HBM NUMA node, unevenly spread (45.4, 9.2, 1.4 GiB on others). Why:
on GB200 each GPU's HBM is onlined as a CPU-less NUMA node (2, 10, 18, 26; ATS), Grace RAM is
958 GiB per node (the brief's 1,694 GiB counts HBM), and the kernel spills file cache into HBM
once Grace fills. nvidia-smi and `cudaMemGetInfo` count those pages as used, so SGLang would size
a smaller and per-rank uneven KV pool. Fixes, all without root:

- `evict_page_cache.py` drops the model files' cached pages (posix_fadvise DONTNEED); `start`
  runs it on every node and preflight refuses to start with 1 GiB or more of page cache in HBM.
- Every rank runs under `numactl --membind=0,1`, which keeps host allocations and page cache on
  Grace; CUDA device allocations ignore the policy. Checked before launch: a 150 GiB
  `cudaMalloc` still lands in HBM node 2, and reading the full 1.454 TiB checkpoint at 48.8 GB/s
  left no page cache in HBM. During the stage-1 load HBM nodes held 0.0 GiB of file pages.
- numactl was missing on c11; c04's conda-forge prefix `~/.local/opt/sysutils` was copied there
  (c13 and c14 already had it).

## Stage 1: baseline launch

`serving.json`: TP16, DCP16, 4 nodes, `--kv-cache-dtype fp8_e4m3`, `--mamba-ssm-dtype float32`,
`--mem-fraction-static 0.85`, context 262,144, `--max-running-requests 64`, radix cache off,
`--reasoning-parser kimi_k3 --tool-call-parser kimi_k3`, `--watchdog-timeout 3600`,
`--disable-flashinfer-autotune`, multithreaded weight loading, `SGLANG_K3_SHARDED_MOE=0`,
`NCCL_MNNVL_ENABLE=1`, `NCCL_CUMEM_ENABLE=1`, `NCCL_DEBUG=INFO` (first launch only). The DCP
communication backend, symmetric memory, the MoE A2A/runner backends and the DSA backend are
left to SGLang; it resolved `dsa_topk_backend=sgl-kernel` (required by the K3.1 DCP override).

Launch (19:13 UTC, `kimictl start`): ready after 672 s. Weights loaded in 265 s on every rank
(132.9 GB per GPU), decode CUDA graphs for batch 1-64 captured in 251 s, and a 1-minute warmup
while the first requests compiled Triton KDA kernels. KV pool: 14,902,272 tokens across the 16
DCP ranks. Rank 0 has 1.8 GB less free memory than the others because SGLang's main process
keeps a CUDA context on GPU 0 for multimodal preprocessing.

- NCCL: every channel on all four nodes is `P2P/MNNVL` (506-510 channel lines per node), with no
  socket or NET transport; NVLS stays off (`NCCL_NVLS_ENABLE=0`, SGLang's default without
  `--enable-nccl-nvls`). The API key is redacted in the logged server_args.
- Followers log `[Errno 99] error while attempting to bind on address ('10.78.202.32', 30000)`:
  SGLang starts a dummy health endpoint on every node at rank 0's bind address, which only exists
  on c04. Harmless; nothing probes followers.

Functional checks (`smoke_test.py`, `.runs/smoke/20261110-112607.json`), all passing:

| Check | Result |
|---|---|
| `/health`, `/v1/models` | 200; `kimi-k3.1-pro`, max_model_len 262,144 |
| Chat, `reasoning_effort` low | "24" (360's divisors), reasoning present, 40 completion tokens |
| Chat, `reasoning_effort` max | "24", reasoning present, 86 completion tokens |
| Tool call | `get_weather({"city": "Paris", "unit": "celsius"})`, then a final answer using the tool result |
| Image input | 256x256 PNG, red left / blue right: "left: red, right: blue" |
| Needle, 127,902 prompt tokens | needle at 60% depth found; 5.6 s end to end |

Reasoning effort: a request without the field renders like `max` (the model card's default) and
`high` works, but **`medium` fails with HTTP 500** (`Unsupported thinking_effort='medium'`). The
branch maps `medium` to a native K3.1 tier (`_KIMI_K31_EFFORT_TIERS` in `serving_chat.py`),
while this checkpoint's `encoding_k3.py` accepts only low, high and max, which is also what the
model card documents. The server stays healthy. Not patched; clients should not send `medium`.

Decode-hang test (issue #39568): 32 concurrent requests of 8K input / 1K output right after
startup (`.runs/bench/stage1-stress-c32.log`). All 32 completed in 30.1 s with no stall after the
first decode step: decode ran at about 1,650 tok/s, TPOT mean 23.8 ms / p90 27.1 ms, TTFT mean
5.7 s (all 32 prefills arrived at once; prefill peaked at 46K tok/s). No errors in any log.

Benchmarks (`bench.sh stage1`, `.runs/bench/stage1-c*.{log,jsonl}`): `sglang.benchmark.serving`
on c04 against `/generate`, random dataset from ShareGPT text with fixed 8,192 input and 1,024
output tokens, 4x concurrency prompts (8 minimum). One aggregated server, so later prompts'
prefills pause decode: TPOT includes that interference and ITL p90 is the pure decode step.

| Concurrency | Requests | TTFT mean / p90 (ms) | TPOT mean / p90 (ms) | ITL p90 (ms) | Output tok/s | Total tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 336 / 341 | 10.1 / 10.1 | 10.2 | 96 | 862 |
| 8 | 32 | 1,844 / 2,521 | 13.7 / 14.6 | 13.1 | 517 | 4,655 |
| 32 | 128 | 5,330 / 8,839 | 23.2 / 26.7 | 19.5 | 1,127 | 10,139 |
| 64 | 256 | 9,893 / 17,281 | 33.3 / 40.3 | 25.2 | 1,490 | 13,409 |

The brief's only reference is B300 1P1D decode at 8K context and batch 64: 2,583 tok/s, TPOT p90
26 ms. Steady decode here at 64 running requests is a median 2,557 tok/s (p90 2,582) per the
scheduler log, with ITL p90 25.2 ms, so the GB200 TP16 · DCP16 decode step matches it; the
lower end-to-end output rate comes from serving prefill on the same server. At concurrency 1,
TPOT is 10.1 ms against B300's 9.6 ms. All 424 requests succeeded; no errors in any log.

## Stop between stages

`kimictl stop` at 19:44 UTC, idle server: rank 0 took SIGTERM, drained 0 requests and broadcast
ShutdownReq; every scheduler on all four nodes exited with status 0 within 2 s (no "still alive
... killing" warning), and each node saw its GPUs back at 2-6 MiB with no compute processes and
recovery action None, 8.5 s in all. No processes were left. Rank 0 left three files in /dev/shm
(two SGLang message queues of 24 MB apparent size and a 16 KB load-stats file, named by PID so
they cannot collide). The queues are sparse: each file holds one 64 KB page, so a run leaves
192 KB of host RAM, not 48 MB. Every run of rank 0 leaves its set; the workers leave none. They are
outside `kimi.deploy/`, so they were left for the user to decide on. Preflight then flagged ports 30000 and 20000 as in use: only TIME-WAIT sockets from the
stop. Its bind test now sets SO_REUSEADDR like uvicorn and torch's TCPStore.

## Stage 2: DFLASH

`serving.json`: `speculative` = DFLASH with the RadixArk/Kimi-K3.1-Dflash2-Preview draft and 8
draft tokens (`--speculative-draft-attention-backend cutedsl_mla --speculative-draft-kv-cache-dtype
fp8_e4m3 --speculative-use-block-verification --enable-linear-replayssm-spec`), and
`--max-running-requests` 32, the brief's setting for width 8 (the draft card lowers it to 32 at
width 8 because the speculative KDA state cache grows with width x requests). `NCCL_DEBUG` back to
WARN.

Launch (19:45 UTC): ready after 422 s. Target weights 263 s, draft weights 0.6 s, target-verify
CUDA graphs for batch 1-32 in 39 s, draft graphs in 24 s; no capture stall (see Engine source for
why PR #48178 does not apply). SGLang logged the expected `DFLASH block size mismatch: using
speculative_num_draft_tokens=8 but draft config block_size=5`, the DFLASH draft KV ring (66 rows
per request per rank), KDA verify on `nv_cutedsl` and DSA attention on `flashmla_kv`. KV pool:
14,323,712 tokens (15.77 GB per GPU); KDA state pool: 32 slots.

Functional checks all pass again (`.runs/smoke/20261110-115500.json`): health, models, effort low
and max, tool call round trip, image, and the needle at 127,902 tokens (5.2 s). The 32 x 8K/1K
stress test right after startup finished in 18.5 s (30.1 s in stage 1), all 32 requests, no stall.

Benchmarks. Acceptance length is the run's generated tokens per verify step, from `/metrics`
counter deltas (the server's own average is cumulative since startup).

Fixed 8K input / 1K output (`bench.sh stage2`), comparable with stage 1:

| Concurrency | Requests | TTFT mean / p90 (ms) | TPOT mean / p90 (ms) | ITL p90 (ms) | Output tok/s | Total tok/s | Accept length |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 343 / 349 | 1.9 / 2.1 | 2.0 | 446 | 4,013 | 7.39 |
| 8 | 32 | 1,244 / 1,918 | 4.6 / 6.5 | 4.3 | 1,233 | 11,097 | 7.26 |
| 32 | 128 | 4,195 / 7,420 | 10.7 / 13.5 | 5.4 | 2,064 | 18,574 | 7.59 |
| 64 | 256 | 17,297 / 21,735 | 11.5 / 13.6 | 6.4 | 2,066 | 18,598 | 7.60 |

These overstate DFLASH: the random dataset repeats a short ShareGPT prompt up to 8K tokens, the
output turns repetitive, and the draft is accepted almost every step (7.3-7.6 of 8). At
concurrency 64, half the requests queue behind the 32-request cap, so throughput stays at the
c32 level.

Natural text (`DATASET=sharegpt OUTPUT_LEN=2048 bench.sh stage2-sharegpt 1 8 32`): real ShareGPT
first turns as chat requests, reasoning at the model's default (max), stopping on their own up to
2,048 tokens:

| Concurrency | Requests | TTFT mean / p90 (ms) | TPOT mean / p90 (ms) | ITL p90 (ms) | Output tok/s | Total tok/s | Accept length |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 262 / 269 | 4.5 / 5.6 | 13.3 | 215 | 244 | 2.74 |
| 8 | 32 | 348 / 508 | 7.7 / 10.8 | 24.1 | 921 | 1,127 | 2.89 |
| 32 | 128 | 1,984 / 3,555 | 12.0 / 17.8 | 39.9 | 2,217 | 2,587 | 2.92 |

Acceptance on mixed chat is 2.7-2.9, below the draft card's 3.4-5.8 at width 8 (GSM8K, AIME26,
GPQA). At concurrency 1, TPOT is 4.5 ms against stage 1's 10.1 ms, about 2.2x faster per user;
ITL counts per chunk, and each verify step emits about three tokens. Stage 1 was not run on this
dataset, so the c8/c32 comparison is against its 8K/1K numbers only.

## Stage 3: prefix cache

### Trial with HiCache (20:11-20:31 UTC)

`serving.json`: `radix_cache` on, plus the brief's HiCache flags (`--enable-hierarchical-cache
--hicache-size 120 --hicache-io-backend direct --hicache-mem-layout page_first_direct
--mamba-max-states-per-path 1`), with stage 2's DFLASH x8 and 32 running requests. Ready after
381 s (`HiCache + DCP enabled (dcp_size=16)`).

- GPU: the radix cache needs a KDA state per cached prefix, so the state pool grew from 32 slots
  to 222 (5.63 GB per GPU) and the KV pool shrank from 14,323,712 tokens to 8,091,648 (505,728 per
  rank, 8.91 GB).
- Host, per rank: 3,972,096 KV tokens (62.54 GB; 63.55M logical tokens across DCP) and 2,047 KDA
  states (57.49 GB). That is about 247 GiB of mlocked memory on each of Grace NUMA nodes 0 and 1,
  per node (958 GiB in all), held by the processes and not as /dev/shm files, so the kernel frees
  it at exit.
- Warnings: KDA state copies use a synchronous torch fallback, and the `direct` backend's
  copy-engine DMA "can queue ahead of the forward's small metadata host-to-device copies and stall
  the forward" (the engine suggests `SGLANG_ENABLE_MLP_SYNC_METADATA_FILL=1`; not tried).

Functional checks all passed (`.runs/smoke/20261110-121914.json`). The 32 x 8K/1K stress test
right after startup completed 32/32 in 24.0 s (stage 2: 18.5 s): TTFT mean 11.3 s (5.5 s), TPOT
mean 9.7 ms (9.8 ms), worst ITL 7.2 s (3.5 s). The first 8K prefill after startup took 7 s against
3 s in stage 2; steady prefill was about 27K tok/s in both. The rest was not isolated.

Prefix reuse (`prefix_bench.py`): 96 sessions, each with its own ~24K-token document, 3 turns
sent turn-major (every session's turn 1, then every turn 2, ...), concurrency 8, `reasoning_effort`
low and 256 output tokens. Turn k resends the whole conversation.

| Turn | Stage 2, no cache: TTFT mean / p50 / p90 (s) | Stage 3 with HiCache: TTFT mean / p50 / p90 (s) |
|---:|---:|---:|
| 1 | 1.52 / 0.98 / 1.86 | 1.56 / 1.03 / 1.89 |
| 2 | 2.25 / 1.88 / 3.51 | 0.60 / 0.65 / 0.94 |
| 3 | 1.84 / 1.71 / 3.22 | 0.57 / 0.64 / 0.78 |
| Run time | 306 s | 180 s |

All 4,521,984 cached prompt tokens came from GPU memory (`cached_tokens_total{cache_source=
"device"}`); HiCache copied 2.72M tokens (59 GB) per rank to host and loaded none back. The 96
sessions (2.3M tokens, 96 KDA states) fit in GPU memory, so the gain is the radix cache's alone.
The host tier only matters past about 8.1M cached tokens or about 200 cached conversations (one KDA
state each). A larger test (320 sessions x 30K tokens) was stopped in its first turn at the user's
request, after the host tier had served 400,384 prompt tokens; it has no latency figures, and its
first 96 sessions partly hit the previous run's documents (same seeds; `prefix_bench.py` now
flushes the cache first).

Decision (user, 20:30 UTC): keep the radix cache, drop HiCache. It added host copy traffic, a
possible forward stall and 494 GiB of locked RAM per node, and helps only for more live sessions
than this deployment expects.

Stop at 20:31 UTC: rank 0 drained 0 requests; every GPU came back at 4-9 MiB with no processes,
and locked host memory fell to under 200 MB on c04 and 0 on the workers.

### Radix cache only

`serving.json`: `radix_cache` on with `--mamba-max-states-per-path 1` (each cached conversation
keeps one KDA state: the tail), no HiCache flags. Restart at 20:32 UTC (`kimictl restart`): ready
after 371 s. KDA state pool 221 slots (5.61 GB per GPU), KV pool 8,037,376 tokens (502,336 per
rank, 8.85 GB), `hicache_attached=False`. No host pools; locked host memory stays under 200 MB.

- Stress test right after startup (`.runs/bench/stage3-radix-stress-c32.log`): 32/32 in 24.0 s,
  TTFT mean 11.5 s, TPOT mean 9.7 ms / p90 13.4 ms, worst ITL 3.5 s. TPOT and worst ITL match
  stage 2 (9.8 ms, 3.5 s); the HiCache trial's 7.2 s worst ITL is gone. TTFT is still twice stage
  2's 5.5 s: the first 8K prefill after startup took 8 s against 3 s, and the other 31 queued
  behind it. It is a one-off cost of the first request with the radix cache on; later prefills
  ran at stage 2's rate.
- Functional checks all pass (`.runs/smoke/20261110-123913.json`), needle at 127,902 tokens in
  5.3 s.

The prefix-reuse gain measured in the trial came from this same device cache. No further
benchmarks were run, at the user's request.

## Anthropic extras: web search, thinking budget, effort (2026-11-10, 20:29 PST restart)

The brief's new section asks for ds.deploy's Anthropic web search and thinking budget. Both are
runtime patches; the SGLang package is unchanged.

- `web_search.py` (from ds.deploy, docstrings only changed): installed by `kimictl _engine` on rank 0
  before `run_server`. This build has `/v1/messages` and the `ExaClient` members it uses
  (`_search_payload`, `_post`, `close`, `ExaSearchConfig(num_results, search_type,
  include_highlights)`); `test_web_search.py` passes its 14 tests plus a new one that drives the
  installed client without network. Exa is reachable from c04 directly (no proxy). The key is read
  from `.secrets/exa-api-key` on rank 0 only; unlike ds41ctl it is not put in the engine
  environment, so the workers never see it.
- `thinking_budget.py` (from ds.deploy, marker renamed): loaded at import of `kimictl` when
  `KIMI_THINKING_BUDGET=1`, so in the API process and every scheduler on all four nodes;
  `--enable-strict-thinking` on every rank and `SGLANG_MAX_THINK_TOKENS=262144` as the unreachable
  default. In this build strict thinking attaches a grammar to every unconstrained request; the
  patch keeps requests without a budget or a structured-output constraint off it.
  `test_thinking_budget.py` checks the adapter offline. The engine was ready for it: the
  `kimi_k3` reasoning detector defines its strict-thinking exclusions, XGrammar already initialized
  with this tokenizer, and DFLASH v2 applies grammar masks to its draft chain.
- `medium_effort_as: "high"`: Anthropic `output_config.effort="medium"` (which Claude Code sends
  when its effort is set to medium) and OpenAI `reasoning_effort="medium"` returned HTTP 500,
  because the branch passes `medium` through as a native K3.1 tier and this checkpoint's encoder
  accepts only low, high and max. kimictl maps it to `high` in the API process, the mapping SGLang
  uses for K3.

Launch: ready after 351 s, `Anthropic Exa search adapter enabled`, `enable_strict_thinking: True`.
The 32 x 8K/1K stress test passed (32/32 in 24.7 s, TPOT mean 9.7 ms, worst ITL 2.4 s), and the
functional checks pass (`.runs/smoke/20261110-203709.json`).

`anthropic_check.py` (`.runs/checks/anthropic-20261110-20*.json`), all passing:

| Check | Result |
|---|---|
| Vision, JSON and stream | "left: red, right: blue" |
| Tool call and tool result, JSON and stream | `fixture_lookup({"key": "deployment"})`, then the returned value |
| Effort low / medium / high / xhigh / max, both APIs | all 200 (medium was 500 before the mapping) |
| Web search, `web_search_20250305` JSON and `web_search_20260209` stream, allowed_domains | one Exa search (the second hit the cache), answers cite github.com/sgl-project/sglang |
| Client tool named `web_search` (not the server tool) | passed through; no Exa call |
| Budget 16 and 128 via OpenAI `custom_params`, raw token ids | the close marker `<\|close\|>think<\|sep\|>` starts at exactly token 16 and 128; an answer follows (with 16 the model kept reasoning in the answer until `max_tokens`) |
| Anthropic `budget_tokens` 1024 and 2048, JSON and stream, all four in one batch | reasoning re-tokenizes to exactly 1024 and 2048 tokens, then an answer, `end_turn` |
| Budgeted tool call and result | pass |

Unbudgeted decode, one stream at a time (8 requests before the restart, 16 after): mean 200 tok/s
before and 187 after (medians 202 and 184). The difference is about 1.5 standard errors at
temperature 1.0 with DFLASH acceptance varying per request, so it is within noise as measured;
by construction those requests take no grammar.

`max_tokens` is enforced exactly, checked before the restart (`.runs/checks/max-tokens-pre.json`):
64-token caps stopped at 64 on OpenAI chat (`finish_reason=length`, streaming too, and
`max_completion_tokens`) and on `/v1/messages` (`stop_reason=max_tokens`, streaming too, thinking on
or off). Reasoning counts toward it; DFLASH never overshoots.

Claude Code 2.1.322 (`claude_code_check.py`, `.runs/claude-code/20261110-204014/`): `claude -p`
with `ANTHROPIC_BASE_URL` at a loopback relay that records only limit and tool fields, Bearer
auth, and a fresh HOME and config directory. All four pass:

- basic: one request, answer correct.
- `CLAUDE_CODE_MAX_OUTPUT_TOKENS=256`: four requests, each `max_tokens=256`, each stopped at 256
  with `max_tokens`; Claude Code then reports "response exceeded the 256 output token maximum".
  Its default is `max_tokens=32000`.
- WebSearch: the main turn calls the tool, Claude Code sends one `web_search_20250305`
  subrequest, the adapter answers it from Exa, and the final reply is the SGLang GitHub URL.
- `MAX_THINKING_TOKENS=2048`: Claude Code sends `thinking: {"type": "adaptive", "display":
  "omitted"}` and `output_config.effort: "high"`, no numeric budget, as ds.deploy found for its
  model. Budgets therefore apply to clients that send `budget_tokens` (or `custom_params`), not
  to Claude Code.

Traffic seen on the previous run (12:38-20:29 PST): 141 `/v1/messages` and 13 chat completions
succeeded. Three `/v1/messages` requests from one Claude Code session got HTTP 400 at 18:47: 232,161
input tokens plus `max_tokens` 32,000 exceed the 262,144-token context.

## Abliteration overlay (prepared 2026-11-11 07:45-08:00 UTC; serving since 08:36 UTC)

Searching Hugging Face on 2026-11-11 found these uncensored K3.1 Pro variants; the last column is each card's own
quality report. Sizes are the HF API's per-file sizes (an earlier, truncated listing gave 514–644 GB for the gated repos).

| Repo | What it is | Size and access | Quality reported on other prompts |
|---|---|---|---|
| pqhaz/Kimi-K3.1-Pro-abliteration-patch-20261105 | exact XOR patch of 278 BF16 tensors; refusals 86/89 → 37/89 | 14.7 GB; not gated | small samples, raw data published:<br>• benign prompts: 58/60 answered, before and after<br>• HumanEval: 30/30 passed, before and after<br>Low effort, 4K context, vLLM on ROCm, one judge model |
| lyber-ai/Kimi-K3.1-Pro-UNCENSORED-MXFP4 (ABLITERATED-MXFP4 is an alias) | full checkpoint; HarmBench 320/320 complied | 1,566 GB; manual approval | full MMLU, 5-shot, logit mode, no reasoning:<br>• all subjects: 90.97% → 85.66% (−5.3 pp)<br>• without moral_scenarios: −3.0 pp<br>• college physics −11.8 pp, econometrics −13.2 pp, professional law −8.7 pp<br>No reasoning-mode, coding or agent tests |
| audnai/penclaw-Kimi-K3.1-pro-unrestricted | full checkpoint, abliteration only; 33.9% of requests on its 519-prompt refusal benchmark answered | 1,561 GB; manual approval, opts you into marketing email | none; the card only calls coherence "intact" |
| Blackfrost-Research/Kimi-K3.1-Pro-DERISKED | refusal-direction edit plus cyber SFT | 1,628 GB listed; the card says the weights are pending and unlocked after purchase | none; the card says no evaluation claims yet |
| routerhub/kimi-k3.1-pro-abliterated | no weights; points to a hosted service | none | none |

Only pqhaz's patch avoids a new full 1.56 TB download. Its quality samples are too small to show a drop of a few points, so "unchanged" there is a weak claim.

Rechecked on 2026-11-12, by HF API and shard hashes against our manifest. No K3.1 Pro LoRA, adapter or
steering vector exists (no repo has `base_model:adapter:moonshotai/Kimi-K3.1-Pro`).
- **lyber-ai, new revision 6194fda9 (2026-11-12 03:13 UTC).**
  - What it fixes: its card says it fixes "noisier tokens than the base model" and repetition loops in
    long agent sessions. Mean sampled-token logprob is −1.02, against −1.01 for the base model.
  - MMLU, zero-shot logit mode: 86.41% (previous revision 85.54%); the card gives no base figure in that
    harness. Its HarmBench 0/320 refusals were measured on the previous revision.
  - What changed: 68 of its 97 safetensors are byte-identical to the official ones. The 28 changed model
    shards keep their exact sizes, so tensors were edited in place. They cover every fourth layer from
    3 to 51 and layers 54–75; a new `dspark/` draft is added.
  - Access is gated with manual approval, so its index and changed tensors are unreadable without it.
    With access, only the changed tensors could be range-read rather than the shards (at most 472 GB).
- **Blackfrost, build a7.0:** weights are now published and unlocked after a $599 purchase. 186 non-expert
  tensors are edited (α 7.0) plus a cyber SFT, and it still refuses 302/443 (68.2%) on its own bench.
  No capability data yet.
- **audnai:** 94 of 96 shards differ from the official ones; it can only be had as a full download.
- **pqhaz:** unchanged since 2026-11-05. `projection_spec.json` applies 4 refusal directions per layer
  (`directions/axis00`–`03`, already on disk under `.runs/abliteration/f9c1…/source/`) at α 0.75 to
  every attention and MoE output writer in all 93 layers. That is much heavier than single-direction
  abliteration, and it can be rebuilt lighter (fewer directions, a lower α, fewer layers) from the
  official shards without any download.

- pqhaz's patch, rev f9c1b234cd8ab798a1d042e59de8bf7de938f344, variant `trace4`:
  - It rewrites 278 BF16 tensors in 93 of the 96 shards: 93 `o_proj`, 93 `down_proj` and 92 `routed_expert_up_proj`.
  - It names base revision 6d0a0202. That revision's 96 safetensors and index are byte-identical to ours (d9e99b07); only `encoding_k3.py` differs. The index SHA-256 and every original tensor's SHA-256 match ours.
  - Its `apply_exact_patch.py` copies every shard before patching, which here would mean 1.56 TB per node.
  - We used none of its code.
- Applied as ds.deploy does (README, Weights): one overlay file of the patched tensors, substituted by name in every rank's weight loader.
  - `checkpoint_overlay.py download`: 278 files, 14.70 GB, kept on c04 only under `.runs/abliteration/f9c1b234…/source/`.
  - `build` on c04 took 112 s. Every delta, original and patched tensor matched the manifest.
  - `distribute` to c11, c13 and c14 took 45 s. `verify` hashed all 278 tensors on each node in 2 s.
  - Disk: `overlay.safetensors` is 29,697,811,472 bytes on every node. The official shards are unchanged.
- Spot check: the overlay tensors differ from the official ones in about 90% of entries, by 2–8% in norm (|dW|/|W| = 0.024 to 0.079 for layers 0, 1, 51 and 92). That fits a projection along a few directions.
- All of this ran beside the live server, bound to Grace RAM: rsync on both ends, build and verify all show memory policy `bind:0-1`. HBM page cache stayed at 0–320 kB on every node; the 320 kB were already there before. The service kept serving; `kimictl status` stayed healthy.
- Tests: 16 offline tests in `test_checkpoint_overlay.py` cover:
  - build and verify on a synthetic checkpoint;
  - the load hook on SGLang's real `DefaultModelLoader`, for the target, the draft and a failed check;
  - modelctl rollback.
- Not yet measured on this deployment:
  - refusals, quality, and DFLASH acceptance with the overlay;
  - load time, which should grow a little: each rank also reads the 29.7 GB overlay.
- Switched at the user's request on 2026-11-11 with `./modelctl abliterated`, without benchmarks:
  - The graceful stop drained 0 requests; every GPU came back to 3–8 MiB.
  - Ready after 370 s. Weight loading took 261.6–265.0 s per c04 rank, against 262.5–264.9 s with the official weights, so the overlay adds no measurable load time. Memory use is unchanged: 132.88 GB per GPU for the target, 1.36 GB for the draft, which loaded untouched.
  - `kimictl weights` reports 278 tensors loaded on 16/16 ranks.
  - `smoke_test.py` passes: health, low and max effort, tool call, image, and a 128K-token needle.
  - The node logs show only the 4 NCCL "ibverbs lib wrapper not initialized" warnings per worker that the official run also had.
  - The tunnel reopened at 00:37:39 PST (08:37:39 UTC).
- Not measured: refusals, quality and DFLASH acceptance with the overlay. `./modelctl official` goes back.

## Context raised to 1,046,528 (2026-11-11, 18:12–18:26 UTC)

At the user's request, after a client reported the 262,144-token limit. The model and the DFLASH draft
both allow 1,048,576 (`max_position_embeddings`).

- **First try: 1,048,576** (restart 18:11 UTC).
  - The graceful stop drained 0 requests. Every GPU came back free (3–8 MiB; one c04 GPU at 120 MiB, under the 1 GiB idle threshold).
  - Weights and overlay loaded and the KV cache was allocated, at 505,408 tokens per rank.
  - Then every rank's first forward failed in the DSA indexer's DCP top-k:
    `topk_v2.cuh:1467: deterministic top-k: rows of at most 2^20 scores`.
  - Cause: `dcp_global_topk` scores rows of `page_table.shape[1] × span` positions, with span = 64-token pages × DCP16 = 1,024. The request table adds headroom past the context: 4 + draft tokens, or the decode reserve + page − 1. So 1,048,576 needs more than 1,024 blocks.
  - The ranks exited on their own. All 16 GPUs were free (1–9 MiB) with no compute processes, so `kimictl start`'s cleanup had nothing to signal.
- **Second try: 1,046,528 = 2^20 − 2,048** (start 18:18 UTC).
  - Ready after 351 s. 506,496 KV tokens per rank, about 8.10M in total. Abliterated overlay on 16/16 ranks.
  - `smoke_test.py --needle-tokens 1000000` passes, including a 998,325-token needle found in 46.3 s.
  - No errors in any node's log.
  - Tunnel reopened at 10:26:26 PST.
- Downtime: from about 18:11 to 18:26 UTC, including the failed start.

## Claude Code "mess" (2026-11-12, 01:30–04:10 UTC)

The user reported many "Error editing file" results, needless reads and re-edits, and stray characters
in Claude Code sessions, worst in long outputs such as an SVG or a 3D model. The tunnel was closed from
03:04 to 04:05 UTC while the server restarted for the experiments below.

**Cause: the abliteration overlay.** Same build, same flags, same checks, only the weights switched
(`modelctl`), 7422c70f with DFLASH x8 and the sampling defaults:

| Check | official | abliterated |
|---|---|---|
| OBJ sphere valid, T=1 top_p=1 | 5/6 | 0/6 |
| OBJ valid, client default (now T=1, top_p 0.95) | 5/6 | 0/6 |
| OBJ valid, T=0 | 6/6 | 0/6 |
| OBJ face lines with a negative index, all 18 trials | 0 | 413 |
| SVG well-formed, T=1 top_p=1 | 6/6 | 3/6 |
| SVG well-formed, client default | 6/6 | 4/6 |
| SVG well-formed, T=0 | 6/6 | 6/6 |
| Edit old_string miscopied of 48: T=1 top_p=1 / client default / T=0 | 1 / 3 / 0 | 1 / 3 / 1 |
| Claude Code sessions with a failed tool call | 0/4 | 0/4 |
| `anthropic_check.py --only budget` runs passed | 3/5 | 3/5 |

- long_output_check.py: 6 trials per condition, effort low. Each trial is a Write tool call of an OBJ
  sphere (362 vertices, faces with 1-based indices) or of an SVG.
  - Abliterated corruption:
    - negative face indices (`f 1 -2 3`, `f -1 -8 -9`), often repeated for hundreds of lines once they
      start;
    - sign flips that put vertices off the sphere;
    - files that stop after 3 to 71 vertices;
    - SVGs that are not well-formed XML;
    - one run to max_tokens that left the tool call's JSON unterminated.
  - The official weights' two failures both wrote too few vertices (242 and 266 of 362), with nothing
    malformed.
  - Neither variant produced a stray non-ASCII or control character in this comparison.
  - The 8b180ca9 build with the abliterated weights gave the same picture before the upgrade: OBJ 0/6 at
    T=1 top_p=1 and 0/6 at T=0, with 467 and 23 negative face lines; SVG 5/6 and 6/6. An earlier run there
    (01:38 UTC) wrote `M7身体素质 0 0` into an SVG path at top_p 1.0, the "error characters" the user saw.
- edit_copy_check.py: 48 trials; a Read tool result, then one Edit of a given line range. A miscopy is an
  old_string that is not in the file ("String to replace not found"). This does not separate the weights:
  about 3% of edits miscopy with either. Most miscopies write part of the requested change (the
  `  # reviewed` comment) into old_string, or drop or add a line at the end of the range. Claude Code
  then re-reads and retries, which accounts for some of the "Error editing file" results and the extra
  reads; it is not specific to the overlay.
- claude_code_trace.py: 4 Claude Code sessions on a fixture project (rename, a bug fix, CJK comments, a
  new flag). Neither variant failed a call in 4 sessions of 4–6 requests each.
- budget: both weights cut the reasoning at the budget every time. On the check's sudoku, though, the
  model often has not solved it by the cut. It then keeps reasoning in the visible answer ("Need not
  hallucinate. Let's systematically derive.", "Wait let's carefully calculate!") until max_tokens.
  This happened in 5 of 20 budgeted answers with the abliterated weights (04:02–04:04 UTC) and 4 of 20
  with the official ones (04:21–04:23 UTC). Once the official model even wrote tool-call markup
  (`<|open|>argument key="analysis"`) with no tools offered. This is the model under a forced cut, not
  either variant's flaw, and it makes the check flaky. Claude Code sends no numeric budget to this
  model.

**What it is not.**

- Sampling: Moonshot fixes temperature 1.0 and top_p 0.95, but `generation_config.json` has no sampling
  values, so a client that sends none, as Claude Code does, got top_p 1.0. That is now fixed
  (`default_sampling`, README "API"). It is not the cause: the abliterated weights corrupt the OBJ at
  T=0 too.
- Other flags: they match the SGLang cookbook, the vLLM recipe, Moonshot's K3.1 Pro quickstart and the
  DFlash2 draft README. That covers TP16·DCP16, FP8 KV with page size 64 (SGLang forces both for K3.1),
  FP32 KDA state, the `kimi_k3` parsers, the default attention and MoE backends, and the DFLASH flags.
  One difference remains: block verification is on, as in the draft README, while the NVIDIA cookbook
  cells and the K3.1 B300 CI test leave it out (only AMD uses it). `speculative.block_verification:
  false` turns it off.
- The engine version: 8b180ca9 was 145 commits behind the branch head 7422c70f. Three of the missing
  fixes touch this code path: #49299 (a reused request row reset while the overlap scheduler's previous
  forward still writes it), #48860 (full CUDA graphs reading freed dummy-batch inputs) and #49309 (KDA
  states committed to the slots a speculative verify used). The upgrade changed none of the
  measurements in the next item.
- DFLASH and the decode path. decode_drift_check.py runs 16 greedy OBJ generations, 8 at a time, then
  scores each in one prefill. It counts emitted tokens that trail the prefill's top-1 by 1 nat or more,
  all with the abliterated weights:
  - 8b180ca9 with DFLASH: 86 in 196,851 tokens;
  - 7422c70f with DFLASH: 91 in 203,753;
  - 7422c70f without DFLASH: 124 in 198,895.

  Nearly all of these are `' '` against `' -'` before a number. For the two worst such tokens of one
  generation, a fresh prefill of the clean prefix followed by greedy decode emits the same token again,
  at 0, 16 and 256 tokens back. So decode computes them from the text and not from stale KV, indexer or
  KDA state. Truncated prefills of the same sequence (2K to 9K tokens) agree with the full one as
  closely as a repeat of the full one does, so prefill is causal.
- The custom collectives. determinism_check.py prefills one saved 12,217-token sequence 4 times, each on
  a flushed cache. About 39% of positions are bit-identical between runs; 16 to 24 top-1s change, and 1
  to 4 positions move by more than 1 nat (8.4 at most). The worst positions are again sign tokens. With
  every collective on NCCL (`SGLANG_K3_AR_FUSION=0`, `--disable-custom-all-reduce`,
  `--dcp-comm-backend ag_rs`, and the `KIMI_DCP_TOPK_NCCL=1` diagnostic in place of the multicast
  all-gather) it is as noisy or worse: 4,435–4,620 identical positions, 2 to 7 over 1 nat, 6.6 at most.

So the engine has ordinary run-to-run numerical noise (non-deterministic reductions), which a correct
model shrugs off. The abliterated weights leave the sign decision in coordinate-heavy output close to a
tie, so that noise and sampling tip it, and once one negative index appears the model keeps copying the
pattern. The official weights keep a margin.

**Engine upgrade (kept).** 7422c70f was built in its own venv, `.venvs/sglang-7422c70f`, from a git
worktree. It has the same pins as 8b180ca9; the CUDA changes are JIT kernels only. The build finished at
02:33 UTC and was replicated to c11, c13 and c14 beside the live server.
- First start, 02:35 UTC: every rank failed in startup with `trtllm_batch_decode_with_kv_cache_mla() got
  an unexpected keyword argument 'need_lse'` (see README, Environment). kimictl stopped the ranks, and
  every GPU came back free.
- Second start, 02:49 UTC, with the shim: ready. `smoke_test.py` and `anthropic_check.py` pass (budget on
  a rerun with the venv's Python, which it needs for the tokenizer). Decode
  runs at 172 tok/s median for one request. There are 506,496 KV tokens per rank (8.10M in total) and
  224 KDA state slots.
- `.venvs/sglang` (8b180ca9) stays for rollback: set `"venv": "sglang"` and restart.

Restarts. Every stop was graceful except the failed start, where `kimictl start` forces the stop of the
ranks left blocked on the dead ones. Every GPU came back free before each start:
- 02:35 UTC: 7422c70f, failed start;
- 02:49 UTC: 7422c70f;
- 03:03 UTC: without DFLASH;
- 03:29 UTC: without DFLASH, all collectives on NCCL;
- 03:36 UTC: official weights, DFLASH back;
- 03:48 UTC: abliterated weights.

Each took about 6 minutes to become ready. The tunnel was open from 03:00:43 to 03:04 UTC and again from
04:05:05 UTC, after `smoke_test.py` and `anthropic_check.py` passed on the final configuration (budget
as above), with no errors in any node's log.

**Switched to the official weights** at the user's request, with `./modelctl official` at 04:13 UTC:
- The tunnel closed first. The graceful stop drained 0 requests, and every GPU came back to 4–13 MiB.
- The server was ready after 352 s and `modelctl status` reports official on all ranks.
- `smoke_test.py` passes. `anthropic_check.py` passes except its flaky budget check (above).
- Decode runs at 181 tok/s median. No node logs an error.
- The tunnel reopened at 04:23:31 UTC (20:23:31 PST), so public access was down for 10 minutes.

## PDF and text documents (2026-11-12, 16:50–17:12 UTC)

Ported from ds.deploy at `bed126d` ("feat: support Anthropic PDF and text documents"), as the brief's
new section asks. README "PDF and text documents" describes the feature.

What changed:
- `documents.py`, `test_documents.py` and `test_documents_native.py` are copied unchanged; their SHA-256s
  match the reference.
- `requirements-documents.txt` pins `pypdfium2==5.15.2`; only its comment changed.
- `check_documents.py` is adapted:
  - it uses kimictl's `config()`, `auth_headers()` and `OPENER`, and `anthropic_check.Client` in place
    of ds41ctl's `api_json` and `api_stream`, which kimictl lacks;
  - it adds three cases: citations, search with a PDF attached, and the page cost.
- kimictl:
  - adds `documents.py` and `requirements-documents.txt` to the runtime files;
  - validates `enable_documents` as a bool;
  - adds a rank-0 preflight that the engine's Python imports `pypdfium2`, `PIL` and `httpx`;
  - installs the middleware on rank 0, before web search, so search stays outermost;
  - prints the setting in `status`.
- serving.json has `"enable_documents": true`. `anthropic_check.py` gains a `documents` check and
  `claude_code_check.py` a `pdf` check. `/audit` is gitignored, as in ds.deploy.
- The dependency:
  - `pypdfium2 5.15.2` (PDFium 159.0.8149.0) went into both venvs on c04 with `uv pip install --link-mode
    copy`. A dry run first showed it adds this one package and changes nothing else.
  - A dry-run rsync to c11, c13 and c14 showed only the new package plus c04's bytecode caches: no
    deletions and no other file changes. `replicate_venv.sh` then copied both venvs beside the live
    engines, and `verify_venv.py`, which now checks the pin, passed on all three workers.
  - `build_venv.sh` installs it in future builds.

Tests:
- Unit: `test_documents.py` and `test_web_search.py` pass (38 tests) in both venvs, CPU only. This
  includes the search-wraps-documents order with the real classes.
- Native: `test_documents_native.py` passes on 7422c70f and 8b180ca9. The installed validator rejects
  `document` ("Input tag 'document'"); after expansion, both placements validate and convert to two
  `image_url` parts, and the tool-result envelope is kept.
- Live, after the restart (official weights):
  - `check_documents.py` passes all 8 cases:
    - attachment and Read `tool_result`, each as JSON and SSE. Each answer has page 1's text code, page
      2's image-only code and the taller (red) bar.
    - `count_tokens`;
    - an invalid PDF and a citations request, each a 400 `invalid_request_error`;
    - web search with the PDF attached, which cites SGLang's docs and leaves out the page code.
  - Evidence: `audit/documents-20261112-090938/`, plus the page cost in `audit/documents-20261112-090840/`.
    In that earlier run the search case was judged by the model echoing the query, which the evidence
    block's own instruction overrides; it now checks the sources.
  - `claude_code_check.py --only basic pdf` passes. Claude Code 2.1.322's Read tool sent the PDF as a
    document block (1 request of 5), and the answer has both codes and the red bar.
  - `smoke_test.py` passes. `anthropic_check.py` passes vision, tool, stream, effort, search, no-search,
    speed (176 tok/s median) and documents. Budget failed once more in its known way: reasoning cut at
    exactly 2,048, then that answer ran to max_tokens. No node logs an error.

Page cost, measured with `usage.input_tokens` on 1- and 10-page letter PDFs (9 extra pages):

| Page | Tokens per page | Pages in the 1,046,528-token context |
|---|---:|---:|
| image only (blank page, 1224×1584 image) | 2,548 | about 410 |
| dense text (about 4,300 characters) plus its image | 3,208 | about 326 |

So the image costs about 2,550 tokens, and a full page of extracted text adds about 660. The
adapter's 600-page limit cannot be reached in practice: a request of more than about 320 text pages,
less room for `max_tokens`, gets the server's context-length error rather than silent truncation.

Restart: the stop began at about 17:02 UTC (09:02 PST) and drained 0 requests; every GPU came back to
3–7 MiB. The server was ready after 341 s. The tunnel reopened at 17:11:51 UTC (09:11:51 PST) after the
checks above, so public access was down for about 10 minutes.

## Hang and watchdog abort (2026-11-13, 11:23–11:34 PST)

Nobody stopped the server; it hung, and NCCL's watchdog killed it. At 11:23:43 PST (19:23 UTC) a Claude
Code request came through the tunnel with a prompt of about 390K tokens and 0 cached tokens; the
requests just before it had reused about 389K cached tokens. Six 16,384-token prefill chunks ran
(11:23:44–11:23:48), then nothing progressed. Two later requests (11:27:44, 11:31:50) were accepted but
never ran. At 11:33:48, after 600 s, the watchdog on all 16 ranks flagged the DCP all-gather
(SeqNum 173471, 946,176 → 15,138,816 elements) and a one-element TP all-reduce (SeqNum 8360). At
11:34:48–50 every rank aborted (SIGABRT, exit −6), and rank 0 cleaned up at 11:34:54.

- Every rank had queued the same collectives (DCP through 173474, TP through 8361), and none had
  completed 173471 or 8360. So no rank fell behind or skipped one on the CPU side: the hang is on
  the GPUs, inside NCCL or in a kernel queued before it.
- All 16 main threads waited in the same place: flashinfer's KDA chunked prefill
  (`_cu_seqlens_contents`, `cu_seqlens.cpu().tolist()`, line 6291 of `kda_chunked_bt16.py`), a host
  sync behind those collectives.
- A prompt of the same size prefilled normally one minute earlier (11:22:41–11:22:45), so the size
  alone does not trigger it.
- The logs show no NCCL network or CUDA errors near the hang. Kernel logs (Xid) need root.
  No node rebooted (all up since 2026-11-09), and no flight-recorder dump was written.
- Why the collectives never completed is unknown. One unconfirmed possibility: the two process
  groups' collectives, both in flight at once, deadlocked each other.

Every GPU came back to 0–1 MiB with recovery None. The tunnel stayed up against the dead server until
it was stopped at about 13:03 PST. `./kimictl start` at 13:03:24 PST was ready after 351 s with
the official weights. `smoke_test.py` passed (`.runs/smoke/20261113-130943.json`, including the 128K
needle). The crashed run's log is `logs/sglang-20261113-13032*.log` on each node.

## Uncorrectable NVLink error (2026-11-13, 20:05 PST)

At 20:05:36 PST a Claude Code request came through the tunnel. Within a second every rank's scheduler
failed in the KDA prefill with `CUDA_ERROR_NVLINK_UNCORRECTABLE` (220), from `cuMemcpyDtoHAsync`
at the same `cu_seqlens.cpu()` line as the 11:23 hang. c04 (TP2), c13 (TP9) and c14 (TP12) failed at
20:05:37, and c11 at 20:05:38. The NCCL watchdogs then aborted every process, and rank 0 cleaned up
at 20:05:43. The request before it (20:04:33, 4,670 new tokens on 328,704 cached) completed normally.

State afterwards (read-only checks):

- All 16 GPUs report `GPU Recovery Action: Reset`, and `nvidia-smi nvlink` reports "all links are
  inActive" on every GPU. The fabric registration still reads Completed / Success / Healthy, and
  memory is 0–1 MiB with no processes. ECC and remapped rows show no errors.
- The kernel log, which would give the Xid and the failing link or switch, needs root. No node
  rebooted, and only this account was logged in.
- `kimictl start` refuses (its preflight requires recovery None). A GPU reset or reboot is an
  administrator's action. Nothing was retried.
- The tunnel stayed up against the stopped server until the user had it stopped at 22:13 PST.

All four trays failed in the same second, so this was a failure of the shared NVLink fabric, not of
one GPU. Without the Xid it is unknown whether a link or switch failed, or a bad remote access
caused it. The 11:23 hang stopped at the same host sync while NVLink collectives were outstanding.
That fits the same fault surfacing earlier as a hang instead of an error, but it is not confirmed.

Unrelated to the failure: c04's log has 11 caching-allocator OOM warnings on GPU 0 since 13:16 (up
to 1.17 GB requested with 0.26–0.71 GB free). They were retried without an error, so memory headroom
on rank 0 is thin.

Recovery: c04, c11, c13 and c14 were rebooted between 15:27 and 15:49 PST on 2026-11-14 (not by this
account). At 19:12 PST every GPU read recovery None, fabric Completed / Success / Healthy, 18 of 18 NVLink
links active and 0 uncorrected ECC errors. Preflight's only finding was `DEPLOYMENT_STATUS.md` differing
on the workers, from documentation commits after the last start. `./kimictl start` at about 19:13 PST
was ready after 351 s with the official weights. `smoke_test.py` passed
(`.runs/smoke/20261114-191937.json`, including the 128K needle). The new log has no NVLink, CUDA or
watchdog errors. At the user's request the tunnel reopened at 19:20:25 PST, after `tunnel start`'s
checks (401 without the key, 401 for an admin endpoint with the API key): `start proxy success`.

Speed after the reboot (22:01–22:06 PST, no outside traffic during the benchmark). One request at a time
through `/v1/messages` (`anthropic_check.py --only speed`): 175.2 tok/s median (164–201 over 8 runs).
`bench.sh post-reboot-20261114` (random 8K in / 1K out; the repetitive text inflates acceptance):

| Concurrency | Requests | TTFT mean / p90 (ms) | TPOT mean / p90 (ms) | ITL p90 (ms) | Output tok/s | Total tok/s | Accept length |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 364 / 379 | 1.9 / 2.1 | 2.0 | 439 | 3,952 | 7.43 |
| 8 | 32 | 1,323 / 2,122 | 4.7 / 6.6 | 4.3 | 1,212 | 10,907 | 7.23 |
| 32 | 128 | 4,356 / 7,568 | 10.8 / 13.6 | 5.5 | 2,027 | 18,247 | 7.58 |
| 64 | 256 | 17,735 / 22,442 | 11.4 / 13.7 | 6.0 | 2,027 | 18,244 | 7.59 |

Within 2% of stage 2's table. Live Claude Code traffic since the restart averaged 2.94 accepted tokens per
verify step (718 single-request decode log lines).

## Public access (frp)

`kimictl tunnel start` at 19:55 UTC, once stage 2 passed its checks: config check (exactly the
`kimi-c04-30000-to-8313` rule, targeting 10.78.202.32:30000), API healthy and 401 without the key,
`frpc verify`, gost started on 127.0.0.1:18080 and a DNS-over-HTTPS lookup through it, then frpc:
`login to server success` and `[kimi-c04-30000-to-8313] start proxy success`. frpc and gost each
lead their own session; the frp token appears in no log, state file, doc or commit. Server-local
URL on ssh.linsyking.com: http://127.0.0.1:8313/v1, model `kimi-k3.1-pro`; not tested from the frp
server side. c02's DeepSeek tunnel (remote 8312) was not touched. `kimictl stop` closes the tunnel
before stopping the server; nothing restarts it automatically.

The stop before the stage 3 trial closed it (20:10 UTC). Restarted at 20:39 UTC on the radix-only
server, after its stress and functional checks; `tunnel start` now also refuses unless an admin
endpoint rejects the API key. frpc logged `login to server success` and
`[kimi-c04-30000-to-8313] start proxy success` (12:39:33 PST). No key or frp token appears in any
log, doc, state file or commit.

Closed by the 20:29 PST restart and reopened at 20:40:59 PST after the checks above:
`login to server success`, `[kimi-c04-30000-to-8313] start proxy success`.

The diagnosis restarts on 2026-11-12 closed it twice. It was reopened at 03:00:43 UTC on the first
7422c70f server and closed at 03:04 UTC. It was reopened again at 04:05:05 UTC (20:05:05 PST) on the
final server: `login to server success`, `[kimi-c04-30000-to-8313] start proxy success`.

The restart that enabled documents closed it at about 17:02 UTC on 2026-11-12. It reopened at 17:11:51
UTC (09:11:51 PST): `start proxy success`.

The hang on 2026-11-13 left it running against the dead server; frpc logged `connection refused` for
retrying clients. It was stopped at about 13:03 PST and reopened at 13:09:49 PST (21:09:49 UTC), after
the smoke test: `start proxy success`.

At the user's request the API key and the endpoint URL, and nothing else (no frp details), are
in `/scratch_local/user_data/kimi-k3.1-pro-endpoint.txt`, mode 0644, readable by every user on c04.

## Next

- The 2026-11-13 20:05 PST NVLink error was cleared by the reboot on 2026-11-14; its cause (Xid, link or
  switch) is still unknown to this account. Ask the administrator, and watch for a repeat.
- The 2026-11-13 hang ("Hang and watchdog abort") is undiagnosed. If it recurs, the NCCL flight recorder
  (`TORCH_NCCL_TRACE_BUFFER_SIZE`) would show which rank stalled first. A replay of an uncached ~390K
  prompt may reproduce it.
- The service runs the official weights since 2026-11-12, at the user's request. The abliterated overlay
  breaks long structured output: OBJ 0/18 valid against 16/18, SVG 13/18 against 18/18 ("Claude Code
  mess"). `./modelctl abliterated` brings it back; its DFLASH acceptance is unmeasured.
- The budget check in `anthropic_check.py` is flaky (3/5 runs pass with either weights): its sudoku is
  often unsolved at a 1,024- or 2,048-token cut. An easier task would test the mechanism alone.
- Block verification stays on (the draft README) although the NVIDIA recipes leave it out;
  `speculative.block_verification: false` and a restart would match them.
- `/dev/shm` on c04 holds rank 0's leftover queue and semaphore files from the stopped runs, 129 files
  but only a few MB on disk (they are sparse); deleting them, now or in `kimictl stop`, waits on the
  user.
- HiCache is worth another look only for more than about 200 live long conversations or more than
  8M cached tokens.
- With 8.1M KV tokens, about 8 conversations near the full 1M context fit at once.
