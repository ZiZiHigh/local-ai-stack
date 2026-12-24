# Optimization notes: FX-6350 + GTX 1060 3GB + 12 GB RAM

Lab notes from tuning this llama.cpp stack on 2026-12-20, with a live
re-check on 2026-12-23. Some recommended downloads below were candidates at
the time and were not all fetched; each one is marked accordingly.

## TL;DR

1. **The CPU runs at 2.0 GHz after boot.** `cpu-freq.service` actively sets
   2000 MHz with the `userspace` governor. Raise it for real work:
   `~/ai/cpu-freq.sh 3100`. To make it permanent, edit both unit files as
   shown in [CPU frequency](#44-cpu-frequency). Expect roughly +40–50 % on
   CPU-bound work (9B prompt eval, CPU decode of Qwen4).
2. **RAM is 12 GB, not 16 GB.** `MemTotal` is 12208704 kB (11.4 GiB). The e820
   map shows 3 GB below 4G and 9 GB above 4G. Check whether a module is dead
   or missing with:
   ```bash
   pkexec dmidecode -t memory | grep -E 'Size|Speed|Type:|Locator|Manufacturer'
   ```
3. **Current fast model:** `Huihui-Qwen3.5-4B-abliterated.Q4_K_M.gguf` (2.7 GB).
   Measured 10.65 tok/s generation / 161.3 tok/s prompt eval at 1.94 GHz on
   2026-12-23; earlier `llama-bench` gave 11.2 / 157 tok/s at 2 GHz.
4. **Qwen4-35B-A3B is marginal on 12 GB.** From the repo, only `AD-IQ2_XXS`
   has a chance: shard 1 is 11.619 GB (fits only with mmap/lazy), shard 2 is
   the 11.520 GB PLE table read lazily from SSD. `IQ2_XS` (shard 1 = 12.710 GB)
   and anything larger does not fit. The download is incomplete: a sparse
   8.7 GB file with ~54 MB of actual data plus `.aria2` state. Resume command
   is in [section 3.4](#34-resuming-the-qwen4-download).
5. **MoE experiment:** `Qwen3-30B-A3B-Instruct-2507 UD-IQ2_XXS` (10.34 GB,
   single file, no PLE) with `-ngl 99 --n-cpu-moe 48` should fit in 12 GB.
   Not downloaded or tested.
6. **Engine:** stay on llama.cpp (commit `b80ec40`, 2026-11-29, version
   1.1.0-dev, already handles `qwen4exp`). Alternatives add nothing useful on
   this hardware; see [engine comparison](#45-engine-comparison).
7. **Build:** `rebuild.sh` had `GGML_FMA=OFF`; it is `ON` now because FX-6350
   has FMA3. The build was recompiled with `-mfma`. `llama-bench` on CPU
   showed no measurable difference (67.2 vs 67.9 t/s prompt, 2.02 vs 1.94
   tok/s generation, within noise); the flag is correct for the CPU.

## Hardware (measured facts)

| Component | Reality | Consequence |
|---|---|---|
| CPU | AMD FX-6350 (Piledriver, 2012), 6 cores / 6 threads | `/proc/cpuinfo`: `avx fma fma4 f16c sse4_2 bmi1`, no `avx2`, `bmi2` or `avx512`. Build with `-march=bdver2`. |
| CPU frequency | Held at 2.0 GHz by `cpu-freq.service`, governor `userspace` | Main reason everything is slower than older 3.1 GHz numbers. Steps: 1.4 / 2.0 / 2.5 / 3.1 / 3.6 / 3.9 GHz. |
| RAM | 12 GB (`MemTotal: 12208704 kB` = 11.4 GiB) | Not 16 GB. Needs mmap/lazy loading and small contexts for large models. |
| Swap | zram 4 GB (zstd), swappiness 10 | Absorbs a spike; a large model on zram thrashes. |
| GPU | NVIDIA GTX 1060 3GB (Pascal, sm_61), driver 580.196.07 | CUDA 13 dropped Pascal → Vulkan. No fp16 compute: fp32 shaders, bf16 off, integer dot on. 3318 MiB reported. |
| Disk | `/dev/sdb2`, SSD, 219 GB total / 66 GB used / 142 GB free | Enough for Qwen4 IQ2_XXS (23.14 GB) + 4 MB LoRA. |

Temperatures (`CPUTIN` on Nuvoton NCT6776): 2 GHz under load ~41 °C; 3.1 GHz
~45–47 °C (safe); 3.9 GHz ~65 °C before cleaning the cooler and reapplying
thermal paste. `k10temp` reports around 15–17 °C and is not a usable CPU
temperature on this board.

Installed build stack at the time of writing: `shaderc 2026.5-1` (provides
`glslc`), `vulkan-headers 1:1.4.370.0-1`, `vulkan-icd-loader 1.4.370.0-1`,
`nvidia-580xx-utils 580.196.07-1`, `cmake 4.5.2-1`. SPIRV-Headers is built
from a local checkout into `~/ai/deps` because `spirv-headers` was not
installed as a package.

## llama.cpp stack analysis

- Checkout: `~/ai/llama.cpp`, commit
  `b80ec40d090c71399d9eb42eed17f4575ddef97c` (2026-11-29, version 1.1.0-dev).
  `llama-arch` knows `qwen4exp`.
- `build/` CMake cache: `GGML_VULKAN=ON`, `GGML_AVX=ON`, `GGML_AVX2=OFF`,
  `GGML_SSE42=ON`, `GGML_F16C=ON`, `GGML_CPU_REPACK=ON`, `OPENMP=ON`,
  `GGML_NATIVE=OFF`, `LLAMA_CURL=OFF`, `GGML_FMA=ON` (fixed from `OFF`),
  `-march=bdver2 -O3 -mfma -mavx -mf16c`.
- On Pascal, `GGML_OP_LIGHTNING_INDEXER` requires `device->fp16`, which the
  1060 reports as 0 → that op falls back to CPU. The rest of Qwen4
  (`GATED_DELTA_NET`, `SSM_CONV`, `DSV4_HC`, `TOP_K_MASK`, `SET_ROWS`, …)
  works on Vulkan.
- `--n-cpu-moe` / `-ot` match `\.ffn_(up|down|gate|gate_up)_(ch|)exps` on
  `blk\.N...` and are backend-independent.
- `--load-mode mmap --lazy-mode on` (lazy PLE loading from SSD) is present in
  this build.

### Benchmark: Huihui Qwen3.5 4B Q4_K_M

`llama-bench -ngl 0 -p 128 -n 32 -t 6 -fa 1 -ctk q4_0 -ctv q4_0` on CPU, plus
the Vulkan profile:

| Configuration | pp128 (tok/s) | tg32 (tok/s) |
|---|---:|---:|
| CPU, pre-FMA build (2 GHz) | 67.94 | 1.94 |
| CPU, FMA build (2 GHz) | 67.20 | 2.02 |
| Vulkan, ngl 28 (2 GHz) | 157.36 | 11.17 |

Live re-check on 2026-12-23 at 1.94 GHz through `llama-server` with a
258-token prompt and 80 generated tokens:

```text
prompt eval time = 1599.43 ms / 258 tokens ( 6.20 ms per token, 161.31 tokens per second)
eval time        = 7414.38 ms /  80 tokens (93.85 ms per token,  10.65 tokens per second)
```

The `nvidia-smi` snapshot during that session showed 2818 / 3072 MiB VRAM used
by `llama-server`, GPU 35 °C, CPUTIN 35 °C, load 1.06.

## HF repo `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`

Architecture: `qwen4exp`, 35B total / ~3B active MoE, plus a 20B n-gram PLE
table and 2B MTP. Metadata: `block_count = 41` (40 layers + MTP),
`expert_count = 256`, 8 routed + 1 shared active, `emb = 2048`, native context
1,048,576. Repo `main = v6`, tags `v6` and `v1.8`.

### 3.1 Quant sizes

Total = shard 1 + shard 2 (PLE).

| Quant | Shard 1 | Shard 2 (PLE) | Total | Fits 12 GB? |
|---|---:|---:|---:|---|
| **IQ2_XXS** | 11.619 GB | 11.520 GB | **23.139 GB** | **Yes, with mmap/lazy** (shard 1 ~10.8 GiB) |
| IQ2_XS | 12.710 GB | 11.520 GB | 24.230 GB | No (shard 1 > 12 GB) |
| IQ3_S | — | — | 31.088 GB | No |
| IQ4_XS | — | — | 35.430 GB | No |
| Q4_K_M | — | — | 38.576 GB | No |
| Q5_K_M | — | — | 43.652 GB | No |
| Q6_K | — | — | 54.142 GB | No |
| Q8_0 | — | — | 59.993 GB | No |

Extras: `Qwen4-35B-A3B-Uncensored-LoRA.gguf` (0.107 GB),
`...-Repair-LoRA.gguf` (0.004 GB), `mmproj` F16 0.899 GB / BF16 0.903 GB
(vision), plus bf16/fp8/nvfp4/recompute directories. Use **Repair-LoRA**
(v6; model card claims better quality and 19.1 % fewer tokens).

### 3.2 What is inside the shards

- **Shard 1** (`...-00001-of-00002.gguf`, 11.62 GB): 911 tensors. Expert
  tensors `ffn_*_exps` 9.345 GB, attention/dense ~2.26 GB, `output.weight`
  0.417 GB (Q6_K, type 14), `token_embd` 0.286 GB (type 2).
- **Shard 2** (`...-00002-of-00002.gguf`, 11.52 GB): one tensor,
  `per_layer_token_embd.weight` `[128, 160003584]` Q4_0 — the PLE table. With
  `--load-mode mmap --lazy-mode on` it does not have to live in RAM all at
  once.

The publisher measured peak 12.75 GB on a 16 GB machine for XXS at 1024 ctx
and 13.93 GB for XS at 4096 ctx. Against 11.4 GiB usable this is very tight:
small context, small ubatch, zram as insurance, and `--no-warmup` so the
model is not touched end-to-end at startup.

### 3.3 Manual start command for Qwen4

```bash
~/ai/llama.cpp/build/bin/llama-server \
  --model ~/ai/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf \
  --lora  ~/ai/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  --host 127.0.0.1 --port 8081 --alias qwen4-35b-a3b-uncensored --jinja \
  -t 6 -ngl 0 \
  --ctx-size 8192 --batch-size 256 --ubatch-size 64 \
  --cache-type-k q4_0 --cache-type-v q4_0 --flash-attn on \
  --load-mode mmap --lazy-mode on --no-warmup
```

The model card recommends `-t 16 -tb 16 -b 32 -ub 32 -c 1024` for a
16-core / 16 GB CPU box. This machine has 6 cores, so `-t 6`; 1024 context is
too small for chat, hence 8192 / ubatch 64 / batch 256 as a compromise. If RAM
runs out: drop `--ctx-size` to 4096 and `--ubatch-size` to 32. GPU experiment:
`--n-gpu-layers 20 --n-cpu-moe 41` (41 expert layers on CPU, the rest on GPU),
only if KV fits in 3 GB.

This start path has **not** been tested end-to-end because the download is
incomplete. `start-llama.sh --dry-run --model <shard1>` shows the profile it
would use.

### 3.4 Resuming the Qwen4 download

The aria2 download was stopped on request; the partial file and `.aria2`
state remain. To continue from the same bytes:

```bash
cd ~/ai/models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS
aria2c -i .download.list -c -x4 -s4 -k1M --file-allocation=none --auto-file-renaming=false
```

`.download.list` contains shard 1, shard 2 and Repair-LoRA. Real throughput
through aria2 was roughly 100 MB/s. When it finishes, `.aria2` disappears and
`start-llama.sh` picks the model up; the launcher deliberately ignores any
`.gguf` that still has a `.aria2` file. Shard 2 only needs to sit next to
shard 1 in the same directory; llama.cpp finds it by filename.

## 4. Optimization notes

### 4.1 RAM and disk (12 GB)

- **mmap + page cache beats `--mlock`/`--no-mmap`** here. `ulimit -l` is
  8192 KB, so mlock cannot pin anything meaningful. For Qwen4 keep
  `--load-mode mmap` and `--lazy-mode on` so the PLE table is paged in by
  layer; `--no-warmup` saves the startup walk.
- **zram 4 GB** is the only overflow reserve. Keep `swappiness=10` so the
  kernel does not swap normal pages eagerly.
- For normal 4B–14B models keep only one model in RAM; `start-llama.sh`
  starts one server with one slot and does not allocate anything else.
- Do not add `--mlock` to the Qwen4 command; it would fail under the 8 MB
  limit.

### 4.2 VRAM (3 GB) and Vulkan

- Pick `-ngl` so weights + KV fit under about 2.7 GB, leaving ~290 MiB for
  the desktop: 4B → 28, 9B → 14, Gemma 12B → 12, Qwen 14B → 9.
- **KV cache `q4_0`** for both K and V is effectively mandatory; it saves
  hundreds of MB on longer contexts.
- 32768 context is the sensible ceiling for OpenCode (system prompt ~7k
  tokens). Smaller context means smaller KV and allows more layers on GPU;
  Qwen4 stays at 8192 because RAM, not VRAM, is its limit.
- `--flash-attn on` is supported by Vulkan and saves memory and time.
- Pascal has no fp16 compute, so shaders run fp32. Slower than newer cards,
  but functional; CUDA on sm_61 with CUDA 13 would not run at all.

### 4.3 CPU

- `-t 6`: FX-6350 has no SMT, six cores is six threads. More threads do not
  help and OpenMP adds overhead.
- `GOMP_CPU_AFFINITY` is unnecessary; frequency (4.4) matters more.
- `--ubatch-size`: 512 for dense models (4B–14B), 256 for Qwen4, 128 for the
  30B MoE.
- `--batch-size`: 2048 dense, 256 Qwen4, 512 MoE.
- `GGML_FMA=ON` since the 2026-12-20 rebuild; `-march=bdver2` (no AVX2) is
  the correct target.

### 4.4 CPU frequency

```bash
~/ai/cpu-freq.sh 3100        # pkexec cpupower frequency-set -f 3100MHz
```

Permanent change after reboot (both units set 2000MHz):

```bash
pkexec sed -i 's/2000MHz/3100MHz/g' \
  /etc/systemd/system/cpu-freq.service /etc/systemd/system/cpu-freq-resume.service
pkexec systemctl daemon-reload
pkexec systemctl restart cpu-freq.service
cpupower frequency-info | grep "current CPU"
```

At the time of the live check `scaling_cur_freq` was ~1.94 GHz, so the
service was doing its job. Remember this when comparing numbers.

### 4.5 Engine comparison

| Engine | Verdict |
|---|---|
| **llama.cpp master `b80ec40`** | **Chosen.** Supports `qwen4exp`, Vulkan on GTX 1060, lazy PLE from SSD, `--n-cpu-moe`, `--jinja`, `--reasoning-effort`. |
| ik_llama.cpp | CPU optimizations target AVX2+; GPU path is CUDA-only, which is dead on Pascal with CUDA 13. Wrong hardware. |
| KoboldCpp | Contains llama.cpp + Vulkan and has an `oldpc`/no-AVX2 build, but it is an alternative UI/package, not a faster kernel. |
| beebit | Rust, CPU + OpenCL, AVX2 preferred, aims at 0.5–8B and BitNet; no Vulkan backend, no 35B MoE support. |
| vLLM / Ollama | Ollama wraps llama.cpp; vLLM targets server-class GPUs. Neither helps a 12 GB / 3 GB box. |
| llamafile | Release lookup failed during research; it is a llama.cpp fork anyway. Not evaluated. |

### 4.6 Profiles in `start-llama.sh`

`start-llama.sh` matches the model filename to a profile and applies it
automatically. Override through environment:
`MODEL= CTX= NGL= NCMOE= UB= BATCH= KV= ALIAS= THREADS= PORT= HOST=`.
`--list` prints the models, `--dry-run` prints the command, and
`--model PATH` or `MODEL=path` starts directly without the menu.

| Parameter | 4B | 9B | Gemma 12B | Qwen 14B | Qwen4 35B-A3B | Qwen3 30B-A3B |
|---|---|---|---|---|---|---|
| `--ctx-size` | 32768 | 32768 | 32768 | 32768 | 8192 | 8192 |
| `--n-gpu-layers` | 28 | 14 | 12 | 9 | 0 (try 20) | 99 |
| `--cache-type-k/v` | q4_0 | q4_0 | q4_0 | q4_0 | q4_0 | q4_0 |
| `--ubatch-size` | 512 | 512 | 512 | 512 | 64 | 128 |
| `--batch-size` | 2048 | 2048 | 2048 | 2048 | 256 | 512 |
| `--threads` | 6 | 6 | 6 | 6 | 6 | 6 |
| `--flash-attn` | on | on | on | on | on | on |
| Extra | — | — | — | — | `--load-mode mmap --lazy-mode on --no-warmup`, auto Repair-LoRA | `--n-cpu-moe 48` |

The launcher skips `*-0000[2-9]-of-*.gguf` (shard 2+) and files that have a
`.aria2` sidecar.

### 4.7 OpenCode configuration

`~/.config/opencode/opencode.json` is included in the local backups. The
existing aliases are enough for the downloaded models; add a new model only
after the file exists, and set `ALIAS=` or rely on the profile. After editing
the config, run `opencode reload` (or restart the TUI), otherwise the running
TUI keeps the old variant list in memory.

Compaction settings for the 32k context (`auto: true`, `background: false`,
`keep.tokens: 6000`, `buffer: 8000`) and the `fast/low/medium/high` thinking
variants are documented in the main README.

## 5. Model candidates and download notes (checked 2026-12-20)

| Priority | Model | Size | Speed (estimate unless noted) | Arch / profile | Status |
|---|---|---|---:|---|---|---|
| Fast chat | `Huihui-Qwen3.5-4B-abliterated.Q4_K_M` | 2.71 GB | **10.65 tok/s measured** (1.94 GHz) | qwen35 / 4B | present |
| Fast upgrade | `mradermacher/Qwen3.5-4B-EmperoAI-Qwen3.8-Distill-Heretic-Abliterated-i1-GGUF` Q4_K_M | 2.71 GB | ~11 tok/s | qwen35 / 4B | not downloaded |
| Quality upgrade | `mradermacher/Qwen3.8-9B-Distill-uncensored-heretic-GGUF` Q4_K_M | 5.78 GB | ~2.8 tok/s | qwen35 / 9B (ngl 14) | not downloaded |
| MoE experiment | `unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF` UD-IQ2_XXS | 10.34 GB | 3–5 tok/s (guess) | qwen3 / 30B MoE | not downloaded |
| Exotic | `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` AD-IQ2_XXS + Repair-LoRA | 23.14 GB + 4 MB | untested | qwen4exp / 35B MoE | partial download |
| Maximum speed | Qwen3.5-2B Q4_K_M | 1.27 GB | ~25+ tok/s | qwen35 / 2B (ngl 99) | not downloaded |

Notes:

- Qwen3.8-9B Distill (`empero-ai/Qwen3.8-9B-Distill-GGUF` base, MMLU 0.751 vs
  0.546) was considered a strictly better replacement for the current 9B.
- Qwen3.5-4B EmperoAI Qwen3.8 was the equivalent upgrade for the 4B class.
- `mradermacher/Huihui-Qwen3.5-35B-A3B-abliterated-GGUF` Q2_K (12.82 GB) was
  not recommended: without lazy PLE it is one file that exceeds available RAM.
- MoE alternatives: `UD-IQ1_M` 9.69 GB, `UD-IQ2_M` 10.85 GB (more quality,
  still at the RAM ceiling).
- For `Qwen3-30B-A3B` use `-ngl 99 --n-cpu-moe 48`; untested.

Generic single-file download:

```bash
hf download <repo_id> <file.gguf> --local-dir ~/ai/models
# or faster:
aria2c -x4 -s4 -k1M -o <file.gguf> \
  "https://huggingface.co/<repo>/resolve/main/<file.gguf>"
```

## 6. Changes made on 2026-12-20

- `rebuild.sh`: `GGML_FMA=ON` plus comment; rebuilt successfully (rc=0,
  flags include `-mfma`, `CMakeCache.txt` has `GGML_FMA:BOOL=ON`).
- `start-llama.sh`: profiles for Qwen4 35B-A3B, Qwen3.8-9B, Qwen3-30B MoE and
  Qwen3.5-2B; 4B pattern changed to `*Qwen3.5-4B*`; skip shards and `.aria2`
  files; added `P_UB/P_BATCH/P_NCMOE/P_LORA/P_EXTRA`; checked with `bash -n`,
  `--list`, `--dry-run`.
- `cpu-freq.sh`: new helper wrapping
  `pkexec cpupower frequency-set -f "${1:-3100}MHz"`.
- `README.md` and the optimization notes: updated with real RAM size, FMA3,
  active `cpu-freq.service`, new profiles and model notes.
- `models/Qwen4.../`: kept partial file and `.download.list` after stopping
  the download.
- Backups under `backups/2026-12-20/`.

On 2026-12-23 the docs were reorganized into English (`README.md`,
`OPTIMIZATION.md`), screenshots captured from a live run, and git ignore rules
and a sanitized SearXNG config example added.

## 7. Untested paths and risks

- **Qwen4 35B runtime**: not downloaded in full, so real speed and peak RAM on
  12 GB are unverified. The publisher's peak 12.75 GB is above 11.4 GiB;
  zram and a smaller context may be required, with real risk of OOM/thrashing.
- **Qwen3.8-9B / 4B Empero / Qwen3 30B MoE**: speed estimates only; not
  downloaded or measured.
- **Permanent CPU frequency change**: requires root (not applied in these docs).
- **Qwen4 GPU layout** (`--n-gpu-layers 20 --n-cpu-moe 41`) is unverified.
- **SearXNG**: Docker service was disabled/inactive at the time of the live
  check; the container has to be started manually. Model information in these
  notes came from HF/GitHub APIs and the repo READMEs.
- **`llama-server` with `--ui-agent` / `--agent`**: not tested; the built-in
  browser UI is documented as chat only.
