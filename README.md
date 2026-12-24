# Local LLM stack on a 2012 AMD CPU and a 3 GB GPU

This is the working setup I use to run language models locally on my desktop:
a six-core AMD FX-6350 from 2012, 12 GB of DDR3 and an NVIDIA GTX 1060 3GB.
No AVX2, no working CUDA path for Pascal on CUDA 13, and not enough VRAM to
keep a 14B model entirely on the GPU.

Everything runs through a from-source build of
[llama.cpp](https://github.com/ggml-org/llama.cpp) with the Vulkan backend. A
single script, `start-llama.sh`, picks a model, applies the right offload and
cache settings for it, and starts an OpenAI-compatible server on
`127.0.0.1:8080` for OpenCode and a handful of helper tools.

The repository is not a generic installer. Most files here exist because
something on this particular machine broke, ran out of memory, or benchmarked
worse than it should have. The notes below are the short version; the full
lab log is in [`OPTIMIZATION.md`](OPTIMIZATION.md).

<img src="docs/img/launcher.png" width="720" alt="Terminal menu for choosing a model">

*`start-llama.sh` in interactive mode. Profiles are picked by model filename;
the experiment with the incomplete Qwen4 download is skipped automatically.*

## The machine

| Component | What is actually there | Why it matters |
|---|---|---|
| CPU | AMD FX-6350 (Piledriver, 2012), 6 cores / 6 threads | Has AVX, FMA3, FMA4, F16C and SSE4.2. No AVX2, BMI2 or AVX-512. |
| CPU clock | Locked at 2000 MHz by `cpu-freq.service` (`userspace` governor) | This is the state after boot. Allowed steps: 1.4 / 2.0 / 2.5 / 3.1 / 3.6 / 3.9 GHz. |
| RAM | 12 GB (11.4 GiB usable) | Not 16 GB. This sets the hard ceiling for model + KV cache + desktop. |
| Swap | 4 GB zram with zstd, `swappiness=10` | Catch-all for small overflow. Large models thrash on it. |
| GPU | NVIDIA GTX 1060 3GB (Pascal, sm_61), driver 580.196.07 | Vulkan reports 3318 MiB. CUDA 13 dropped Pascal, so CUDA is not an option. |
| Disk | SATA SSD, 219 GB total, about 142 GB free | Loads a 4B model in a few seconds; Qwen4 PLE reads lazily from disk. |
| Sensors | Nuvoton NCT6776 (`nct6775`), CPU label `CPUTIN` | `k10temp` on this CPU reads nonsense low values, around 15–17 °C. Ignore it. |

Temperatures measured with `tools/temp` (`CPUTIN`): around 41 °C at 2 GHz
under load, 45–47 °C at 3.1 GHz, and roughly 65 °C at 3.9 GHz. The last value
was reached before cleaning the cooler and replacing the thermal paste, which
is why 3.1 GHz is treated as the safe daily maximum here.

## Building llama.cpp without AVX2

Official llama.cpp builds expect AVX2. On Piledriver they die with
`Illegal instruction`, so the build has to be compiled locally with the CPU
target spelled out:

```bash
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$HOME/ai/deps" \
  -DGGML_NATIVE=OFF \
  -DGGML_SSE42=ON \
  -DGGML_AVX=ON \
  -DGGML_AVX2=OFF \
  -DGGML_FMA=ON \
  -DGGML_F16C=ON \
  -DGGML_BMI2=OFF \
  -DGGML_AVX512=OFF \
  -DGGML_VULKAN=ON \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DCMAKE_C_FLAGS="-march=bdver2" \
  -DCMAKE_CXX_FLAGS="-march=bdver2"
```

`rebuild.sh` wraps this with `git pull --ff-only` and
`cmake --build build -j$(nproc)`. The checkout currently sits at llama.cpp
commit `b80ec40` (version `1.1.0-dev`), which already knows the `qwen4exp`
architecture and has `--load-mode mmap --lazy-mode on`.

Two details about the build environment:

- SPIR-V headers are not installed system-wide. A checkout of
  `SPIRV-Headers` is installed under `~/ai/deps` and passed through
  `CMAKE_PREFIX_PATH`. The rest of the Vulkan toolchain is packaged:
  `shaderc` (`glslc`), `vulkan-headers`, `vulkan-icd-loader`, and
  `nvidia-580xx-utils`.
- `GGML_FMA` was originally `OFF` in `rebuild.sh` even though FX-6350 has FMA3.
  It is `ON` now. In `llama-bench` on the 4B model the difference disappeared
  in measurement noise (67.2 vs 67.9 t/s prompt on CPU), but the flag matches
  the hardware.

### Why Vulkan and not CUDA

The installed CUDA 13 no longer supports the Pascal architecture (sm_61).
The Vulkan backend works with the regular proprietary driver and needs no
CUDA toolkit. Pascal also reports no fp16 compute support, so shaders run in
fp32. It is slower than a modern card would be, but it works. Number of layers
that fit into the 3 GB is what actually limits generation speed.

The Vulkan device visible to llama.cpp:

```text
$ ./llama.cpp/build/bin/llama-server --list-devices
Available devices:
  Vulkan0: NVIDIA GeForce GTX 1060 3GB (3318 MiB, 347 MiB free)
```

The free number was taken while a 4B model was loaded; the desktop itself
keeps roughly 290 MiB of the 3 GB.

## Fitting a model into 3 GB VRAM and 12 GB RAM

The launcher keeps one model profile per filename pattern. Each profile sets
the layer count, context, KV cache type and batch sizes that fit this machine:

| Parameter | Qwen3.5 4B | DeepSeek 9B | Gemma 4 12B | Qwen3 14B | Qwen4 35B-A3B | Qwen3 30B-A3B |
|---|---:|---:|---:|---:|---:|---:|
| `--ctx-size` | 32768 | 32768 | 32768 | 32768 | 8192 | 8192 |
| `--n-gpu-layers` | 28 | 14 | 12 | 9 | 0 | 99 |
| KV cache K/V | `q4_0` | `q4_0` | `q4_0` | `q4_0` | `q4_0` | `q4_0` |
| `--batch-size` | 2048 | 2048 | 2048 | 2048 | 256 | 512 |
| `--ubatch-size` | 512 | 512 | 512 | 512 | 64 | 128 |
| Extra | — | — | — | — | `--load-mode mmap --lazy-mode on --no-warmup`, Repair LoRA | `--n-cpu-moe 48` |

All profiles use `--threads 6`, `--flash-attn on`, `--parallel 1`, `--jinja`
and `--reasoning-format deepseek`. The FX-6350 has no SMT, so six threads is
both the physical core count and the sensible upper limit.

Why the values are what they are:

- **Context 32768** is the practical floor for OpenCode. Its system prompt and
  tool definitions eat roughly 6–7k tokens before the conversation starts.
- **KV cache `q4_0`** saves hundreds of MB on the longer contexts. Qwen3 14B
  has 40 layers and no sliding window, so its KV cache is large. Layer 10 on
  that model already lands at 2996 / 3072 MiB, which is why the profile uses 9.
- **Gemma 4 12B** fits 12 layers partly because of its sliding window.
- **Qwen4 35B-A3B** is an experiment rather than a daily driver. The shard 2
  file contains the n-gram PLE table, which is read lazily through mmap from
  the SSD. On 12 GB it is extremely tight; see `OPTIMIZATION.md` for the full
  memory breakdown. The download in `models/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS/`
  is currently incomplete and sparse (8.7 GB apparent, about 54 MB on disk
  plus `.aria2` state). The launcher ignores any `.gguf` that still has a
  `.aria2` sidecar and skips `*-0000[2-9]-of-*.gguf` shards.
- **`--mlock` is not usable** here: `ulimit -l` is 8192 KB. Use mmap and let
  the page cache do its job.

## CPU frequency is part of the setup

`cpu-freq.service` runs `cpupower frequency-set -f 2000MHz` on boot, and
`cpu-freq-resume.service` repeats it after suspend. The machine is therefore
at about 1.9–2.0 GHz unless changed explicitly:

```bash
~/ai/cpu-freq.sh 3100        # pkexec cpupower frequency-set -f 3100MHz
```

To make 3.1 GHz survive a reboot, both unit files need the same edit:

```bash
pkexec sed -i 's/2000MHz/3100MHz/g' \
  /etc/systemd/system/cpu-freq.service \
  /etc/systemd/system/cpu-freq-resume.service
pkexec systemctl daemon-reload
pkexec systemctl restart cpu-freq.service
cpupower frequency-info | grep "current CPU"
```

The CPU part of prompt processing scales nearly linearly with clock. The GPU
part of decoding does not. On 3.1 GHz the 4B model gains roughly 40–50 % on
prompt eval; its decode rate stays mostly GPU-bound.

## Measured performance

Live check on 2026-12-23, CPU at 1.94 GHz, Qwen3.5 4B Q4_K_M, 28 layers on
Vulkan, 258-token prompt and 80 generated tokens, thinking disabled through
`chat_template_kwargs.enable_thinking=false`:

| Metric | Result |
|---|---:|
| Prompt eval | 258 tokens in 1.60 s = **161.3 tok/s** |
| Generation | 80 tokens in 7.41 s = **10.65 tok/s** |
| Server start to listening | about 4 s |

<img src="docs/img/server-log.png" width="720" alt="llama-server timing log and temperature output">

*The timing lines come from the llama-server log. `CPUTIN` is the real CPU
temperature; `k10temp` is only printed so nobody mistakes it for one.*

Earlier measurements, kept for comparison:

| Model | GPU layers | Generation | Prompt eval | Conditions |
|---|---:|---:|---:|---|
| Qwen3.5 4B Q4_K_M | 28 | 11.2 tok/s | ~157 tok/s | 2 GHz, Vulkan, `llama-bench` |
| DeepSeek V4 Pro Qwen3.5 9B Q4_K_M | 14 | ~2.8 tok/s | ~90 tok/s | 2 GHz |
| Gemma 4 12B Heretic Q4_K_M | 12 | ~1.3 tok/s | ~48 tok/s | 2 GHz |
| Qwen3 14B Abliterated IQ4_XS | 9 | ~1.4 tok/s | ~57 tok/s | 3.1 GHz |

Measurements are easy to ruin on this machine. My first request after
starting the server ran while Firefox was still loading in the background and
reported 4.89 tok/s instead of 10.65 tok/s. Run benchmarks on an idle desktop,
or at least keep an eye on `tools/temp` and `nvidia-smi`.

## The launcher

```bash
~/ai/start-llama.sh                  # interactive TUI (arrows, Enter)
~/ai/start-llama.sh --list           # models, sizes and effective profiles
~/ai/start-llama.sh --dry-run        # print the llama-server command only
~/ai/start-llama.sh --model PATH     # start a specific .gguf without the menu
MODEL=~/ai/models/x.gguf ~/ai/start-llama.sh
```

Profiles can be overridden from the environment without editing the script:
`MODEL= CTX= NGL= NCMOE= UB= BATCH= KV= ALIAS= THREADS= PORT= HOST=`. Extra
arguments after `--` are passed through to `llama-server`. The last selected
model is remembered in `~/.cache/llama-last-model`.

The script picks the profile with a `case` match on the model filename, so
renaming a file can silently move it to the default 16k / 9-layer profile.
`--list` and `--dry-run` exist mostly to catch that before waiting for a load.
If port 8080 is already occupied the launcher refuses to start another server;
llama-server is started with one slot anyway, so only one model can be served
at a time.

Models currently present in `models/`:

| File | Size | Aliased as |
|---|---:|---|
| `Huihui-Qwen3.5-4B-abliterated.Q4_K_M.gguf` | 2.7 GB | `qwen35-4b-abliterated` |
| `DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q4_K_M.gguf` | 5.8 GB | `deepseek-v4-pro-qwen35-9b` |
| `gemma-4-12b-heretic-Q4_K_M.gguf` | 7.4 GB | `gemma4-12b-heretic` |
| `mlabonne_Qwen3-14B-abliterated-IQ4_XS.gguf` | 8.1 GB | `qwen3-14b-abliterated` |

The weights are not part of the repository; see `.gitignore`. The server
exposes an OpenAI-compatible API at `http://127.0.0.1:8080/v1` and a web chat
UI at `http://127.0.0.1:8080`.

## OpenCode as the agent harness

OpenCode talks to the local server through an OpenAI-compatible provider
named `local`. The alias in OpenCode has to match the `--alias` of the model
that is currently loaded by `start-llama.sh`. Only one model is served at a
time.

```json
{
  "providers": {
    "local": {
      "name": "Local llama.cpp",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "sk-local"
      },
      "compatibility": {
        "reasoningField": "reasoning_content",
        "maxTokensField": "max_tokens"
      },
      "models": {
        "qwen35-4b-abliterated": {
          "capabilities": {
            "tools": true,
            "reasoning": { "supported": true }
          },
          "limit": { "context": 32768, "output": 4096 }
        }
      }
    }
  }
}
```

The API key is just a dummy string; the server is listening on loopback only
and has no authentication. Do not expose port 8080 to the network.

The four local model entries each define thinking variants:

| Variant | Thinking | Budget |
|---|---|---|
| `fast` | off | — |
| `low` | on | 256 tokens (Gemma 4 / Qwen3 14B: 64) |
| `medium` | on | 768 tokens (Gemma 4 / Qwen3 14B: 128) |
| `high` | on | 2048 tokens (Gemma 4 / Qwen3 14B: 256) |

The templates do not honour `reasoning_effort`, so the budget is enforced by
llama.cpp's `reasoning_budget_tokens` plus the model-specific closing tag:
`<channel|>` for Gemma 4 and `</think` for Qwen3 14B. The `fast` variant sends
`"chat_template_kwargs": {"enable_thinking": false}`. Toggle variants with
`Ctrl+T` in the TUI or select them in `/models`; after editing
`opencode.json`, run `opencode reload` or restart the TUI.

At 1–3 tok/s, thinking is expensive. `low` can still mean a minute of silent
reasoning, which is why `fast` is the practical default. Tool calling was
tested end to end through OpenCode (a shell `echo` tool call executed
correctly).

The reasoning text arrives in `reasoning_content` and is shown because of
`compatibility.reasoningField` above. `~/.config/opencode/cli.json` enables
the thinking panel, high verbosity and token-rate display, with `Alt+T` as
the toggle.

Because the context is only 32k, automatic compaction is tuned not to fire
at the default ~16k mark:

```json
"compaction": {
  "auto": true,
  "background": false,
  "keep": { "tokens": 6000 },
  "buffer": 8000
}
```

`buffer: 8000` starts compaction around 24.7k tokens; `keep.tokens: 6000`
leaves room for the summary and the next turn. `background: false` matters
because llama-server has a single slot: a background summarisation request
would block the active session. Compaction runs on the currently loaded
model, which is intentional. It is slow on this hardware, so `/compact` is
something to trigger deliberately.

<img src="docs/img/webui.png" width="720" alt="llama.cpp built-in web chat interface">

*The built-in UI at port 8080 is a chat page with streaming and thinking
display, not an agent harness. For file and shell work, OpenCode is the
client; the built-in page only gains tools when the server is started with
`--ui-agent` or `--agent`.*

## Search and local helper tools

The local models are small and old by current standards, so the OpenCode
session gets a few tools that give it facts instead of guesses. They live in
`~/ai/tools/` and are added to `PATH` from `~/.bashrc` and `~/.bash_profile`.
`~/.config/opencode/AGENTS.md` tells the model when to use them.

| Tool | What it does |
|---|---|
| `web-search` | Queries SearXNG, with Tavily / Brave / DuckDuckGo HTML as fallbacks. Supports `--json`, `--count`, `--lang`, `--site`, `--backend`. |
| `wiki` | Wikipedia REST summary, tries the requested language then English, falls back to full-text search. No captcha, no API key. |
| `pkg-search` | Searches official Arch repositories with `pacman -Ss` and AUR with `paru -Ss --aur`. Returns votes, popularity and installed state; `--json` for the model. |
| `temp` | Reads `/sys/class/hwmon` and `nvidia-smi`. Prefers the board Super I/O `CPUTIN` over `k10temp`. Supports `--watch N` and `--json`. |

Search goes through a local SearXNG container listening on
`127.0.0.1:8888`, configured for JSON output and with the limiter disabled:

```bash
docker run -d --name searxng --restart unless-stopped \
  -p 127.0.0.1:8888:8080 \
  -v ~/ai/searxng/config:/etc/searxng/ \
  -v ~/ai/searxng/data:/var/cache/searxng/ \
  searxng/searxng:latest
```

The container config lives in `searxng/config/settings.yml` (ignored by git
because it contains a `secret_key`; copy `searxng/settings.yml.example` there
and generate your own). OpenCode also has a small plugin,
`~/.config/opencode/plugins/local-searxng.ts`, which registers SearXNG as a
native `websearch` provider so the model can call it without a shell.

At the time these notes were written the Docker service was disabled and
inactive (`systemctl is-enabled docker` → `disabled`), so SearXNG has to be
started with `systemctl enable --now docker && docker start searxng`. The CLI
falls back to the other backends, and the plugin reports a clear error when
the container is down.

For sensors, `sensors-detect --auto` found the Nuvoton NCT6776 and the module
is loaded by `lm_sensors.service`. `nvtop` and `psensor` are installed for
live monitoring; `xfce4-sensors-plugin` puts the same values in the panel.

## Things that went wrong

- Official llama.cpp binaries need AVX2; the FX-6350 does not have it.
- CUDA 13 dropped Pascal, which is the entire 1060; Vulkan was the way out.
- The machine has 12 GB of RAM, not 16 GB as previously assumed. Every model
  budget in these notes was recalculated for 11.4 GiB usable.
- `cpu-freq.service` keeps the CPU at 2 GHz after boot. This was mistaken for
  a stopped service at first; it was actively holding the clock down.
- `rebuild.sh` had `GGML_FMA=OFF` despite the CPU supporting FMA3.
- `--mlock` fails because `ulimit -l` is 8 MB. mmap is the only practical path.
- The first benchmark of the day was skewed by a browser starting at the same
  time (4.9 instead of 10.7 tok/s). Check for background work before trusting
  a number.
- The Qwen4 35B-A3B download is incomplete. `ls -l` shows an 8.7 GB file, but
  `du` shows only ~54 MB of actual blocks and a `.aria2` file sits next to it.
  The launcher skips it until the download finishes.
- The model templates ignore `reasoning_effort`; length has to be controlled
  with `reasoning_budget_tokens` and the right end tag per model family.
- SearXNG was not running during the original optimization session because
  Docker was disabled. Start Docker before relying on web search.
- Serving without an API key and with permissive CORS is acceptable only on
  `127.0.0.1`. Keep it there.

## Repository layout

```text
README.md                 this file
OPTIMIZATION.md           deep-dive notes: hardware, quant sizes, engine choice, risks
start-llama.sh            model menu, per-model profiles, server launcher
rebuild.sh                cmake build of llama.cpp for bdver2 + Vulkan
cpu-freq.sh               pkexec wrapper around cpupower frequency-set
tools/                    web-search, wiki, pkg-search, temp
searxng/config/           SearXNG config template
docs/img/                 screenshots in this README
models/                   GGUF files, ignored by git
llama.cpp/                upstream checkout + build, ignored by git
SPIRV-Headers/, deps/     build helper sources/headers, ignored by git
backups/                  local copies of configs/docs taken before edits
```

## Reproducing it elsewhere

The scripts are tied to `$HOME/ai` paths and to this hardware's profile
numbers, so treat them as a reference implementation rather than a portable
installer. The order that worked here:

1. Install Vulkan userspace and the shader compiler (`shaderc`, `vulkan-headers`,
   `vulkan-icd-loader`, the NVIDIA driver) and `cmake`, `git`.
2. Clone llama.cpp into `~/ai/llama.cpp`; install SPIRV-Headers into `~/ai/deps`
   if your distro does not ship them system-wide.
3. Run `./rebuild.sh`.
4. Download GGUF models into `~/ai/models/`; check `./start-llama.sh --list`
   that the profile matches each file.
5. Start a model and point an OpenAI-compatible client at
   `http://127.0.0.1:8080/v1`.
6. Optional: start the SearXNG container from `searxng/settings.yml.example`
   and copy the helper tools into `PATH`.

For the full measurements, quant size tables, Qwen4 shard breakdown, model
candidates and the engine comparison, continue with
[`OPTIMIZATION.md`](OPTIMIZATION.md).
