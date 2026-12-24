#!/usr/bin/env bash
# llama-server – launcher s TUI výběrem modelu
# Nastaveno pro AMD FX-6350 (bez AVX2) + GTX 1060 3GB (Vulkan)
#
# Použití:
#   ~/ai/start-llama.sh                    # interaktivní menu (šipky + Enter)
#   ~/ai/start-llama.sh --list             # vypíše modely a jejich profily
#   ~/ai/start-llama.sh --dry-run          # jen vypíše příkaz, nespustí server
#   MODEL=~/ai/models/x.gguf ~/ai/start-llama.sh   # přímý start bez menu
#   ~/ai/start-llama.sh --model ~/ai/models/x.gguf # totéž
#
# Volitelné přepsání: MODEL= CTX= NGL= ALIAS= KV= UB= THREADS= PORT= HOST=
set -uo pipefail

LLAMA_BIN="$HOME/ai/llama.cpp/build/bin/llama-server"
MODELS_DIR="${MODELS_DIR:-$HOME/ai/models}"
LAST_FILE="${XDG_CACHE_HOME:-$HOME/.cache}/llama-last-model"

# ---------- barvy ----------
if [[ -t 1 ]]; then
  BOLD=$(tput bold 2>/dev/null || true)
  DIM=$(tput dim 2>/dev/null || true)
  REV=$(tput rev 2>/dev/null || true)
  GRN=$(tput setaf 2 2>/dev/null || true)
  CYN=$(tput setaf 6 2>/dev/null || true)
  YEL=$(tput setaf 3 2>/dev/null || true)
  RST=$(tput sgr0 2>/dev/null || true)
  trap 'tput cnorm 2>/dev/null || true' EXIT
else
  BOLD=""; DIM=""; REV=""; GRN=""; CYN=""; YEL=""; RST=""
fi

usage() {
  cat <<EOF
llama-server launcher

  $(basename "$0")                     interaktivní výběr modelu (↑/↓, Enter)
  $(basename "$0") --list              seznam modelů a profilů
  $(basename "$0") --dry-run           vypsat příkaz bez spuštění
  $(basename "$0") --model PATH        spustit konkrétní .gguf
  $(basename "$0") -m PATH             totéž

Proměnné prostředí: MODEL CTX NGL ALIAS KV UB BATCH THREADS PORT HOST
Příklady:
  MODEL=~/ai/models/qwen.gguf CTX=16384 NGL=8 $(basename "$0")
  KV=q8_0 $(basename "$0") --model ~/ai/models/gemma.gguf
EOF
}

die() { printf '%sChyba:%s %s\n' "$YEL" "$RST" "$*" >&2; exit 1; }

# ---------- profily modelů ----------
# Nastaví P_LABEL, P_CTX, P_NGL, P_ALIAS, P_NOTE podle názvu souboru.
profile_for() {
  local base; base=$(basename "$1")
  P_UB=512; P_BATCH=2048; P_NCMOE=""; P_LORA=""; P_EXTRA=()
  case "$base" in
    *Qwen4-35B-A3B*)
      P_LABEL="Qwen4 35B A3B Uncensored"
      P_CTX=8192; P_NGL=0; P_ALIAS="qwen4-35b-a3b-uncensored"
      P_NOTE="AD-IQ2_XXS · PLE lazy z SSD · 8k · CPU (GPU test: NGL=20 NCMOE=41)"
      P_UB=64; P_BATCH=256
      P_LORA="$(dirname "$1")/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"
      P_EXTRA=(--load-mode mmap --lazy-mode on --no-warmup)
      ;;
    *Qwen3.8-9B*|*qwen3.8-9b*)
      P_LABEL="Qwen3.8 9B Distill"
      P_CTX=32768; P_NGL=14; P_ALIAS="qwen38-9b-distill"
      P_NOTE="Q4_K_M · 32k · 14 GPU vrstev · nový silný 9B"
      ;;
    *Qwen3-30B-A3B*)
      P_LABEL="Qwen3 30B A3B MoE"
      P_CTX=8192; P_NGL=99; P_ALIAS="qwen3-30b-a3b"
      P_NOTE="MoE 3B aktivní · experti na CPU · 8k · ~ experiment"
      P_NCMOE=48; P_UB=128; P_BATCH=512
      ;;
    *mlabonne_Qwen3-14B*|*Qwen3-14B*|*qwen3-14b*)
      P_LABEL="Qwen3 14B Abliterated"
      P_CTX=32768; P_NGL=9; P_ALIAS="qwen3-14b-abliterated"
      P_NOTE="IQ4_XS · 32k · 9 GPU vrstev · tool calling · 14B"
      ;;
    *gemma-4-12b-heretic*)
      P_LABEL="Gemma 4 12B Heretic"
      P_CTX=32768; P_NGL=12; P_ALIAS="gemma4-12b-heretic"
      P_NOTE="Q4_K_M · 32k · 12 GPU vrstev · silnější, pomalejší"
      ;;
    *Qwen3.5-2B*)
      P_LABEL="Qwen3.5 2B"
      P_CTX=32768; P_NGL=99; P_ALIAS="qwen35-2b"
      P_NOTE="Q4_K_M · 32k · plně ve VRAM · nejrychlejší"
      ;;
    *Qwen3.5-4B*)
      P_LABEL="Qwen3.5 4B Abliterated"
      P_CTX=32768; P_NGL=28; P_ALIAS="qwen35-4b-abliterated"
      P_NOTE="Q4_K_M · 32k · 28 GPU vrstev · ~12 tok/s · uncensored"
      ;;
    *DeepSeek-V4-Pro-Qwen3.5-9B*)
      P_LABEL="DeepSeek V4 Pro Qwen3.5 9B"
      P_CTX=32768; P_NGL=14; P_ALIAS="deepseek-v4-pro-qwen35-9b"
      P_NOTE="Q4_K_M · 32k · 14 GPU vrstev · nejrychlejší"
      ;;
    *Qwen3.5-9B*)
      P_LABEL="Qwen3.5 9B"
      P_CTX=32768; P_NGL=14; P_ALIAS="qwen35-9b"
      P_NOTE="Q4_K_M · 32k · 14 GPU vrstev · 9B"
      ;;
    *)
      P_LABEL="$(basename "$1" .gguf)"
      P_CTX=16384; P_NGL=9
      P_ALIAS="$(basename "$1" .gguf | tr '[:upper:]' '[:lower:]' \
                | tr -cs 'a-z0-9' '-' | sed 's/^-//; s/-$//')"
      P_NOTE="neznámý model · výchozí 16k / 9 vrstev"
      ;;
  esac
}

size_h() { stat -c %s "$1" 2>/dev/null | awk '{printf "%.1f", $1/1e9}' | tr '.' ','; }
cpu_ghz() { awk '{printf "%.1f", $1/1000000}' /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null; }

# ---------- argumenty ----------
CUSTOM_MODEL=""; DRY_RUN=0; LIST_ONLY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model|-m)
      [[ $# -ge 2 ]] || die "chybí cesta za $1"
      CUSTOM_MODEL="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --list) LIST_ONLY=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) break ;;   # ostatní předat llama-serveru
  esac
done
LLAMA_EXTRA=("$@")

# ---------- seznam modelů ----------
declare -a MODELS=()
while IFS= read -r line; do
  [[ -n "$line" && ! -f "$line.aria2" ]] && MODELS+=("$line")
done < <(find "$MODELS_DIR" -maxdepth 2 -type f -name '*.gguf' \
           ! -name '*-0000[2-9]-of-*.gguf' -printf '%T@\t%p\n' 2>/dev/null \
         | sort -rn | cut -f2-)
(( ${#MODELS[@]} > 0 )) || die "v $MODELS_DIR nejsou žádné .gguf soubory"

if (( LIST_ONLY )); then
  printf '%sModely v %s:%s\n\n' "$BOLD" "$MODELS_DIR" "$RST"
  for i in "${!MODELS[@]}"; do
    p="${MODELS[$i]}"; profile_for "$p"
    printf '%s%d) %s%s  (%s GB)\n' "$BOLD" "$((i+1))" "$P_LABEL" "$RST" "$(size_h "$p")"
    printf '   %s\n' "$p"
    printf '   %sctx %s · ngl %s · kv %s · alias %s%s\n\n' "$DIM" "$P_CTX" "$P_NGL" "${KV:-q4_0}" "$P_ALIAS" "$RST"
  done
  exit 0
fi

# ---------- kontrola portu (před menu) ----------
if (( ! DRY_RUN )) && ss -ltn "sport = :${PORT:-8080}" 2>/dev/null | grep -q LISTEN; then
  printf '%sPort %s je už obsazený – server pravděpodobně běží.%s\n' "$YEL" "${PORT:-8080}" "$RST"
  printf 'Pro přepnutí modelu: %spkill -x llama-server%s a spusť znovu.\n' "$BOLD" "$RST"
  exit 0
fi

# ---------- interaktivní menu ----------
read_key() {
  local c rest
  KEY=""
  IFS= read -rsn1 c || { KEY=quit; return 0; }
  case "$c" in
    $'\x1b')
      rest=""
      IFS= read -rsn2 -t 0.05 rest || true
      case "$rest" in
        '[A') KEY=up ;;
        '[B') KEY=down ;;
        '[C') KEY=right ;;
        '[D') KEY=left ;;
        *)    KEY=esc ;;
      esac ;;
    '') KEY=enter ;;
    k|K) KEY=up ;;
    j|J) KEY=down ;;
    q|Q) KEY=quit ;;
    o|O) KEY=other ;;
    [1-9]) KEY="num:$c" ;;
    *) KEY="$c" ;;
  esac
}

draw_menu() {
  local i p freq
  tput clear
  printf '%s' "$BOLD"
  printf '  ╭──────────────────────────────────────────────────────────────╮\n'
  printf '  │  llama.cpp  ·  výběr modelu                                  │\n'
  printf '  ╰──────────────────────────────────────────────────────────────╯%s\n' "$RST"
  printf '  %s↑/↓  výběr    Enter  spustit    o  jiný .gguf    q  konec%s\n\n' "$DIM" "$RST"
  for i in "${!MODELS[@]}"; do
    p="${MODELS[$i]}"; profile_for "$p"
    if (( i == SEL )); then
      printf '  %s▸ %d  %-46s %6s GB%s\n' "$REV" "$((i+1))" "$P_LABEL" "$(size_h "$p")" "$RST"
      printf '  %s      %s%s\n' "$DIM" "$P_NOTE" "$RST"
    else
      printf '    %d  %-46s %6s GB\n' "$((i+1))" "$P_LABEL" "$(size_h "$p")"
      printf '  %s      %s%s\n' "$DIM" "$P_NOTE" "$RST"
    fi
  done
  freq=$(cpu_ghz)
  printf '\n  %sCPU %s GHz · %s%s\n' "$DIM" "${freq:-?}" "$MODELS_DIR" "$RST"
}

MODEL="${CUSTOM_MODEL:-${MODEL:-}}"
if [[ -z "$MODEL" ]]; then
  if [[ -t 0 && -t 1 ]]; then
    SEL=0
    if [[ -f "$LAST_FILE" ]]; then
      last=$(<"$LAST_FILE") || last=""
      for i in "${!MODELS[@]}"; do
        [[ "${MODELS[$i]}" == "$last" ]] && SEL=$i && break
      done
    fi
    tput civis 2>/dev/null || true
    while :; do
      draw_menu
      read_key
      case "$KEY" in
        up)   (( SEL > 0 )) && SEL=$((SEL-1)) ;;
        down) (( SEL < ${#MODELS[@]}-1 )) && SEL=$((SEL+1)) ;;
        num:*)
          idx=$(( ${KEY#num:} - 1 ))
          if (( idx >= 0 && idx < ${#MODELS[@]} )); then SEL=$idx; break; fi ;;
        enter) break ;;
        quit|esc) tput cnorm 2>/dev/null || true; tput clear; exit 0 ;;
        other)
          tput cnorm 2>/dev/null || true
          tput clear
          printf '  Cesta k .gguf (Enter = zpět): '
          IFS= read -r cpath || cpath=""
          if [[ -n "$cpath" && -f "$cpath" ]]; then
            MODELS+=("$cpath"); SEL=$(( ${#MODELS[@]} - 1 ))
          else
            [[ -n "$cpath" ]] && printf '\n  %sSoubor nenalezen: %s%s\n  Enter pro pokračování…' "$YEL" "$cpath" "$RST" && read -rsn1 || true
          fi
          tput civis 2>/dev/null || true
          ;;
      esac
    done
    tput cnorm 2>/dev/null || true
    MODEL="${MODELS[$SEL]}"
  else
    MODEL="${MODELS[0]}"
    printf '%s(neinteraktivní režim – beru první model: %s)%s\n' "$DIM" "$(basename "$MODEL")" "$RST" >&2
  fi
fi

[[ -f "$MODEL" ]] || die "model neexistuje: $MODEL"
profile_for "$MODEL"

# ---------- parametry (env má přednost) ----------
CTX="${CTX:-$P_CTX}"
NGL="${NGL:-$P_NGL}"
ALIAS="${ALIAS:-$P_ALIAS}"
UB="${UB:-$P_UB}"
BATCH="${BATCH:-$P_BATCH}"
NCMOE="${NCMOE:-$P_NCMOE}"
THREADS="${THREADS:-6}"
PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"
KV="${KV:-q4_0}"

# ---------- příkaz ----------
CMD=("$LLAMA_BIN"
  --model "$MODEL" --alias "$ALIAS"
  --ctx-size "$CTX" --n-gpu-layers "$NGL"
  --batch-size "$BATCH" --ubatch-size "$UB"
  --threads "$THREADS" --threads-batch "$THREADS"
  --flash-attn on --cache-type-k "$KV" --cache-type-v "$KV"
  --parallel 1 --jinja --reasoning-format deepseek
  --host "$HOST" --port "$PORT"
  "${P_EXTRA[@]}")
[[ -n "$NCMOE" ]] && CMD+=(--n-cpu-moe "$NCMOE")
[[ -n "$P_LORA" && -f "$P_LORA" ]] && CMD+=(--lora "$P_LORA")
CMD+=("${LLAMA_EXTRA[@]}")

if (( DRY_RUN )); then
  printf '%s' "$BOLD"; printf '%q ' "${CMD[@]}"; printf '%s\n' "$RST"
  exit 0
fi

# zapamatuj volbu pro příště
mkdir -p "$(dirname "$LAST_FILE")" 2>/dev/null || true
printf '%s' "$MODEL" > "$LAST_FILE" 2>/dev/null || true

# ---------- souhrn ----------
printf '%s╭──────────────────────────────────────────────────────────────╮%s\n' "$CYN" "$RST"
printf '%s│%s  %s%-60s%s%s│%s\n' "$CYN" "$RST" "$BOLD" "$P_LABEL" "$RST" "$CYN" "$RST"
printf '%s╰──────────────────────────────────────────────────────────────╯%s\n' "$CYN" "$RST"
printf '  model    %s (%s GB)\n' "$(basename "$MODEL")" "$(size_h "$MODEL")"
printf '  kontext  %s · GPU vrstvy %s · KV %s · vlákna %s\n' "$CTX" "$NGL" "$KV" "$THREADS"
printf '  CPU      %s GHz\n' "$(cpu_ghz)"
printf '  URL      %shttp://%s:%s%s   (API /v1)\n' "$GRN" "$HOST" "$PORT" "$RST"
printf '  konec    %sCtrl+C%s\n\n' "$BOLD" "$RST"

exec "${CMD[@]}"
