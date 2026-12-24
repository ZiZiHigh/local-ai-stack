#!/usr/bin/env bash
# Nastaví frekvenci CPU (FX-6350): 1400/2000/2500/3100/3600/3900 MHz.
# Vyžaduje root přes pkexec. Bez argumentu nastaví bezpečných 3100 MHz.
# Trvalé: uprav /etc/systemd/system/cpu-freq.service (2000MHz -> 3100MHz).
set -euo pipefail
FREQ="${1:-3100}"
exec pkexec /usr/bin/cpupower frequency-set -f "${FREQ}MHz"
