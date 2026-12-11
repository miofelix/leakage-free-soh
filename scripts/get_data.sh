#!/usr/bin/env bash
# Fetch the pre-processed XJTU battery features released with PINN4SOH
# (Wang et al., "Physics-informed neural network for lithium-ion battery degradation stable
#  modeling and prognosis", Nat. Commun. 15:4332, 2024) -- the data source used by the reproduced paper.
# Usage: bash scripts/get_data.sh          (set https_proxy if a proxy is needed)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMMIT=cc3cc5053caf38f04e0665f7f88cb109144d035e   # PINN4SOH commit used for this reproduction
mkdir -p "$ROOT/external"
if [ ! -d "$ROOT/external/PINN4SOH/.git" ]; then
  git clone https://github.com/wang-fujin/PINN4SOH.git "$ROOT/external/PINN4SOH"
fi
HEAD=$(git -C "$ROOT/external/PINN4SOH" rev-parse HEAD)
if [ "$HEAD" != "$COMMIT" ]; then
  git -C "$ROOT/external/PINN4SOH" fetch --unshallow 2>/dev/null || true
  git -C "$ROOT/external/PINN4SOH" checkout -q "$COMMIT"
fi
mkdir -p "$ROOT/data/XJTU"
cp "$ROOT/external/PINN4SOH/data/XJTU data/"*.csv "$ROOT/data/XJTU/"
( cd "$ROOT/data/XJTU" && sha256sum -c "$ROOT/data/XJTU.sha256" --quiet ) && echo "XJTU data OK: $(ls "$ROOT/data/XJTU" | wc -l) files"
