#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
QUALITY_REPORT=${QUALITY_REPORT:-"$ROOT/benchmarks/quality-report.json"}

"$ROOT/scripts/build-noqeri.sh" "${NOQERI_COMPILER:-$(command -v noqeri || true)}"

python3 - "$QUALITY_REPORT" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
if not path.exists():
    raise SystemExit(
        "release blocked: model-quality report is missing. "
        "Run benchmarks/qualify_conversion.py on a labeled evaluation set first."
    )
report = json.loads(path.read_text(encoding="utf-8"))
if report.get("schema") != "sthen-quality-v1":
    raise SystemExit("release blocked: unsupported or missing Sthen quality-report schema")
if report.get("status") != "pass":
    raise SystemExit("release blocked: model-quality qualification did not pass")
metrics = report.get("metrics") or {}
required = ("accuracy_drop", "top1_agreement", "mean_cosine", "normalized_rmse")
missing = [k for k in required if k not in metrics]
if missing:
    raise SystemExit(f"release blocked: quality report missing metrics: {', '.join(missing)}")
print("Sthen release qualification passed: native tests + model-quality report.")
PY
