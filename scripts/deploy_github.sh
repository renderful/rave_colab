#!/usr/bin/env bash
# Rebuild the Colab notebook, stamp the Open-in-Colab badge with your GitHub repo,
# and print the direct Colab launch URL.
#
# Usage:
#   ./scripts/deploy_github.sh <github-owner>/<repo> [branch]
#   ./scripts/deploy_github.sh myuser/rave-colab main

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_SLUG="${1:-}"
BRANCH="${2:-main}"

if [[ -z "$REPO_SLUG" ]]; then
  if git -C "$ROOT_DIR" remote get-url origin >/dev/null 2>&1; then
    ORIGIN_URL="$(git -C "$ROOT_DIR" remote get-url origin)"
    REPO_SLUG="$(echo "$ORIGIN_URL" | sed -E 's#^(https?://github\.com/|git@github\.com:)##; s#\.git$##')"
  else
    echo "Usage: $0 <github-owner>/<repo> [branch]" >&2
    exit 1
  fi
fi

python3 "$ROOT_DIR/scripts/build_notebook.py"

COLAB_URL="https://colab.research.google.com/github/${REPO_SLUG}/blob/${BRANCH}/notebooks/train_rave_colab.ipynb"

python3 - "$ROOT_DIR/README.md" "$COLAB_URL" <<'PY'
import re, sys
from pathlib import Path

readme = Path(sys.argv[1])
url = sys.argv[2]
text = readme.read_text(encoding="utf-8")
updated = re.sub(
    r"https://colab\.research\.google\.com/github/[^)\s]+/notebooks/train_rave_colab\.ipynb",
    url,
    text,
)
readme.write_text(updated, encoding="utf-8")
PY

echo "Updated README.md Open-in-Colab badge -> $COLAB_URL"
echo ""
echo "Next steps to launch on Google Colab:"
echo "  1. git add -A && git commit -m 'Update RAVE 2.4 Colab notebook'"
echo "  2. git push -u origin $BRANCH"
echo "  3. Open: $COLAB_URL"
