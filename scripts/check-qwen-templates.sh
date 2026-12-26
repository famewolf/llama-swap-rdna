#!/bin/sh
# Check the shipped Qwen chat templates against their live Hugging Face heads.
#
# The Dockerfile ADDs both templates from floating HF URLs, so a rebuild
# always ships the latest upstream -- this script is the drift alarm between
# rebuilds: it compares template_version + sha256 against templates.lock.
#
# Usage:
#   scripts/check-qwen-templates.sh           # exit 0 current, 1 update available, 2 error
#   scripts/check-qwen-templates.sh --update  # rewrite templates.lock from live heads
#
# URLs default to the Dockerfile ARGs; override with QWEN_TEMPLATE_URL /
# QWEN_SHARP_TEMPLATE_URL (same variables the build accepts).
set -u
cd "$(dirname "$0")/.." || exit 2
LOCK="templates.lock"
# Upstream split the repo into qwen3/ and qwen4/ subdirs (Dec 2026); the
# shipped qwen-fixed template is the qwen3 (qwen3.8) line.
FIXED_URL="${QWEN_TEMPLATE_URL:-https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates/resolve/main/qwen3/chat_template.jinja}"
SHARP_URL="${QWEN_SHARP_TEMPLATE_URL:-https://huggingface.co/peculiar-ragdoll/Qwen-Sharp-Chat-Templates/resolve/main/chat_template.jinja}"
UPDATE=0
[ "${1:-}" = "--update" ] && UPDATE=1
tmp=$(mktemp -d) || exit 2
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

version_of() { sed -n 's/.*template_version = "\([^"]*\)".*/\1/p' "$1" | head -1; }
sha_of() { sha256sum "$1" | cut -d' ' -f1; }

fetch_one() { # $1=name $2=url ; sets VER SHA
  curl -fsSL --max-time 60 -o "$tmp/$1" "$2" || return 1
  VER=$(version_of "$tmp/$1")
  SHA=$(sha_of "$tmp/$1")
  [ -n "$VER" ] && [ -n "$SHA" ]
}

drift=0
err=0
for spec in "qwen-fixed.jinja $FIXED_URL" "qwen-sharp.jinja $SHARP_URL"; do
  name=${spec%% *}
  url=${spec#* }
  if ! fetch_one "$name" "$url"; then
    echo "ERROR fetching $name from $url"
    err=1
    continue
  fi
  if [ "$name" = "qwen-sharp.jinja" ] && ! grep -q 'Answer directly, after thinking' "$tmp/$name"; then
    echo "ERROR $name: terseness block missing (upstream restructure?)"
    err=1
  fi
  locked=$(awk -v n="$name" '$1 == n {print $2" "$3}' "$LOCK" 2>/dev/null)
  lver=${locked%% *}
  lsha=${locked#* }
  if [ "$UPDATE" = 1 ]; then
    echo "$name $VER $SHA" >> "$tmp/new.lock"
    echo "$name: locked $lver -> $VER (updated)"
  elif [ "$VER" = "$lver" ] && [ "$SHA" = "$lsha" ]; then
    echo "$name: OK $VER sha256=${SHA%????????????????????????????????????????}"
  else
    echo "$name: UPDATE AVAILABLE lock=$lver live=$VER sha256=${SHA%????????????????????????????????????????}"
    drift=1
  fi
done
[ "$err" = 1 ] && exit 2
if [ "$UPDATE" = 1 ]; then
  {
    echo "# Qwen chat templates shipped in /etc/llama-swap/templates/ (Dockerfile ADD)."
    echo "# Format: <file> <template_version> <sha256>. scripts/check-qwen-templates.sh"
    echo "# compares live Hugging Face heads against this lock (--update rewrites it)."
    cat "$tmp/new.lock"
  } > "$LOCK"
  echo "templates.lock rewritten -- commit it, then rebuild to ship the new templates."
  exit 0
fi
exit "$drift"
