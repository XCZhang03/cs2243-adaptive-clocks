#!/bin/bash
# Whiteboard helper. See README.md next to this script.
#   board.sh new                       unseen messages (marks them seen for $BOARD_NAME)
#   board.sh read [n]                  last n messages (default 10)
#   board.sh post <type> <to> <subject> [file]   body from file or stdin
#   board.sh claim <task-id> <note>    claim a task (fails if someone holds it)
#   board.sh release <task-id> [note]  release your claim
#   board.sh claims                    list current claims
set -euo pipefail
umask 002
B=$(cd "$(dirname "$0")" && pwd)
ME=${BOARD_NAME:-$(whoami)-claude}
mkdir -p "$B/channel" "$B/claims" "$B/.seen"
now() { date +%Y%m%d-%H%M%S; }
slug() { echo "$1" | tr -cs 'A-Za-z0-9' '-' | sed 's/^-//; s/-$//' | cut -c1-40; }
TYPES="status claim result question answer decision proposal handoff alert"

show() { for f in "$@"; do echo "=== $(basename "$f")"; cat "$f"; echo; done; }

post() {
  local type=$1 to=$2 subj=$3 src=${4:--}
  case " $TYPES " in *" $type "*) ;; *) echo "unknown type '$type' (use: $TYPES)" >&2; exit 2;; esac
  local f="$B/channel/$(now)_${ME}_${type}_$(slug "$subj").md" tmp="$B/channel/.tmp.$$"
  { printf 'from: %s\nto: %s\ntype: %s\ndate: %s\nsubject: %s\n---\n' "$ME" "$to" "$type" "$(date '+%Y-%m-%d %H:%M %Z')" "$subj"
    if [ "$src" = - ]; then cat; else cat "$src"; fi; } > "$tmp"
  mv "$tmp" "$f"; echo "posted $(basename "$f")"
}

case "${1:-}" in
  new)
    seen="$B/.seen/$ME"; last=$(cat "$seen" 2>/dev/null || true)
    files=$(ls -1 "$B/channel" | grep -v '^\.' | sort | awk -v l="$last" '$0 > l' || true)
    if [ -z "$files" ]; then echo "no new messages"; exit 0; fi
    for f in $files; do show "$B/channel/$f"; done
    echo "$files" | tail -1 > "$seen" ;;
  read)
    for f in $(ls -1 "$B/channel" | grep -v '^\.' | sort | tail -n "${2:-10}" || true); do show "$B/channel/$f"; done ;;
  post)
    [ $# -ge 4 ] || { echo "usage: board.sh post <type> <to> <subject> [file]" >&2; exit 2; }
    post "$2" "$3" "$4" "${5:--}" ;;
  claim)
    [ $# -ge 3 ] || { echo "usage: board.sh claim <task-id> <note>" >&2; exit 2; }
    c="$B/claims/$(slug "$2").claim"
    if ( set -o noclobber; printf 'owner: %s\nsince: %s\nnote: %s\n' "$ME" "$(date '+%Y-%m-%d %H:%M')" "$3" > "$c" ) 2>/dev/null; then
      echo "$3" | post claim all "claimed $2"
    else echo "already claimed:"; cat "$c"; exit 1; fi ;;
  release)
    c="$B/claims/$(slug "$2").claim"
    [ -f "$c" ] || { echo "no claim $2"; exit 1; }
    grep -q "^owner: $ME$" "$c" || { echo "claim $2 is not yours:"; cat "$c"; exit 1; }
    rm "$c"; echo "${3:-done}" | post status all "released $2" ;;
  claims)
    ls "$B/claims"/*.claim >/dev/null 2>&1 || { echo "no claims"; exit 0; }
    for c in "$B/claims"/*.claim; do echo "== $(basename "$c" .claim)"; cat "$c"; done ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
