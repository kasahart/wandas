#!/usr/bin/env bash
# Report one finished workflow run as an issue: open or comment on failure, close on success.
# Usage: GITHUB_REPOSITORY=owner/repo report_scheduled_run.sh RUN_ID   (needs gh and GH_TOKEN)
set -euo pipefail

repo="${GITHUB_REPOSITORY:?}"
run_id="${1:?run id}"
if [[ ! "$run_id" =~ ^[0-9]+$ ]]; then
  echo "Run id is not a number: $run_id" >&2
  exit 1
fi

IFS=$'\t' read -r status conclusion workflow url < <(
  gh api "repos/$repo/actions/runs/$run_id" --jq '[.status, .conclusion // "none", .name, .html_url] | @tsv'
)
if [[ "$status" != completed ]]; then
  echo "Run $run_id has not finished: $status" >&2
  exit 1
fi

title="Scheduled run failed: $workflow"
issue="$(
  gh api --paginate "repos/$repo/issues?state=open&creator=github-actions%5Bbot%5D&per_page=100" \
    --jq '.[] | [.number, .title] | @tsv' |
    awk -F '\t' -v title="$title" '$2 == title && !found { print $1; found = 1 }'
)"

if [[ "$conclusion" == success ]]; then
  if [[ -n "$issue" ]]; then
    gh api "repos/$repo/issues/$issue/comments" -f body="Green again: $url" --silent
    gh api -X PATCH "repos/$repo/issues/$issue" -f state=closed -f state_reason=completed --silent
    echo "Closed #$issue"
  else
    echo "Success, and no open issue"
  fi
  exit 0
fi

jobs="$(
  gh api --paginate "repos/$repo/actions/runs/$run_id/jobs?per_page=100" \
    --jq '.jobs[] | select(.conclusion != "success" and .conclusion != "skipped") | "- \(.name): \(.conclusion)"'
)"
body="$(printf '%s ended with `%s`: %s\n\n%s' "$workflow" "$conclusion" "$url" "${jobs:-No job reported a failure.}")"
if [[ -n "$issue" ]]; then
  gh api "repos/$repo/issues/$issue/comments" -f body="$body" --silent
  echo "Commented on #$issue"
else
  body+=$'\n\nEach further failure adds a comment, and the next green run closes this issue.'
  number="$(gh api "repos/$repo/issues" -f title="$title" -f body="$body" --jq .number)"
  echo "Opened #$number"
fi
