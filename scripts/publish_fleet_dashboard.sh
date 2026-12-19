#!/usr/bin/env bash
# Publish only the allowlisted summary. The cloud host never receives the run folders.
set -euo pipefail
cd "$(dirname "$0")/.."
state=runs/fleet-dashboard
mkdir -p "$state"
exec 9>"$state/publish.lock"
flock -n 9 || exit 0
ledger=runs/nwp_sync/latest.json
if [[ ${1:-} != --force && -e $state/published && ! $ledger -nt $state/published ]]; then
    exit 0
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
touch -r "$ledger" "$tmp/published"
if [[ ${1:-} == --force ]]; then
    for task in day medium ultra; do
        .venv/bin/python -m windpower.fleet.dashboard --replay "$task" > "$tmp/$task.json"
    done
    .venv/bin/python -m windpower.fleet.dashboard_insights "$tmp" --static
fi
.venv/bin/python -m windpower.fleet.dashboard > "$tmp/data.json"
.venv/bin/python -m windpower.fleet.dashboard_insights "$tmp"
rsync -az --chmod=F644 -e 'ssh -o BatchMode=yes -o ConnectTimeout=10' "$tmp"/*.json tencent:/var/www/windpower/
mv "$tmp/published" "$state/published"
