#!/usr/bin/env bash
# Run the Azure deployment from one place.
#
#   scripts/azure.sh status           what is running now, and which image
#   scripts/azure.sh up               start everything: database, bank, agent
#   scripts/azure.sh down             stop everything; nothing is deleted
#   scripts/azure.sh deploy           build main, push it, release the agent
#   scripts/azure.sh deploy bank      the same for the bank
#
# "down" stops compute only. The data, secrets, identities and public URL all stay, so "up"
# brings back the same site. This script has no command that deletes anything.
set -euo pipefail

RG="${RG:-rg-disputes}"
ACR="${ACR:-acrdisputes0fb49e}"
API="2026-01-01"                 # Container Apps REST version: start/stop go through az rest
WAIT_TRIES="${WAIT_TRIES:-60}"   # 60 tries, 5 seconds apart: 5 minutes
WAIT_SECONDS="${WAIT_SECONDS:-5}"

say()  { printf '%s\n' "$*"; }
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# wait_for "<what>" <command...>: retry until the command succeeds
wait_for() {
  local what="$1" i; shift
  for ((i = 0; i < WAIT_TRIES; i++)); do
    if "$@"; then return 0; fi
    sleep "$WAIT_SECONDS"
  done
  say "Timed out waiting for: $what" >&2
  return 1
}

app()       { az containerapp show -g "$RG" -n "$1" --query "$2" -o tsv; }
app_state() { app "$1" properties.runningStatus; }
app_is()    { [ "$(app_state "$1")" = "$2" ]; }
db_name()   { az postgres flexible-server list -g "$RG" --query "[0].name" -o tsv; }
db_state()  { az postgres flexible-server show -g "$RG" -n "$DB" --query state -o tsv; }
db_is()     { [ "$(db_state)" = "$1" ]; }
healthy()   { curl -fsS -m 10 "$URL/health" >/dev/null 2>&1; }
released()  { [ "$(app "$1" properties.latestRevisionName)" = "$(app "$1" properties.latestReadyRevisionName)" ]; }

switch_app() {   # switch_app <name> <start|stop> <state to wait for>
  if app_is "$1" "$3"; then say "$1: already $3"; return; fi
  say "$1: $2"
  az rest --method POST --url "$(app "$1" id)/$2?api-version=$API" --output none
  wait_for "$1 to be $3" app_is "$1" "$3" || fail "$1 did not reach $3"
}

status() {
  say "database  $(db_state)"
  say "bank      $(app_state bank)  $(app bank 'properties.template.containers[0].image')"
  say "agent     $(app_state agent)  $(app agent 'properties.template.containers[0].image')"
  say "url       $URL"
}

up() {
  # Database first: the agent opens its connections at startup
  if db_is Ready; then
    say "database: already Ready"
  else
    say "database: start (takes a few minutes)"
    az postgres flexible-server start -g "$RG" -n "$DB" --output none
    wait_for "the database to be Ready" db_is Ready || fail "the database did not start"
  fi
  switch_app bank start Running
  switch_app agent start Running
  wait_for "$URL/health" healthy || fail "the agent is running but /health does not answer"
  say "Live: $URL"
}

down() {
  # The reverse order: nothing loses its database while it is still working
  switch_app agent stop Stopped
  switch_app bank stop Stopped
  if db_is Stopped; then
    say "database: already Stopped"
  else
    say "database: stop"
    az postgres flexible-server stop -g "$RG" -n "$DB" --output none
    wait_for "the database to be Stopped" db_is Stopped || fail "the database did not stop"
  fi
  say "Stopped. Azure restarts a stopped database after 7 days: run 'down' again if you're still away."
}

deploy() {
  local target="$1" file=Dockerfile image before
  case "$target" in
    agent) ;;
    bank)  file=bank/Dockerfile ;;
    *)     fail "deploy what? 'agent' or 'bank'" ;;
  esac
  cd "$(git rev-parse --show-toplevel)"

  # The tag is the commit, so the files being built have to be that commit
  [ "$(git branch --show-current)" = main ] || fail "switch to main first"
  [ -z "$(git status --porcelain)" ] || fail "commit or remove your local changes first (git status)"
  if [ "$target" = agent ] && [ ! -f rules_index.json ]; then
    fail "rules_index.json is missing: run python ingestion/ingest.py"
  fi
  app_is "$target" Running || fail "$target is not running: run 'up' first"

  image="$ACR.azurecr.io/$target:$(git rev-parse --short HEAD)"
  before="$(app "$target" 'properties.template.containers[0].image')"

  az acr login --name "$ACR"
  docker buildx build --platform linux/amd64 -f "$file" -t "$image" --push .
  az containerapp update -g "$RG" -n "$target" --image "$image" --output none

  # The old version keeps answering until the new one is ready, so /health alone proves nothing
  if ! wait_for "the new $target to be ready" released "$target" || ! wait_for "$URL/health" healthy; then
    say "To go back: az containerapp update -g $RG -n $target --image $before" >&2
    fail "the new version is not healthy"
  fi
  say "Released  $image"
  say "Previous  $before"
  say "Live      $URL"
}

usage() { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; }

command="${1:-}"
case "$command" in
  status|up|down|deploy) ;;
  *) usage; exit 2 ;;
esac

az account show --output none 2>/dev/null || fail "not signed in: run az login"
DB="$(db_name)"
[ -n "$DB" ] || fail "no Postgres server found in $RG"
URL="https://$(app agent properties.configuration.ingress.fqdn)"

if [ "$command" = deploy ]; then deploy "${2:-agent}"; else "$command"; fi