#!/bin/bash
# Asks for each API key with hidden input. Saves it to .env (git-ignored)
# and to a Modal secret of the same name. Press Enter to skip a key.
# Nothing you type is printed.
set -u
cd "$(dirname "$0")/.."
touch .env && chmod 600 .env

KEYS="HF_TOKEN OPENAI_API_KEY BFL_API_KEY"

for name in $KEYS; do
  printf "%s (Enter to skip): " "$name"
  IFS= read -rs value
  echo
  [ -z "$value" ] && { echo "  skipped"; continue; }
  grep -v "^${name}=" .env > .env.tmp 2>/dev/null; mv .env.tmp .env; chmod 600 .env
  printf '%s=%s\n' "$name" "$value" >> .env
  secret=$(echo "$name" | tr 'A-Z_' 'a-z-')
  if .venv/bin/python -m modal secret create "$secret" "$name=$value" --force >/dev/null 2>&1; then
    echo "  saved to .env and Modal secret '$secret'"
  else
    echo "  saved to .env (Modal secret failed)"
  fi
  unset value
done
git check-ignore -q .env && echo ".env is git-ignored: OK" || echo "WARNING: .env is NOT ignored"
