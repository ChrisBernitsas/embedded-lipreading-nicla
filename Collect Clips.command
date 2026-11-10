#!/bin/zsh
cd "${0:A:h}" || exit 1
if [[ ! -x .venv/bin/python ]]; then
  echo 'First complete the README setup to create .venv.'
  read '?Press Enter to close: '
  exit 1
fi
read 'speaker?Speaker ID (letters/numbers/hyphens/underscores): '
read 'session_id?Session ID (e.g. day1): '
.venv/bin/python collect.py --speaker "$speaker" --session "$session_id" --repetitions 5
read '?Press Enter to close: '
