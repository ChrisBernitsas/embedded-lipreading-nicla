#!/bin/zsh
cd "${0:A:h}" || exit 1
if [[ ! -x .venv/bin/python ]]; then
  echo "Complete the README setup first."
  exit 1
fi
echo "Experimental laptop demo. Accuracy is currently low. Q quits."
.venv/bin/python predict.py --model "experiments/rich-laptop-20261120/selected"
read "?Press Enter to close: "
