#!/usr/bin/env bash
set -e
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# choose proper requirements file
if [[ "$OSTYPE" == "darwin"* ]]; then
  # macOS
  if [[ $(uname -m) == "arm64" ]]; then
    pip install -r requirements-macos.txt
  else
    pip install -r requirements.txt
  fi
else
  # linux/windows
  pip install -r requirements.txt
fi

python -m streamlit run app.py
