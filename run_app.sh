#!/bin/sh
# Start the app locally on http://127.0.0.1:18780 (only this computer can open it). Extra options are passed on.
cd "$(dirname "$0")" || exit 1
exec .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 18780 "$@"
