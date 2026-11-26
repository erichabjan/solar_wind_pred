#!/usr/bin/env bash
set -euo pipefail

exec python3 /app/upload_forecast.py "${1:?usage: upload.sh <file>}"
