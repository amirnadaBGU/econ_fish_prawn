#!/usr/bin/env bash
# Short way to run the experiment on the Raspberry Pi, from anywhere:
#   bash exp.sh feeder-test --auger 3
#   bash exp.sh detect --prawns 3
#   bash exp.sh trial --prawns 3
#   bash exp.sh stop
# Uses the .venv made by install.sh in the repository root.
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
if [ ! -x "$ROOT/.venv/bin/python" ]; then
    echo "Please run install.sh in $ROOT first:  bash $ROOT/install.sh"
    exit 1
fi
exec "$ROOT/.venv/bin/python" "$HERE/feeding_experiment.py" "$@"
