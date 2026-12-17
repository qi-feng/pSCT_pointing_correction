#!/bin/bash
# Double-click in Finder to run the pSCT pointing calibration with config.yaml.
# Uses $PYTHON if set, otherwise the first python3 on the PATH.
cd "$(dirname "$0")" || exit 1
PY="${PYTHON:-python3}"
"$PY" run_calibration.py "$@"
status=$?
echo
if [ $status -eq 0 ]; then
    echo "Finished. Results are in the 'output' folder."
    open output 2>/dev/null
else
    echo "Calibration failed (exit code $status); see the messages above."
fi
read -r -p "Press Return to close this window. "
