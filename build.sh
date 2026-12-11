#!/bin/sh
# Bundle the module into one executable (dist/main) and the archive the
# registry takes (dist/archive.tar.gz). Run ./setup.sh first.
cd `dirname $0`

VENV_NAME="venv"
PYTHON="$VENV_NAME/bin/python"

if ! $PYTHON -m pip install pyinstaller -Uqq; then
    exit 1
fi

$PYTHON -m PyInstaller --onefile --paths src --collect-all viam --collect-all mujoco --collect-all robot_descriptions \
    --collect-submodules rover --hidden-import="googleapiclient" \
    --add-data "assets:assets" --add-data "src/rover/robots:rover/robots" src/main.py

tar -czvf dist/archive.tar.gz meta.json ./dist/main
