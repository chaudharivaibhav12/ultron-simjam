#!/bin/sh
# Bundle the module into one executable (dist/main) and the archive the
# registry takes (dist/archive.tar.gz). Run ./setup.sh first.
cd `dirname $0`

VENV_NAME="venv"
PYTHON="$VENV_NAME/bin/python"

if ! $PYTHON -m pip install pyinstaller -Uqq; then
    exit 1
fi

# Bundle the robot models and textures, so the machine downloads nothing
PYTHONPATH=src $PYTHON -m rover.sim.fetch_assets || exit 1

$PYTHON -m PyInstaller --onefile --paths src --collect-all viam --collect-all mujoco --collect-all OpenGL \
    --collect-submodules rover --hidden-import="googleapiclient" \
    --add-data "assets:assets" --add-data "src/rover/robots:rover/robots" \
    --add-data "src/rover/perception/config.yaml:rover/perception" src/main.py || exit 1

tar -czvf dist/archive.tar.gz meta.json ./dist/main
