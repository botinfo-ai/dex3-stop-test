#!/usr/bin/env bash
# One command: ./run.sh   (needs python3 >= 3.9 and git; about 5 minutes on a laptop)
set -euo pipefail
cd "$(dirname "$0")"
MENAGERIE_COMMIT=98a70c569c4c1b6da467a20012f766ee1f8dc521
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q mujoco==3.3.7 numpy
if [ ! -d inputs/menagerie/unitree_g1 ]; then
  rm -rf inputs/menagerie && mkdir -p inputs
  git clone -q --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie inputs/menagerie
  git -C inputs/menagerie sparse-checkout set unitree_g1
  git -C inputs/menagerie checkout -q "$MENAGERIE_COMMIT"
fi
mkdir -p out/friction out/maker_torque
.venv/bin/python dex3_stop_friction.py "$PWD/inputs" "$PWD/out/friction" | tee out/friction/stdout.txt
.venv/bin/python dex3_stop_maker_torque.py "$PWD/inputs" "$PWD/out/maker_torque" | tee out/maker_torque/stdout.txt
# Two lines to paste back: does your printout match the sealed run's, row for row?
.venv/bin/python result_digest.py dex3-stop-friction out/friction/stdout.txt sealed_20261123-1854/stdout.txt
.venv/bin/python result_digest.py dex3-stop-maker-torque out/maker_torque/stdout.txt sealed_20261124-0848/stdout.txt
