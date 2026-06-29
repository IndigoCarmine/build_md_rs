#!/bin/bash

if [ -f "output.gro" ]; then
    echo "output.gro already exists. This calculation is finished."
    . copy.sh
    exit 0
fi

if ls ./*.pdb >/dev/null 2>&1; then
    echo "this calculation has problems and this is already calculated."
    exit 1
fi
bash grommp.sh
bash mdrun.sh
. copy.sh
