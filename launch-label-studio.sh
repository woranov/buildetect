#!/bin/bash

if [[ "$*" == *"--postgres"* ]]; then
    EXPERIMENTAL_FEATURES=1 uv run --isolated --with label-studio --env-file=.env label-studio start -db postgresql
else
    EXPERIMENTAL_FEATURES=1 DJANGO_DB=sqlite uv run --isolated --with label-studio --env-file=.env label-studio start
fi