#!/bin/bash

if [[ "$*" == *"--postgres"* ]]; then
    uv run --isolated --with label-studio --env-file=.env label-studio start --init -db postgresql
else
    DJANGO_DB=sqlite uv run --isolated --with label-studio --env-file=.env label-studio start
fi