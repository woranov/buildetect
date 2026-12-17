#!/bin/bash

(
    if [[ "$*" == *"--postgres"* ]]; then
        export DJANGO_DB=postgresql
    else
        export DJANGO_DB=sqlite
    fi

    # Label Studio 1.23.2 uses a Sentry option removed in Sentry SDK 3.
    EXPERIMENTAL_FEATURES=1 uv run --isolated \
        --with 'label-studio==1.23.2' --with 'sentry-sdk<3' \
        --env-file=.env label-studio start
)
