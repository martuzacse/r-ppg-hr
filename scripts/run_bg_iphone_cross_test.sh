#!/usr/bin/env bash
# Local fallback: run submit_bg_iphone_cross_test.sh for SLURM parallel preprocess.
set -eo pipefail
exec "$(dirname "$0")/submit_bg_iphone_cross_test.sh" "$@"
