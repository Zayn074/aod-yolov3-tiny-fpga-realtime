#!/usr/bin/env bash
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export LD_LIBRARY_PATH="${SCRIPT_DIR}/..:${SCRIPT_DIR}:${LD_LIBRARY_PATH}"

cd "${SCRIPT_DIR}"
exec ./aod_yolo_fb_cam --profile "$@"
