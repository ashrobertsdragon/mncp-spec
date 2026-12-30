#!/bin/sh
set -eu

REPO_URL="${LLAMA_CPP_REPO:-https://github.com/ggml-org/llama.cpp.git}"
PIN_SHA="${LLAMA_CPP_COMMIT:-cbaade73f34790b5c1df0127cb878bc1bc81e974}"
DEST_DIR="${1:-external/llama.cpp}"

if [ -d "${DEST_DIR}/.git" ]; then
    CUR_SHA="$(git -C "${DEST_DIR}" rev-parse HEAD)"
    if [ "${CUR_SHA}" = "${PIN_SHA}" ]; then
        echo "llama.cpp already at pinned SHA ${PIN_SHA}"
        exit 0
    fi
fi

rm -rf "${DEST_DIR}"
mkdir -p "${DEST_DIR}"
git -C "${DEST_DIR}" init -q
git -C "${DEST_DIR}" remote add origin "${REPO_URL}"
git -C "${DEST_DIR}" fetch --depth 1 origin "${PIN_SHA}"
git -C "${DEST_DIR}" checkout --detach -q FETCH_HEAD
ACTUAL_SHA="$(git -C "${DEST_DIR}" rev-parse HEAD)"
if [ "${ACTUAL_SHA}" != "${PIN_SHA}" ]; then
    echo "SHA mismatch: expected ${PIN_SHA}, got ${ACTUAL_SHA}" >&2
    exit 1
fi
echo "Fetched llama.cpp at ${ACTUAL_SHA} into ${DEST_DIR}"
