#!/usr/bin/env bash
# Regenerate the H20 (Holmes 2020) golden values in this directory.
#
# Downloads the pinned upstream trajectory-likelihood sources, compiles the
# oracle driver against them, and writes moments_golden.csv and
# chopzone_golden.csv next to this script.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UPSTREAM_COMMIT="ec1528ed1f4b4e98924c9283dd9a10da90a2978d"
UPSTREAM_URL="https://github.com/ihh/trajectory-likelihood/archive/${UPSTREAM_COMMIT}.tar.gz"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/h20-golden.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

curl -fsSL "$UPSTREAM_URL" -o "$TMP/upstream.tar.gz"
tar -xzf "$TMP/upstream.tar.gz" -C "$TMP"
SRC="$TMP/trajectory-likelihood-${UPSTREAM_COMMIT}"

CXX="${CXX:-g++}"
"$CXX" -std=c++11 -O3 -I"$SRC" \
  "$DIR/h20_oracle.cc" \
  "$SRC/moments.cpp" "$SRC/rk4.cpp" "$SRC/mid.cpp" \
  "$SRC/trajec.cpp" "$SRC/util.cpp" \
  -o "$TMP/h20_oracle"

"$TMP/h20_oracle" moments < "$DIR/h20_cases_moments.txt" > "$DIR/moments_golden.csv"
"$TMP/h20_oracle" chop    < "$DIR/h20_cases_chop.txt"    > "$DIR/chopzone_golden.csv"

echo "wrote $DIR/moments_golden.csv and $DIR/chopzone_golden.csv"
