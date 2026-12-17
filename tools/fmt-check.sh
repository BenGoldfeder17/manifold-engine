#!/usr/bin/env bash
# Check (or fix) the formatting of every package of the workspace, one package at a time.
#
#   tools/fmt-check.sh          exit 0 when every package is formatted, 1 when one is not
#   tools/fmt-check.sh --fix    format every package instead
#
# `cargo fmt --all` hands the root file of every test target of the workspace (about 350) to
# rustfmt on one command line. Windows limits a command line to 32,767 characters, so from a
# checkout whose path is longer than about 45 characters it fails with "The filename or extension
# is too long (os error 206)". `cargo fmt -p <package>` passes only that package's targets, which
# stays far below the limit. Needs only bash, cargo, grep and sed (Git Bash, Linux and macOS).
set -u

usage() {
  echo "usage: tools/fmt-check.sh [--fix]" >&2
}

fix=0
case "${1:-}" in
  "") ;;
  --fix) fix=1 ;;
  -h | --help)
    usage
    exit 0
    ;;
  *)
    usage
    exit 2
    ;;
esac
if [ "$#" -gt 1 ]; then
  usage
  exit 2
fi

cd "$(dirname "$0")/.." || exit 2

# `cargo metadata --no-deps` lists only the workspace's own packages (a game under games/ is a
# workspace of its own and is not in it). Each package record starts
# `{"name":"<name>","version":"<version>","id":"`, which no dependency, target or feature entry
# repeats, so grep and sed can pull the names out of the single-line JSON without a JSON tool.
metadata=$(cargo metadata --no-deps --format-version 1) || {
  echo "fmt-check: cargo metadata failed" >&2
  exit 2
}
packages=$(printf '%s' "$metadata" |
  grep -o '"name":"[^"]*","version":"[^"]*","id":"' |
  sed 's/^"name":"\([^"]*\)".*/\1/' |
  tr -d '\r')
if [ -z "$packages" ]; then
  echo "fmt-check: found no workspace packages in the output of cargo metadata" >&2
  exit 2
fi

failed=""
count=0
for package in $packages; do
  count=$((count + 1))
  if [ "$fix" -eq 1 ]; then
    echo "fmt-check: formatting $package"
    cargo fmt -p "$package" || failed="$failed $package"
  else
    echo "fmt-check: checking $package"
    cargo fmt -p "$package" -- --check || failed="$failed $package"
  fi
done

if [ -n "$failed" ]; then
  if [ "$fix" -eq 1 ]; then
    echo "fmt-check: cargo fmt failed for:$failed" >&2
  else
    echo "fmt-check: not formatted:$failed (run tools/fmt-check.sh --fix)" >&2
  fi
  exit 1
fi
if [ "$fix" -eq 1 ]; then
  echo "fmt-check: formatted $count packages"
else
  echo "fmt-check: $count packages are formatted"
fi
