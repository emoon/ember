#!/bin/bash
# Format all Ember library source files using clang-format.
# Uses the .clang-format config in the repository root.

set -e

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"

find "$REPO_ROOT/include" "$REPO_ROOT/src" "$REPO_ROOT/tests" \
    \( -name '*.c' -o -name '*.cpp' -o -name '*.h' \) \
    -exec clang-format -i {} +

echo "Formatted $(find "$REPO_ROOT/include" "$REPO_ROOT/src" "$REPO_ROOT/tests" \( -name '*.c' -o -name '*.cpp' -o -name '*.h' \) | wc -l) files."
