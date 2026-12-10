#!/bin/sh
# Some harnesses export a bundled libstdc++ that breaks the node process pyright runs on.
set -e
unset LD_LIBRARY_PATH
uv run --locked pyright
uv run --locked pytest
