#!/usr/bin/env sh
# Rebuild both lock files for the Linux image. The judges file is installed together with the first one.
set -eu
compile="uv pip compile pyproject.toml --extra ui -p 3.11 --python-platform linux --no-header --no-annotate -q"
$compile --upgrade -o requirements.lock
$compile --upgrade --extra judges -c requirements.lock -o requirements-judges.lock
