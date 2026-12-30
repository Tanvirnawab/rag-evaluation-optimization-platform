#!/usr/bin/env sh
# Rebuild both lock files for the Linux image. The image installs them together, so the full set is
# resolved first and the core set must follow its versions.
set -eu
compile="uv pip compile pyproject.toml --extra ui -p 3.11 --python-platform linux --no-header --no-annotate -q"
rm -f requirements.lock requirements-judges.lock
$compile --extra judges -o requirements-judges.lock
$compile -c requirements-judges.lock -o requirements.lock
