#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/bin:/bin"
exec /usr/bin/blender --background --factory-startup "$@"
