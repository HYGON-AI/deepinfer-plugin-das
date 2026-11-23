#!/usr/bin/env bash
set -euo pipefail

example_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "$example_dir/deepinfer-deepseek-v4.1-flash-channel-fp8-cp8-ep8-base.sh" "$@" --preset dspark
