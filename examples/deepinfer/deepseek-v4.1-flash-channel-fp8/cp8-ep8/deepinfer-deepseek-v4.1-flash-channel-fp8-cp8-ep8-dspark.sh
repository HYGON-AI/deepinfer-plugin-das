#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

example_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "$example_dir/deepinfer-deepseek-v4.1-flash-channel-fp8-cp8-ep8-base.sh" "$@" --preset dspark
