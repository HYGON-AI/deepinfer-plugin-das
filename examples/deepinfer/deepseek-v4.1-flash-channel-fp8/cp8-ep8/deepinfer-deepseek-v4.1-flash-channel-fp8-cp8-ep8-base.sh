#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

example_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export HCU_ADAPTER_HOST=deepinfer
export HCU_CONFIG="${HCU_CONFIG:-$example_dir/hcu_adapter.yaml}"
exec python3 "$example_dir/generate.py" "$@"
