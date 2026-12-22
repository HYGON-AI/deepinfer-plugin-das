#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Inspect a Channel-INT4 checkpoint without loading the full model."""

import argparse
import json

from hcu_quant_plugin.channel_int4_config import load_hf_model_config
from hcu_quant_plugin.int4_checkpoint import coverage_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', required=True)
    args = parser.parse_args()
    cfg = load_hf_model_config(f'{args.model_path}/config.json')
    print(json.dumps(coverage_report(args.model_path, cfg.gpt), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
