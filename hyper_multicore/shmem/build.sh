#!/usr/bin/env bash
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
exec bash "$(dirname "$0")/../../products/shmem/build.sh" "$@"
