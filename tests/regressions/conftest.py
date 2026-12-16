#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Run regression cases against this checkout, using disposable data and no model downloads."""

import os
import sys
from pathlib import Path

import pytest

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / "src"), str(root / "benchmarks")]


@pytest.fixture(autouse=True)
def _offline_checks(monkeypatch, tmp_path):
    for key in os.environ.copy():
        if key.startswith("LVM_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.chdir(tmp_path)
