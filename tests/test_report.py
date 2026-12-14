"""Tests of verdict thresholds and the experiment table builders."""

import pytest

from src import report


def test_verdict_thresholds():
    assert report.verdict(1.05, 1.0) == "reproduced"
    assert report.verdict(1.3, 1.0) == "partially reproduced"
    assert report.verdict(1.6, 1.0) == "not reproduced"
    assert report.verdict(-1.0, 1.0) == "not reproduced"
    assert report.verdict(1.15, 1.0, se=0.1) == "reproduced"
