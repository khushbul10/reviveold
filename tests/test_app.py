"""Smoke test: the Streamlit app script runs and restores a demo photo."""

import os

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


def test_app_runs_and_restores_demo():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    demo = next(b for b in at.button if "Colour demo" in b.label)
    demo.click().run()
    restore = next(b for b in at.button if "Restore Photograph" in b.label)
    restore.click().run()
    assert not at.exception
    assert any("Processed in" in c.value for c in at.caption)
