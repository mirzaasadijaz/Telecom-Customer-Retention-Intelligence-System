"""Every dashboard page renders, and uploads are locked by default."""

import pytest
from streamlit.testing.v1 import AppTest

from churn.config import ROOT

APP = str(ROOT / "app.py")
PAGES = ["overview", "analysis", "performance", "single_customer", "batch"]


def open_page(name: str) -> AppTest:
    """Run app.py with only the wanted page registered, so it becomes the active one."""
    script = f"""
import runpy
from unittest.mock import patch
import streamlit as st

navigation = st.navigation

def only_wanted(pages, **kwargs):
    wanted = [p for p in pages if (p.url_path or "overview") == {name!r}]
    assert wanted, "unknown page"
    return navigation(wanted, **kwargs)

with patch.object(st, "navigation", only_wanted):
    runpy.run_path({APP!r}, run_name="__main__")
"""
    return AppTest.from_string(script, default_timeout=60).run()


@pytest.fixture(autouse=True)
def no_upload_override(monkeypatch):
    monkeypatch.delenv("CHURN_ALLOW_UPLOADS", raising=False)


@pytest.mark.parametrize("name", PAGES)
def test_page_renders(name):
    page = open_page(name)
    assert not page.exception
    assert page.title


def test_sidebar_threshold_changes_what_is_flagged():
    page = open_page("batch")

    def flagged() -> int:
        value = next(metric.value for metric in page.metric if metric.label == "Flagged")
        return int(value.replace(",", ""))

    before = flagged()
    page.sidebar.slider(key="threshold").set_value(0.8).run()
    assert flagged() < before
    page.sidebar.button[0].click().run()
    assert flagged() == before


def test_uploads_are_locked_without_a_password():
    page = open_page("batch")
    page.button_group[0].set_value("Upload a CSV").run()
    assert not page.exception
    assert any("locked" in message.value for message in page.info)
    assert not page.get("file_uploader")


def test_uploads_open_when_allowed(monkeypatch):
    monkeypatch.setenv("CHURN_ALLOW_UPLOADS", "1")
    page = open_page("batch")
    page.button_group[0].set_value("Upload a CSV").run()
    assert not page.exception
    assert page.get("file_uploader")


def test_add_ons_are_off_without_internet():
    page = open_page("single_customer")
    page.selectbox[2].set_value("No").run()
    assert not page.exception
    assert next(t for t in page.toggle if t.label == "Online security").disabled
