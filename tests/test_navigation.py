"""Changing page must remove the old page at once, and pages must not repeat controls."""

from streamlit.testing.v1 import AppTest


def app():
    return AppTest.from_file("scripts/app.py", default_timeout=60).run()


def labels(a):
    return [b.label for b in a.main.button]


def drawn(node):
    """Titles of a rendered tree, whichever slot they are in."""
    return [t.value for t in node.title]


def test_slot_blanks_the_other_views_before_content(monkeypatch):
    import streamlit as st
    from plots import slot

    calls = []
    monkeypatch.setattr(st, "container", lambda: calls.append("active") or "active")
    monkeypatch.setattr(st, "empty", lambda: calls.append("empty") or "empty")
    assert slot(2, 4) == "active"
    assert calls == ["empty", "empty", "active", "empty"]


def test_pages_use_different_places():
    """
    Streamlit merges messages for one place that are still queued, so a page sharing a place with
    the previous one would keep the old elements on screen until the script ends.
    """
    a, places = app(), set()
    for page in range(6):
        a.button(key=f"nav{page}").click().run()
        assert not a.exception
        blocks = {
            i
            for i, child in a.main.children.items()
            if getattr(child, "children", None)
        }
        assert len(blocks) == 1 and len(drawn(a.main)) == 1
        places |= blocks
    assert len(places) == 6


def test_dsp_shows_an_action_only_when_it_applies():
    a = app()
    a.button(key="nav1").click().run()
    assert not {"Xóa nhiễu", "Đặt lại", "So sánh A/B"} & set(labels(a))
    a.selectbox[0].select("50 Hz")
    next(b for b in a.button if b.label == "Áp dụng").click().run()
    assert {"Xóa nhiễu", "Đặt lại"} <= set(labels(a))
    next(b for b in a.button if b.label == "Đặt lại").click().run()
    assert a.session_state.applied is None
    assert not {"Xóa nhiễu", "Đặt lại"} & set(labels(a))


def test_overview_does_not_repeat_the_sidebar():
    a = app()
    pages = {b.label for b in a.sidebar.button if (b.key or "").startswith("nav")}
    assert len(pages) == 6 and not pages & set(labels(a))
