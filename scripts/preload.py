"""Import the slow libraries in the background, so the first map and the first prediction do not wait."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from importlib import import_module
from threading import Event

import streamlit as st

DELAY = 2  # seconds; imports slow down whatever runs beside them, so the first page goes first
MODULES = {
    "maps": ["mne.channels", "mne.viz", "topography"],
    "ai": [
        "torch",
        "joblib",
        "sklearn.linear_model",
        "sklearn.svm",
        "sklearn.ensemble",
        "src.features",
        "src.multiscale_features",
        "src.inference",
    ],
}


class Preload:
    def __init__(self):
        self.now = Event()
        pool = ThreadPoolExecutor(1, "preload")
        self.jobs = {k: pool.submit(self.load, v) for k, v in MODULES.items()}

    def load(self, modules):
        self.now.wait(DELAY)
        for name in modules:
            with suppress(Exception):  # the page that needs the library reports it
                module = import_module(name)
                if hasattr(module, "prepare"):
                    module.prepare()

    def ready(self, kind):
        """Finish now. Two threads must not import the same packages in a different order."""
        self.now.set()
        self.jobs[kind].result()


@st.cache_resource(show_spinner=False)
def preload():
    return Preload()
