"""Standalone illustration. This module never consumes a recording or writes predictions."""

import numpy as np
import pandas as pd
from ai import LABELS, MODELS, aggregate


def examples():
    rows = {}
    for i, name in enumerate(MODELS):
        t = np.arange(29)
        scores = np.stack(
            [
                2 + np.sin(t / 4 + i),
                1.5 + 0.8 * np.cos(t / 3 + i),
                1 + 0.7 * np.sin(t / 2),
            ],
            axis=1,
        )
        if i == 2:
            scores[:, 1] += 0.9
        scores /= scores.sum(axis=1, keepdims=True)
        timeline = [v if k not in (8, 19) else None for k, v in enumerate(scores)]
        label, mean = aggregate(timeline)
        rows[name] = dict(rows=timeline, label=label, scores=mean)
    return rows


def dashboard():
    rng = np.random.default_rng(2357)
    rows = []
    for model in MODELS:
        for i in range(36):
            scores = rng.dirichlet(np.ones(3) + np.eye(3)[i % 3] * 0.9)
            rows.append(
                dict(
                    id=f"Preview {i+1}",
                    model=model,
                    version="Preview",
                    condition="minh họa",
                    experiment="Preview",
                    fold=str(i // 12 + 1),
                    source="Preview",
                    true=LABELS[i % 3],
                    pred=LABELS[scores.argmax()],
                    **dict(zip(LABELS, scores)),
                )
            )
    return pd.DataFrame(rows)
