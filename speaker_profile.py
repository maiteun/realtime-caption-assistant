"""Speaker-specific adaptive emphasis scoring.

This module keeps lightweight running statistics of RMS, pitch and word
duration so that the emphasis detector can adapt itself to the current
speaker without requiring labelled data.  The statistics are persisted to a
json file so that reloading the worker retains the learned profile.
"""
from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, Optional


def _sigmoid(x: float) -> float:
    x = max(min(x, 15.0), -15.0)
    return 1.0 / (1.0 + math.exp(-x))


@dataclass
class _RunningStat:
    decay: float
    mean: Optional[float] = None
    var: Optional[float] = None

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            return
        if self.mean is None:
            self.mean = value
            self.var = 1e-3
            return
        delta = value - self.mean
        self.mean += self.decay * delta
        if self.var is None:
            self.var = delta * delta
        else:
            self.var = (1.0 - self.decay) * self.var + self.decay * delta * delta
            self.var = max(self.var, 1e-6)

    def zscore(self, value: float) -> float:
        if self.mean is None or self.var is None:
            return 0.0
        std = math.sqrt(max(self.var, 1e-6))
        return (value - self.mean) / std

    def to_dict(self) -> Dict[str, float]:
        return {"mean": self.mean, "var": self.var}

    def from_dict(self, data: Dict[str, float]) -> None:
        self.mean = data.get("mean")
        self.var = data.get("var")


class SpeakerProfile:
    def __init__(
        self,
        decay: float = 0.05,
        warmup: int = 15,
        persist_path: Optional[Path] = None,
        autosave_every: int = 24,
        history_size: int = 400,
        thr_percentile: float = 0.8,
        thr_k: float = 0.75,
    ) -> None:
        self.decay = decay
        self.warmup = warmup
        self.persist_path = Path(persist_path) if persist_path else None
        self.autosave_every = autosave_every
        self.thr_percentile = max(0.0, min(thr_percentile, 0.99))
        self.thr_k = thr_k
        self._stats: Dict[str, _RunningStat] = {
            "rms": _RunningStat(decay),
            "dur": _RunningStat(decay),
            "f0": _RunningStat(decay),
            "base": _RunningStat(decay),
            "final": _RunningStat(decay),
        }
        self._history: Deque[float] = deque(maxlen=max(50, history_size))
        self._count = 0
        self._updates_since_save = 0
        self._last_save = time.time()
        if self.persist_path:
            self._load()

    # -------------------- persistence helpers --------------------
    def _load(self) -> None:
        path = self.persist_path
        if not path or not path.exists():
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return
        self._count = int(data.get("count", 0))
        stats = data.get("stats", {})
        for key, stat in self._stats.items():
            if key in stats:
                stat.from_dict(stats[key])
        hist = data.get("history", [])
        if isinstance(hist, list):
            for val in hist[-self._history.maxlen:]:
                if isinstance(val, (int, float)):
                    self._history.append(float(val))

    def _save(self) -> None:
        if not self.persist_path:
            return
        data = {
            "count": self._count,
            "stats": {k: v.to_dict() for k, v in self._stats.items()},
            "history": list(self._history),
        }
        tmp = self.persist_path.with_suffix(".tmp")
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        tmp.replace(self.persist_path)
        self._last_save = time.time()

    # -------------------- scoring --------------------
    def score(self, rms: float, f0: float, duration: float, base_score: float) -> float:
        """Return the speaker-adapted emphasis score for a single word."""
        if self._count < self.warmup:
            return base_score

        z_rms = self._stats["rms"].zscore(rms)
        z_dur = self._stats["dur"].zscore(duration)
        z_pitch = abs(self._stats["f0"].zscore(f0))
        baseline = self._stats["base"].mean or 0.0
        base_dev = max(0.0, base_score - baseline)

        combo = 1.2 * z_rms + 0.7 * z_dur + 0.5 * z_pitch + 0.6 * base_dev
        return _sigmoid(combo)

    def update(
        self,
        rms: float,
        f0: float,
        duration: float,
        base_score: float,
        final_score: float,
    ) -> None:
        """Update the running profile with the latest word statistics."""
        self._stats["rms"].update(rms)
        self._stats["dur"].update(duration)
        self._stats["f0"].update(f0)
        self._stats["base"].update(base_score)
        self._stats["final"].update(final_score)
        self._history.append(final_score)
        self._count += 1

        if not self.persist_path:
            return
        self._updates_since_save += 1
        if self._updates_since_save >= self.autosave_every:
            self._save()
            self._updates_since_save = 0

    def adaptive_threshold(self, fallback: float) -> float:
        stat = self._stats["final"]
        if self._count < self.warmup:
            return fallback
        hist = list(self._history)
        thr_candidates = []
        if hist:
            sorted_hist = sorted(hist)
            idx = int(max(0, min(len(sorted_hist) - 1,
                                 round(self.thr_percentile * (len(sorted_hist) - 1)))))
            thr_candidates.append(sorted_hist[idx])
        if stat.mean is not None and stat.var is not None:
            std = math.sqrt(max(stat.var, 1e-6))
            thr_candidates.append(stat.mean + self.thr_k * std)
        if not thr_candidates:
            return fallback
        thr = sum(thr_candidates) / len(thr_candidates)
        return float(max(0.25, min(thr, 0.95)))

    @property
    def count(self) -> int:
        return self._count
