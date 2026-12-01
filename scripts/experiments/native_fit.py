"""The shared numerical optimizer's adapter to one owned native session."""
from __future__ import annotations

from pathlib import Path
import time

from fitting import PhaseDeadline, write


class NativeFitEvaluator:
    """Reuse exact native responses and keep each circuit trial reproducible.

    Optimizer evaluations share the native runtime and ports managed by the
    owning job, which creates and releases the session.
    """

    def __init__(self, native, output: Path, *, manifest: dict, catalog: list[dict], series_l=False):
        self.native, self.output = native, Path(output)
        self.manifest, self.catalog, self.series_l = manifest, catalog, series_l
        self.deadline = None
        self.last_evaluation_dir = None
        self._cache = {}
        self._sources = {}
        self._models = {}
        self._counter = 0

    @staticmethod
    def _card_key(card):
        return tuple(sorted(card.items()))

    @staticmethod
    def _view_key(view):
        # Identity includes flags, ports, frequencies, waveform and actual rows.
        import json
        return json.dumps(view, sort_keys=True, separators=(",", ":"))

    def seed_cache(self, card, views, arrays, *, source):
        key = self._card_key(card)
        for view in views:
            if view["id"] in arrays:
                cache_key = key, self._view_key(view)
                self._cache[cache_key] = arrays[view["id"]]
                self._sources[cache_key] = str(source)

    def evaluate(self, card, views):
        self._counter += 1
        folder = self.output / "native-evaluations" / f"candidate-{self._counter:05d}"
        folder.mkdir(parents=True, exist_ok=False)
        self.last_evaluation_dir = folder
        key = self._card_key(card)
        if self.series_l:
            from case2_series import export_complete_model
            if key not in self._models:
                model_path = folder / "model.subckt.sp"
                export_complete_model(model_path, card, self.manifest, self.catalog)
                self._models[key] = model_path
            # Every raw deck includes its immutable candidate model, not the
            # final output model which another optimizer trial may replace.
            self.native.model_path = self._models[key]
        result, evidence = {}, []
        for view in views:
            cache_key = key, self._view_key(view)
            if cache_key in self._cache:
                result[view["id"]] = self._cache[cache_key]
                evidence.append({"view_id": view["id"], "cache_hit": True,
                                 "response_source": self._sources[cache_key]})
                continue
            if self.deadline is not None and time.monotonic() >= self.deadline:
                write(folder / "receipt.json", {"status": "deadline", "views": evidence})
                raise PhaseDeadline("Native evaluation deadline reached before the next view")
            before = self.native.counter
            result.update(self.native.evaluate(card, [view]))
            self._cache[cache_key] = result[view["id"]]
            self._sources[cache_key] = str(self.native.task / f"{view['family']}-{before + 1:03d}")
            evidence.append({"view_id": view["id"], "cache_hit": False,
                             "raw_dir": self._sources[cache_key]})
        write(folder / "receipt.json", {"status": "completed", "views": evidence,
                                        "model_path": str(self._models[key]) if self.series_l else None})
        return result
