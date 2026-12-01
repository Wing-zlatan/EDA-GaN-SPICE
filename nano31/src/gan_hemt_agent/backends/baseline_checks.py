from copy import deepcopy
from typing import Any

Identity = tuple[str, str, str]
Records = list[dict[str, Any]]


class BaselineChecks:
    def __init__(self):
        self._samples: dict[Identity, dict[str, Records]] = {}

    def clear(self):
        self._samples.clear()

    def clear_profile(self, profile: str):
        for identity in list(self._samples):
            if identity[0] == profile:
                self.discard(identity)

    def discard(self, identity: Identity):
        self._samples.pop(identity, None)

    def get(self, identity: Identity, purpose: str | None) -> Records | None:
        samples = self._samples.get(identity)
        if samples is None or purpose not in samples:
            return None
        return deepcopy(samples[purpose])

    def record(self, identity: Identity, purpose: str | None, records: Records):
        if purpose == "baseline":
            # 已有成对响应必须一起保留；不同阶段会重新计算各自的残差及噪声。
            if identity not in self._samples:
                self._samples[identity] = {purpose: deepcopy(records)}
        elif purpose == "repeatability":
            if identity not in self._samples:
                raise ValueError("Repeatability calibration requires a successful baseline")
            self._samples[identity][purpose] = deepcopy(records)
