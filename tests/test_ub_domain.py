import json
import math
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/experiments"), str(ROOT / "shared"),
               str(ROOT / "src"), str(ROOT / "nano31/src")]

from gan_agent.service import catalog, validate_card


class UbHardDomain(unittest.TestCase):
    def test_default_cards_and_closed_domain_endpoints_are_accepted(self):
        for case in ("case1", "case2"):
            manifest = json.loads((ROOT / "inputs" / case / "manifest.json").read_text(encoding="utf-8"))
            card = json.loads((ROOT / "inputs" / case / "pool/default.json").read_text(encoding="utf-8"))["parameters"]
            definitions = catalog(manifest)
            validate_card(card, definitions)
            for value in (0.0, 5e-16, 1e-15):
                with self.subTest(case=case, value=value):
                    validate_card({**card, "UB": value}, definitions)

    def test_values_outside_the_domain_are_rejected(self):
        manifest = json.loads((ROOT / "inputs/case1/manifest.json").read_text(encoding="utf-8"))
        card = json.loads((ROOT / "inputs/case1/pool/default.json").read_text(encoding="utf-8"))["parameters"]
        definitions = catalog(manifest)
        for value in (-1e-30, math.nextafter(1e-15, math.inf), 1.0985758728739063e-14, 50.0):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "UB violates model"):
                validate_card({**card, "UB": value}, definitions)


if __name__ == "__main__":
    unittest.main()
