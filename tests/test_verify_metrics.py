"""The public verifier must reject incomplete evidence, not certify fewer rows."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class EvidenceTests(unittest.TestCase):
    def test_incomplete_or_inconsistent_evidence_preserves_previous_export(self):
        source = ROOT / "results/canonical_hybrid/hybrid_metrics.json"
        for case in ("policy", "group", "routing", "value"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                metrics = json.loads(source.read_text(encoding="utf-8"))
                best = metrics["hybrid_results"]["best_margin"]
                if case == "policy":
                    del metrics["hybrid_results"]["best_margin"]
                elif case == "group":
                    del best["groups"]["2"]
                elif case == "routing":
                    metrics["routing_stats"]["best_margin"]["n_total"] -= 1
                else:
                    best["avg"] += 1
                changed = Path(tmp) / "hybrid.json"
                changed.write_text(json.dumps(metrics), encoding="utf-8")
                output = Path(tmp) / "previous.csv"
                output.write_bytes(b"previous export")
                result = subprocess.run(
                    [sys.executable, "scripts/verify_metrics.py", "--hybrid-json",
                     str(changed), "--out-csv", str(output)],
                    cwd=ROOT, capture_output=True, text=True, timeout=60,
                )
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("FAILED", result.stderr)
                self.assertIn("best_margin", result.stderr)
                self.assertEqual(output.read_bytes(), b"previous export")
