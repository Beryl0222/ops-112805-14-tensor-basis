"""保存在交换资料中的输入关系。"""

import json
from pathlib import Path
import unittest

import numpy as np


SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cases.json"


class ExchangeTest(unittest.TestCase):
    def test_sample_contract(self):
        d = json.loads(SAMPLE.read_text(encoding="utf-8"))
        self.assertNotEqual(d["bases"]["L1"]["grid"], d["bases"]["L2"]["grid"])
        self.assertEqual(d["contributions"][0]["base_id"], d["contributions"][1]["base_id"])
        self.assertEqual(d["contributions"][2]["holes"], [[2,3]])
        for axis in [*d["bases"].values(),d["longitude"]]:
            a = np.asarray(axis["columns"])
            np.testing.assert_allclose(a.T @ np.diag(axis["weights"]) @ a, np.eye(a.shape[1]), atol=1e-12)
        a,b = d["branch_sources"]["sum"],d["branch_sources"]["adjusted"]
        self.assertEqual(a["river"], -b["river"])
        self.assertGreater(a["field"] + b["field"], a["field"])
        self.assertNotEqual(d["site_queries"]["full"], d["site_queries"]["limited"])
        for name, axis in d["bases"].items():
            self.assertTrue(all(-1 <= x <= 1 for x in axis["query_coords"]))
            line = np.polynomial.polynomial.polyfit(axis["grid"], np.array(axis["columns"])[:, 1], 1)
            np.testing.assert_allclose(np.polynomial.polynomial.polyval(axis["query_coords"], line),
                                       np.array(axis["query_rows"])[:, 1], atol=1e-12)
        for request in d["requests"]:
            self.assertTrue(set(request["branches"]) <= set(d["branch_sources"]))
            self.assertIn(request["sites"], d["site_queries"])
        common, absent = d["requests"][-2:]
        self.assertEqual(common["branches"], absent["branches"])
        self.assertFalse(absent["common_samples"])
        record = d["common_samples"][common["common_samples"][0]]
        patch = next(source for source in d["contributions"] if source["id"] == record["source"])
        self.assertNotEqual(patch["base_id"], record["base_id"])
        axis = d["bases"][record["base_id"]]
        for x, y in record["holes"]:
            self.assertIsNone(record["grid_values"][x][y])
            site = [axis["query_coords"].index(axis["grid"][x]),
                    d["longitude"]["query_coords"].index(d["longitude"]["grid"][y])]
            self.assertIn(site, d["site_queries"][common["sites"]])
