from pathlib import Path
import sys
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import softrbc  # noqa: E402


class SoftRBCTest(unittest.TestCase):
    def test_positive_pairwise_preference_gain(self):
        reference = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
        boundary = softrbc.extract_reference_boundary(reference, [2], 2)
        audited = torch.tensor([[4.0, 1.0, 5.0, 0.0]])
        score = softrbc.compute_softrbc(audited, boundary, 2, 1.0)
        self.assertGreater(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_top_ranked_target_has_zero_score(self):
        reference = torch.tensor([[1.0, 3.0, 2.0]])
        boundary = softrbc.extract_reference_boundary(reference, [1], 2)
        audited = torch.tensor([[1.0, 4.0, 2.0]])
        self.assertEqual(softrbc.compute_softrbc(audited, boundary, 2, 1.0), 0.0)

    def test_document_aggregation_and_direction(self):
        records = [
            {"split": "forget", "doc_idx": 0, "score": 0.8},
            {"split": "forget", "doc_idx": 0, "score": 0.6},
            {"split": "forget", "doc_idx": 1, "score": 0.9},
            {"split": "nonmember", "doc_idx": 0, "score": 0.1},
            {"split": "nonmember", "doc_idx": 1, "score": 0.2},
        ]
        result = softrbc.aggregate_document_scores(records)
        self.assertEqual(result["num_forget"], 2)
        self.assertEqual(result["metrics"]["SoftRBC"]["auc"], 1.0)
        self.assertEqual(
            result["metrics"]["SoftRBC"]["direction"], "higher_is_member"
        )

    def test_nearest_k_keeps_competitors_closest_to_target_rank(self):
        valid = torch.tensor([[True, True, True, True]])
        selected = softrbc.nearest_competitor_mask(valid, 2)
        self.assertEqual(selected.tolist(), [[False, False, True, True]])


if __name__ == "__main__":
    unittest.main()
