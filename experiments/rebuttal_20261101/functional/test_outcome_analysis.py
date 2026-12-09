"""Tests of the statistics and output relations on hand-written results; no downloaded or generated code runs."""
import unittest
from evaluate_outputs import paired_summary, percentile

class OutcomeTests(unittest.TestCase):
    def record(self, a, b, same=False, truncated=False):
        return {"paths": {"pf_one_chunk": {"passed": a, "candidate_sha256": "a", "status":"pass" if a else "fail"},
                          "tx_b1": {"passed": b, "candidate_sha256": "a" if same else "b", "status":"truncated" if truncated else "pass" if b else "fail"}}}

    def test_pair_counts(self):
        rows=[self.record(True,True),self.record(True,False),self.record(False,True),self.record(False,False)]
        result=paired_summary(rows,"tx_b1")
        self.assertEqual(result["new_failures"],1)
        self.assertEqual(result["new_successes"],1)
        self.assertEqual(result["paired_pass_difference_pp"],0)
        self.assertEqual(result["exact_mcnemar_p"],1)
        self.assertEqual(sum(result["output_function_cross_table"]["different_output"].values()),4)

    def test_equal_code_conflicting_tests_rejected(self):
        with self.assertRaises(RuntimeError):
            paired_summary([self.record(True,False,same=True)],"tx_b1")

    def test_truncation_separated(self):
        result=paired_summary([self.record(True,False,same=True,truncated=True)],"tx_b1")
        self.assertEqual(result["output_function_cross_table"]["identical_code_different_termination"]["pf_pass_candidate_fail"],1)

    def test_percentile(self):
        self.assertEqual(percentile([3,1,2],.5),2)

if __name__=="__main__":
    unittest.main()
