import unittest

from mri_exp.experiment_3e import oracle_prompt


class OracleLocatorTests(unittest.TestCase):
    def test_locator_contains_only_finding_and_location(self):
        prompt = oracle_prompt("focal lesion", "left frontal lobe", 90)
        self.assertIn('"finding":"focal lesion"', prompt)
        self.assertIn('"location":"left frontal lobe"', prompt)
        self.assertNotIn('"change":', prompt.split("Oracle baseline locator:", 1)[1])
        self.assertNotIn("current report", prompt.lower())

    def test_change_is_not_injected_by_locator_builder(self):
        prompt = oracle_prompt("cyst", "left temporal lobe", 120)
        self.assertNotIn("stable", prompt.lower().split("oracle baseline locator:", 1)[1])


if __name__ == "__main__":
    unittest.main()
