import importlib.util
from pathlib import Path
import unittest


path = Path(__file__).parents[1] / "scripts" / "measure_performance.py"
spec = importlib.util.spec_from_file_location("measure_performance", path)
measure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(measure)


class TokenCountValidation(unittest.TestCase):
    def test_complete_fixed_workload(self):
        measure.validate_token_counts(
            [{"input_tokens": 256, "output_tokens": 128}] * 32, [256] * 32, 128
        )

    def test_missing_and_extra_results_are_rejected(self):
        for count in (31, 33):
            with (
                self.subTest(count=count),
                self.assertRaisesRegex(ValueError, "result count"),
            ):
                measure.validate_token_counts(
                    [{"input_tokens": 256, "output_tokens": 128}] * count,
                    [256] * 32,
                    128,
                )

    def test_wrong_input_output_and_missing_usage_are_rejected(self):
        for inputs, outputs in ((2048, 128), (256, 127), (0, 128), (None, 128)):
            with (
                self.subTest(inputs=inputs, outputs=outputs),
                self.assertRaisesRegex(ValueError, "token counts"),
            ):
                measure.validate_token_counts(
                    [{"input_tokens": inputs, "output_tokens": outputs}], [256], 128
                )


if __name__ == "__main__":
    unittest.main()
