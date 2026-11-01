import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.core.ffmpeg.validation import validate_video_output


class VideoExportTests(unittest.TestCase):
    def setUp(self):
        self.metadata = dict(width=1920, height=1080, frames=30, rate=Fraction(30),
                             time_base=Fraction(1, 1000), depth=8, hdr=False)
        self.expected = dict(width=1920, height=1080, frames=30)

    def test_sdr_export_accepts_expected_dimensions_count_depth_and_rate(self):
        validate_video_output(self.metadata, **self.expected, rate=Fraction(30))

    def test_wrong_count_dimensions_rate_depth_or_hdr_rejects_export(self):
        for field, value in (("frames", 29), ("width", 1918), ("height", 1078),
                             ("rate", Fraction(24)), ("depth", 0), ("hdr", True)):
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                validate_video_output(dict(self.metadata, **{field: value}), **self.expected, rate=Fraction(30))

    def test_vfr_does_not_require_a_constant_average_rate(self):
        validate_video_output(dict(self.metadata, rate=Fraction(271, 10)), **self.expected)

    def test_fractional_cfr_allows_container_tick_quantization(self):
        validate_video_output(dict(self.metadata, frames=10), width=1920, height=1080,
                              frames=10, rate=Fraction(30000, 1001))

    def test_single_frame_preview_does_not_have_a_measurable_cadence(self):
        validate_video_output(dict(self.metadata, frames=1, rate=Fraction(1)),
                              width=1920, height=1080, frames=1, rate=Fraction(30))

    def test_hdr_requires_ten_bit_and_preserves_known_color_tags(self):
        colors = dict(hdr=True, color_transfer="smpte2084", color_primaries="bt2020", color_space="bt2020nc")
        output = dict(self.metadata, **colors, depth=10)
        validate_video_output(output, **self.expected, minimum_depth=10, hdr_metadata=colors)
        for field, value in (("hdr", False), ("depth", 8), ("color_transfer", "arib-std-b67"),
                             ("color_primaries", "bt709"), ("color_space", "bt709")):
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                validate_video_output(dict(output, **{field: value}), **self.expected,
                                      minimum_depth=10, hdr_metadata=colors)

    def test_ten_bit_sdr_and_prores_do_not_require_hdr_signaling(self):
        validate_video_output(dict(self.metadata, depth=10), **self.expected,
                              minimum_depth=10, hdr_metadata={"hdr": False})
        with self.assertRaisesRegex(RuntimeError, "10-bit"):
            validate_video_output(self.metadata, **self.expected, minimum_depth=10)

    def test_neural_pipeline_accounting_only_allows_absent_container_count(self):
        validate_video_output(dict(self.metadata, frames=0), **self.expected, allow_missing_count=True)
        with self.assertRaises(RuntimeError):
            validate_video_output(dict(self.metadata, frames=0), **self.expected)
        with self.assertRaises(RuntimeError):
            validate_video_output(dict(self.metadata, frames=29), **self.expected, allow_missing_count=True)


if __name__ == "__main__":
    unittest.main()
