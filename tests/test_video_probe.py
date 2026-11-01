import sys
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.core.ffmpeg import probe
from src.core.jobs import Cancelled, JobController
from src.frame_interpolation.scheduler import choose_interpolation_plan


def video_data(**fields):
    stream = dict(width=64, height=32, avg_frame_rate="30/1", r_frame_rate="30/1",
                  time_base="1/1000", nb_frames="8", nb_read_frames="8", pix_fmt="yuv420p")
    stream.update(fields)
    return {"streams": [stream], "format": {"duration": "0.266667"}}


class VideoProbeTests(unittest.TestCase):
    def inspect(self, timestamps, **fields):
        packets = [{"pts": str(value)} for value in timestamps]
        with patch.object(probe, "_run_json", side_effect=[video_data(**fields), {"packets": packets}]) as run:
            result = probe.probe_video("source.mp4", count_mode="metadata", inspect_timestamps=True)
        return result, run

    def test_public_default_counts_exact_frames_without_sampling(self):
        with patch.object(probe, "_run_json", return_value=video_data()) as run:
            result = probe.probe_video("source.mp4")
        self.assertEqual(run.call_count, 1)
        self.assertIn("-count_frames", run.call_args.args[0])
        self.assertEqual(result["frame_count_source"], "decoded")
        self.assertTrue(result["cfr"])
        self.assertEqual((result["pixel_format"], result["depth"]), ("yuv420p", 8))

    def test_hidden_vfr_prevents_native_grid_even_when_header_rates_match(self):
        result, run = self.inspect([0, 33, 67, 133, 167])
        self.assertFalse(result["cfr"])
        plan = choose_interpolation_plan(result["rate"], Fraction(90), "Auto", 4, cfr=result["cfr"])
        self.assertEqual(plan.path, "Cascade")
        command = run.call_args_list[1].args[0]
        self.assertIn("%+#128", command)
        self.assertIn("packet=pts", command)
        self.assertNotIn("-count_frames", command)

    def test_b_frame_reordering_and_one_tick_quantization_remain_cfr(self):
        result, _ = self.inspect([67, 0, 133, 33, 100])
        self.assertTrue(result["cfr"])

    def test_short_duplicate_or_missing_packet_pts_are_conservative(self):
        for timestamps in ([], [0], [0, 33], [0, 33, 33], [0, "N/A", 67]):
            with self.subTest(timestamps=timestamps):
                self.assertFalse(self.inspect(timestamps)[0]["cfr"])
        with patch.object(probe, "_run_json", side_effect=[video_data(), {"packets": [{"pts": 0}, {}, {"pts": 67}]}]):
            self.assertFalse(probe.probe_video("source", count_mode="metadata", inspect_timestamps=True)["cfr"])

    def test_missing_or_invalid_rate_and_time_base_do_not_establish_cfr(self):
        for fields in ({"avg_frame_rate": None}, {"r_frame_rate": "0/0"},
                       {"time_base": None}, {"avg_frame_rate": "bad"},
                       {"time_base": "-1/1000"}):
            with self.subTest(fields=fields), patch.object(probe, "_run_json", return_value=video_data(**fields)) as run:
                result = probe.probe_video("source", count_mode="metadata", inspect_timestamps=True)
                self.assertFalse(result["cfr"])
                self.assertEqual(run.call_count, 1)
                self.assertGreater(result["rate"], 0)
                self.assertGreater(result["time_base"], 0)

    def test_declared_vfr_needs_no_extra_sampling(self):
        with patch.object(probe, "_run_json", return_value=video_data(avg_frame_rate="24/1")) as run:
            result = probe.probe_video("source", count_mode="metadata", inspect_timestamps=True)
        self.assertFalse(result["cfr"])
        self.assertEqual(run.call_count, 1)

    def test_depth_uses_pixel_format_then_raw_sample_fallback(self):
        for fields, depth in (({"pix_fmt": "p010le"}, 10),
                              ({"pix_fmt": "unrecognized", "bits_per_raw_sample": "12"}, 12),
                              ({"pix_fmt": None, "bits_per_raw_sample": "N/A"}, 8)):
            with self.subTest(fields=fields), patch.object(probe, "_run_json", return_value=video_data(**fields)):
                self.assertEqual(probe.probe_video("source")["depth"], depth)

    def test_sampling_passes_controller_and_propagates_cancellation(self):
        controller = JobController()
        with patch.object(probe, "_run_json", side_effect=[video_data(), Cancelled("stopped")]) as run:
            with self.assertRaises(Cancelled):
                probe.probe_video("source", count_mode="metadata", inspect_timestamps=True, controller=controller)
        self.assertIs(run.call_args.kwargs["controller"], controller)

    def test_strict_count_never_substitutes_declared_frames(self):
        with patch.object(probe, "_run_json", return_value=video_data(nb_read_frames="N/A")):
            with self.assertRaisesRegex(ValueError, "exact frame count"):
                probe.probe_video("source", strict_decode=True)


if __name__ == "__main__":
    unittest.main()
