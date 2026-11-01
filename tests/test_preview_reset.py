import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gradio as gr
from src.core import batch_ui
from src.neural_rendering.image import ui as image_ui
from src.neural_rendering.video import ui as video_ui
from src.settings import ui as settings_ui
from src.settings.models import UISettings


class CapturedEvent:
    def __init__(self, callback=None, options=None):
        self.callback = callback
        self.options = options or {}
        self.children = []

    def then(self, callback, **options):
        event = CapturedEvent(callback, options)
        self.children.append(("then", event))
        return event

    def success(self, callback, **options):
        event = CapturedEvent(callback, options)
        self.children.append(("success", event))
        return event


class ResetPreviewTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        override = patch.object(batch_ui, "GRADIO_TEMP", self.root)
        override.start()
        self.addCleanup(override.stop)
        self.key = self.id()
        self.addCleanup(batch_ui.release_view, self.key)
        self.renderer = Mock(return_value=(gr.update(value=["new preview"]), "refreshed"))
        with gr.Blocks(analytics_enabled=False), patch.object(image_ui, "preview_rendered_image", self.renderer):
            self.tab = image_ui.build_image_tab(UISettings(), gr.State(True), gr.State(None))
        self.reset = CapturedEvent()
        self.tab.refresh_realtime_preview_after(self.reset)
        self.assertEqual(self.reset.children[0][0], "success")
        self.invalidate = self.reset.children[0][1]
        self.preview = self.invalidate.children[0][1]

    def invalidate_reset(self, sources=None):
        return self.invalidate.callback(self.key, sources if sources is not None else ["source.png"])

    def render_reset(self, token, *, sources=None, input_path="", output_path=""):
        return list(self.preview.callback(
            self.key, token, input_path, output_path,
            sources if sources is not None else ["source.png"],
        ))

    def test_reset_chains_success_into_existing_serial_preview_queue(self):
        self.assertFalse(self.invalidate.options["queue"])
        self.assertEqual(self.preview.options["concurrency_id"], "neural-realtime-preview")
        self.assertEqual(self.preview.options["concurrency_limit"], 1)
        self.assertEqual(self.preview.options["trigger_mode"], "always_last")
        updates = self.render_reset(self.invalidate_reset())
        self.renderer.assert_called_once()
        self.assertEqual(updates[-1][1], "refreshed")
        self.assertEqual(len(updates[-1]), 5)
        self.assertFalse(updates[-1][2]["visible"])
        self.assertIsNone(batch_ui._view(self.key).job)

    def test_superseded_reset_does_not_render_or_publish(self):
        old_token = self.invalidate_reset()
        self.invalidate_reset()
        self.assertEqual(self.render_reset(old_token), [(gr.skip(),) * 5])
        self.renderer.assert_not_called()

    def test_reset_during_render_discards_stale_managed_preview(self):
        stale = self.root / "stale.png"
        stale.write_bytes(b"preview")

        def superseded(*args, **kwargs):
            self.invalidate_reset()
            return gr.update(value=str(stale)), "stale"

        self.renderer.side_effect = superseded
        updates = self.render_reset(self.invalidate_reset())
        self.assertEqual(updates[-1], (gr.skip(),) * 5)
        self.assertFalse(stale.exists())
        self.assertIsNone(batch_ui._view(self.key).job)

    def test_disk_and_multiple_sources_do_not_launch_reset_preview(self):
        token = self.invalidate_reset()
        for options in ({"input_path": r"C:\source.png"},
                        {"output_path": r"C:\exports"},
                        {"sources": ["one.png", "two.png"]}, {"sources": []}):
            with self.subTest(options=options):
                self.assertEqual(self.render_reset(token, **options), [(gr.skip(),) * 5])
        self.renderer.assert_not_called()

    def test_reset_does_not_cancel_or_replace_active_production_job(self):
        owner = batch_ui.BatchRun([])
        view = batch_ui._view(self.key)
        view.job = owner
        try:
            token = self.invalidate_reset()
            self.assertEqual(self.render_reset(token), [(gr.skip(),) * 5])
            self.assertIs(view.job, owner)
            self.assertFalse(owner.controller.cancel.is_set())
            self.renderer.assert_not_called()
        finally:
            owner.done.set()
            view.job = None

    def test_reset_cancels_old_preview_then_latest_token_can_render(self):
        owner = batch_ui.BatchRun([])
        owner.is_preview = True
        batch_ui._view(self.key).job = owner
        token = self.invalidate_reset()
        self.assertTrue(owner.controller.cancel.is_set())
        owner.done.set()
        self.render_reset(token)
        self.renderer.assert_called_once()

    def test_video_tab_can_store_its_reset_preview_binding(self):
        with gr.Blocks(analytics_enabled=False):
            video = video_ui.build_video_tab(UISettings(), gr.State(True), gr.State(None))
        self.assertTrue(callable(video.refresh_realtime_preview_after))


class SharedResetWiringTests(unittest.TestCase):
    def test_every_global_settings_reset_refreshes_image_and_video_after_success(self):
        def tab():
            return SimpleNamespace(
                neural=[Mock() for _ in range(20)], settings_inputs=[],
                composition=SimpleNamespace(detail_only=Mock()), reset=Mock(),
                status=Mock(), refresh_realtime_preview_after=Mock(),
            )

        image, video, frame, live = (tab() for _ in range(4))
        upscale = SimpleNamespace(video=tab(), image=tab(), mode=Mock())
        settings = Mock()
        with patch.object(settings_ui, "settings_component_outputs", return_value=[]):
            settings_ui.bind_settings_events(settings, image, video, frame, live, upscale)
        for target in (image, video, frame, upscale.video, upscale.image):
            target.reset.click.assert_called_once()
            event = target.reset.click.return_value
            image.refresh_realtime_preview_after.assert_any_call(event)
            video.refresh_realtime_preview_after.assert_any_call(event)
        self.assertEqual(image.refresh_realtime_preview_after.call_count, 5)
        self.assertEqual(video.refresh_realtime_preview_after.call_count, 5)


if __name__ == "__main__":
    unittest.main()
