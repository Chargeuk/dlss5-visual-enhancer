from __future__ import annotations

import math
import tempfile
import time
import uuid
from contextlib import ExitStack, nullcontext, suppress
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import av

from ...core import app_log, ffmpeg
from ...core.disk_paths import OutputFile, prepare_output_dir
from ...core.gpu_detection import detect_gpus
from ...core.jobs import Cancelled, active_job
from ...core.naming import output_filename
from ...core.paths import JOBS
from .media import PipeReader, PipeWriter, close_process, finish_process, inspect_video, output_filter, packed_bytes, result_frame, start_decoder
from .models import UpscaleOptions, UpscaleResult, output_size
from .native import RTXVideoSession, probe_capabilities


def upscale_video(input_path, options: UpscaleOptions | None = None, progress=None, *, output_dir=None,
                  controller=None, _owns_slot=False, _capabilities=None) -> UpscaleResult:
    options = replace(options) if options else UpscaleOptions()
    options.validate()
    source = Path(input_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    context = nullcontext(controller) if _owns_slot else active_job(controller)
    with context as controller:
        return _process(source, options, progress, output_dir, controller, _capabilities)


def _process(source, options, progress, output_dir, controller, capabilities):
    started = time.monotonic()
    stamp = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    JOBS.mkdir(exist_ok=True)
    report_path = app_log.session_path()
    app_log.info("upscale", f"start src={source.name}")
    processes = []
    destination_file = None
    session = None
    delivered = 0
    def check_cancel():
        if controller.cancel.is_set():
            raise Cancelled("Upscale stopped by user.")
    def update(value, message):
        check_cancel()
        if progress:
            progress(value, message)
    try:
        update(.01, "Checking SDR source and RTX Video capabilities")
        meta = inspect_video(source, controller, reject_hdr=True)
        width, height = meta["width"], meta["height"]
        ow, oh, rounding = output_size(width, height, options)
        caps = capabilities or probe_capabilities(options.ai_gpu_uuid, controller=controller)
        video_gpu = ffmpeg.resolve_video_gpu(detect_gpus(), options.video_gpu_uuid, options.codec, ow, oh)
        destination = prepare_output_dir(output_dir)
        extension = {"MP4": ".mp4", "MKV": ".mkv", "MOV": ".mov"}[options.container]
        preview = options.preview_frames is not None or options.preview_seconds is not None
        kind = "RTXVIDEO_PREVIEW" if preview else "RTXVIDEO"
        output = destination / output_filename(source, extension, "Auto" if preview else options.rename_mode,
                                               options.custom_suffix, f"{source.stem}_{kind}_{stamp}")
        destination_file = OutputFile(output)
        input_format = 2 if meta["depth"] > 8 else 1
        ten_bit = options.hdr_enabled or (input_format == 2 and ffmpeg.hdr_mode_supported(options.codec))
        colors = {"color_space": "bt2020nc" if options.hdr_enabled else "bt709",
                  "color_transfer": "smpte2084" if options.hdr_enabled else "bt709",
                  "color_primaries": "bt2020" if options.hdr_enabled else "bt709", "hdr": options.hdr_enabled}
        with tempfile.TemporaryDirectory(prefix="rtx-video-", dir=JOBS) as job_dir, ExitStack() as stack:
            session = stack.enter_context(RTXVideoSession(width, height, ow, oh, options, input_format, caps, controller))
            # Matroska's millisecond time base would quantize fractional/VFR PTS.
            temp_video = Path(job_dir) / ("encoded.mov" if options.codec == "ProRes Proxy" else "encoded.mp4")
            encoder, enc_thread, enc_logs, selected, quality = ffmpeg.start_encoder(
                temp_video, options.codec, options.quality, controller, ow, oh, float(meta["rate"]),
                None if video_gpu is None else int(video_gpu["cuda_ordinal"]), video_gpu is not None,
                hdr_mode=ten_bit, hdr_metadata=colors, preserve_timestamps=True,
                video_filter=output_filter(session.output_format, options.hdr_enabled), keep_start_time=True,
                bounded_logs=True,
            )
            processes.append(encoder)
            stack.callback(close_process, encoder, controller, enc_thread)
            decoder, dec_thread, dec_logs, assumptions = start_decoder(source, meta, controller)
            processes.append(decoder)
            stack.callback(close_process, decoder, controller, dec_thread)
            decoded = stack.enter_context(av.open(PipeReader(decoder.stdout), mode="r", format="nut"))
            source_stream = decoded.streams.video[0]
            tb = source_stream.time_base
            nut = stack.enter_context(av.open(PipeWriter(encoder.stdin), mode="w", format="nut"))
            raw = nut.add_stream("rawvideo", rate=meta["rate"])
            raw.width, raw.height = ow, oh
            raw.pix_fmt = {1: "rgba", 2: "gbrp10le", 3: "gbrpf32le"}[session.output_format]
            raw.time_base = tb; raw.codec_context.time_base = tb
            first_time, last_pts, stopped_early = None, None, False
            cfr = True
            eval_seconds = 0.0
            timestamps_fallback = 0
            estimated = max(1, meta["frames"] or math.ceil(meta["duration"] * float(meta["rate"])))
            limit = options.preview_frames
            if options.preview_seconds is not None:
                estimated = min(estimated, max(1, math.ceil(options.preview_seconds * float(meta["rate"]))))
            if limit:
                estimated = min(estimated, limit)
            last_update = 0
            for frame in decoded.decode(source_stream):
                check_cancel()
                if frame.pts is None:
                    pts = round(Fraction(delivered, 1) / meta["rate"] / tb)
                    timestamps_fallback += 1
                else:
                    pts = round(frame.pts * frame.time_base / tb)
                timestamp = pts * tb
                if first_time is None:
                    first_time = timestamp
                if (limit and delivered >= limit) or (options.preview_seconds is not None and delivered and timestamp - first_time >= options.preview_seconds):
                    stopped_early = True
                    break
                if last_pts is not None and pts <= last_pts:
                    raise ValueError("Source timestamps are not strictly increasing; refusing to drop or duplicate frames.")
                if last_pts is not None and abs((pts - last_pts) * tb - 1 / meta["rate"]) > tb:
                    cfr = False
                if (frame.width, frame.height) != (width, height):
                    raise ValueError("Source dimensions changed during decoding.")
                t0 = time.monotonic()
                pixels = session.process_frame(packed_bytes(frame))
                eval_seconds += time.monotonic() - t0
                result = result_frame(pixels, ow, oh, session.output_format)
                result.pts, result.time_base = pts, tb
                for packet in raw.encode(result):
                    nut.mux(packet)
                delivered += 1
                last_pts = pts
                now = time.monotonic()
                if now - last_update > .2:
                    update(min(.87, .05 + .82 * delivered / estimated),
                           f"RTX Video: {width}×{height} → {ow}×{oh}; {delivered} frames; {delivered / max(.01, now-started):.1f} fps")
                    last_update = now
            if not delivered:
                raise ValueError("The input contains no decodable video frames.")
            for packet in raw.encode():
                nut.mux(packet)
            nut.close(); encoder.stdin.close()
            decoded.close()
            finish_process(decoder, dec_thread, dec_logs, controller, expected_stop=stopped_early)
            session.close()
            finish_process(encoder, enc_thread, enc_logs, controller)
            if not preview and (not meta["frames"] or delivered != meta["frames"]):
                exact = ffmpeg.probe_video(source, count_mode="exact", strict_decode=True, controller=controller)
                if exact["frames"] != delivered:
                    raise RuntimeError(f"Source has {exact['frames']} frames but only {delivered} were processed.")
            if session.completed_frames != delivered:
                raise RuntimeError("RTX Video worker processed an unexpected number of frames.")
            update(.90, "Muxing original audio and subtitles")
            ffmpeg.final_mux(temp_video, source, destination_file.temporary, options.container, controller,
                             preserve_supported_subtitles=True, source_time_origin=meta["origin"])
            update(.96, "Verifying output frames, resolution, and HDR signaling")
            verified = ffmpeg.probe_video(destination_file.temporary, count_mode="packets", controller=controller)
            if verified["frames"] != delivered:
                verified = ffmpeg.probe_video(destination_file.temporary, count_mode="exact", strict_decode=True, controller=controller)
            # Reuse the count probe's color/depth fields instead of probing the
            # same export again. Only regular decoded clocks have a fixed FPS.
            ffmpeg.validate_video_output(
                verified, width=ow, height=oh, frames=delivered,
                rate=meta["rate"] if cfr else None, hdr_metadata=colors,
                minimum_depth=10 if ten_bit or options.codec == "ProRes Proxy" else 8,
            )
            check_cancel()
            elapsed = time.monotonic() - started
            app_log.info(
                "upscale",
                f"done src={source.name} out={output.name} frames={delivered} "
                f"elapsed={elapsed:.0f}s",
            )
            destination_file.publish()
        return UpscaleResult(str(output), report_path, delivered, ow, oh, options.hdr_enabled, time.monotonic()-started)
    except BaseException as exc:
        cancelled = controller.cancel.is_set() or isinstance(exc, Cancelled)
        if not cancelled:
            tails: dict[str, object] = {}
            if session is not None:
                tails["worker"] = list(session.logs)[-40:]
            with suppress(Exception):
                tails["decoder"] = dec_logs.snapshot()[-40:]
            with suppress(Exception):
                tails["encoder"] = enc_logs.snapshot()[-40:]
            report_path = str(app_log.fail("upscale", f"upscale-{source.stem}", exc, tails))
        else:
            app_log.info("upscale", f"cancelled src={source.name}")
        if controller.cancel.is_set() and not isinstance(exc, Cancelled):
            raise Cancelled("Upscale stopped by user.") from exc
        raise
    finally:
        for process in processes:
            close_process(process, controller)
        if destination_file:
            destination_file.cleanup()
