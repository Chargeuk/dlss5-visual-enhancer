"""Validate already-probed export metadata before publishing a finished file."""
from __future__ import annotations

from fractions import Fraction


def validate_video_output(
    metadata: dict, *, width: int, height: int, frames: int,
    rate: Fraction | None = None, minimum_depth: int = 8,
    hdr_metadata: dict | None = None, allow_missing_count: bool = False,
) -> None:
    count = int(metadata.get("frames") or 0)
    if count != frames and not (allow_missing_count and count == 0):
        raise RuntimeError(f"Output verification found {count} frames; expected {frames}.")
    if (int(metadata["width"]), int(metadata["height"])) != (width, height):
        raise RuntimeError(
            f"Output verification found {metadata['width']}×{metadata['height']}; "
            f"expected {width}×{height}."
        )
    if rate is not None and frames > 1:
        actual_rate = Fraction(metadata["rate"])
        # Timestamp-preserving muxers can quantize the first/last frame by a
        # tick. Compare their span, not exact average-rate fractions; VFR
        # callers omit rate because an average does not describe their cadence.
        time_base = Fraction(metadata["time_base"])
        expected_span = Fraction(frames - 1, 1) / rate
        if actual_rate <= 0 or abs(
            Fraction(frames - 1, 1) / actual_rate - expected_span
        ) > max(2 * time_base, Fraction(1, 1000000)):
            raise RuntimeError(
                f"Output verification found {actual_rate} FPS; expected {rate}."
            )
    if int(metadata.get("depth") or 0) < minimum_depth:
        raise RuntimeError(f"Saved output failed {minimum_depth}-bit depth verification.")
    expected_hdr = bool(hdr_metadata and hdr_metadata.get("hdr"))
    if bool(metadata.get("hdr")) != expected_hdr:
        raise RuntimeError("Saved output failed HDR signaling verification.")
    if expected_hdr:
        for field in ("color_transfer", "color_primaries", "color_space"):
            expected = hdr_metadata.get(field)
            if expected not in (None, "", "unknown", "unspecified", "reserved") and metadata.get(field) != expected:
                raise RuntimeError(f"Saved HDR output failed {field} verification.")
