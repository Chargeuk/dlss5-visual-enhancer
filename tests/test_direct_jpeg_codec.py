"""Tests for the bounded direct JPEG preparation and serial writer."""
import io
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

from src.neural_rendering.direct_output import DirectOutput


class Timings:
    def __init__(self):
        self.counts = {}

    @contextmanager
    def measure(self, name):
        yield
        self.counts[name] = self.counts.get(name, 0) + 1


class DirectJpegCodecTests(unittest.TestCase):
    def test_prepared_artifacts_match_legacy_encoding_and_write_totals(self):
        rgba = np.array([[[15, 40, 90, 0], [230, 20, 80, 128]],
                         [[3, 240, 100, 255], [70, 80, 90, 192]]], dtype=np.uint8)
        for channels in (3, 4):
            for quality in (70, 101):
                with self.subTest(channels=channels, quality=quality), tempfile.TemporaryDirectory() as directory:
                    writer = object.__new__(DirectOutput)
                    writer.directory = Path(directory)
                    writer.journal = tempfile.TemporaryFile(mode='w+t', encoding='utf-8')
                    writer.journal_key = b'test-key'
                    writer.handles = []
                    writer.bytes_written = 0
                    writer.timings = Timings()
                    writer.channels = channels
                    writer.format = 'jpg'
                    writer.prefix = 'frame'
                    writer.start = 7
                    writer.quality = quality
                    writer.tail = frozenset((0,))
                    try:
                        files = writer.prepare_jpeg(0, rgba)
                        self.assertEqual([name for name, _ in files],
                                         ['.vts-context-000000.png', 'frame_000007.jpg'])
                        self.assertEqual(writer.bytes_written, 0)
                        self.assertEqual(list(writer.directory.iterdir()), [])
                        with Image.fromarray(rgba if channels == 4 else rgba[..., :3]) as image:
                            with io.BytesIO() as context:
                                image.save(context, format='PNG', compress_level=1)
                                self.assertEqual(files[0][1], context.getvalue())
                            with Image.new('RGB', image.size, 'white') as legacy:
                                if channels == 4:
                                    with image.getchannel('A') as alpha:
                                        legacy.paste(image, mask=alpha)
                                else:
                                    legacy.paste(image)
                                with io.BytesIO() as encoded:
                                    legacy.save(encoded, format='JPEG', quality=95 if quality == 101 else quality,
                                                optimize=True)
                                    self.assertEqual(files[1][1], encoded.getvalue())
                        self.assertEqual(writer.write_prepared(files), len(files[-1][1]))
                        self.assertEqual(writer.bytes_written, sum(len(data) for _, data in files))
                        self.assertEqual(writer.timings.counts,
                                         {'direct_prepare': 1, 'direct_encode': 2, 'direct_write': 2})
                        for name, data in files:
                            self.assertEqual((writer.directory / name).read_bytes(), data)
                        size = writer.write(1, rgba)
                        self.assertEqual(size, (writer.directory / 'frame_000008.jpg').stat().st_size)
                        self.assertEqual(writer.bytes_written, sum(len(data) for _, data in files) + size)
                        self.assertEqual(writer.timings.counts,
                                         {'direct_prepare': 2, 'direct_encode': 3, 'direct_write': 3})
                    finally:
                        writer.close(success=True)


    def test_noncontiguous_and_contiguous_rgb_match_legacy_with_alpha(self):
        data = np.arange(4 * 5 * 4, dtype=np.uint8).reshape(4, 5, 4)
        for rgba in (data, data[:, ::2], data[::-1]):
            for channels in (3, 4):
                with self.subTest(strides=rgba.strides, channels=channels):
                    writer = object.__new__(DirectOutput)
                    writer.channels, writer.format, writer.prefix = channels, 'jpg', 'frame'
                    writer.start, writer.quality, writer.tail, writer.timings = 0, 85, {0}, None
                    files = writer.prepare_jpeg(0, rgba)
                    with Image.fromarray(rgba if channels == 4 else rgba[..., :3]) as original:
                        with io.BytesIO() as png:
                            original.save(png, format='PNG', compress_level=1)
                            self.assertEqual(files[0][1], png.getvalue())
                        with Image.new('RGB', original.size, 'white') as legacy:
                            if channels == 4:
                                with original.getchannel('A') as alpha:
                                    legacy.paste(original, mask=alpha)
                            else:
                                legacy.paste(original)
                            with io.BytesIO() as jpeg:
                                legacy.save(jpeg, format='JPEG', quality=85, optimize=True)
                                self.assertEqual(files[1][1], jpeg.getvalue())

if __name__ == '__main__':
    unittest.main()
