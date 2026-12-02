"""Verified, bounded server-side writes for VTS sequence protocol v3."""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import re
import secrets
import stat
import tempfile
from contextlib import ExitStack, nullcontext, suppress
from pathlib import Path

from PIL import Image

from ..core.paths import CONFIG_DIR

DIRECT_ROOTS_PATH = CONFIG_DIR / 'vts-direct-output-roots.txt'
_REPARSE = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)


def _plain_stat(path, *, directory=False):
    info = os.lstat(path)
    if (stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & _REPARSE
            or (directory and not stat.S_ISDIR(info.st_mode))):
        raise ValueError('Direct output paths must not contain links or reparse points.')
    return info


def _plain_absolute(value):
    if not isinstance(value, str) or not value or '\x00' in value:
        raise ValueError('Direct output requires an absolute directory.')
    path = Path(value)
    if not path.is_absolute() or '..' in path.parts:
        raise ValueError('Direct output requires an absolute path without traversal.')
    if os.name == 'nt':
        if value.startswith(('\\\\?\\', '\\\\.\\')):
            raise ValueError('Windows device paths are not allowed for direct output.')
        if any(':' in part or part.endswith((' ', '.')) for part in path.parts[1:]):
            raise ValueError('Invalid Windows direct output path component.')
    return path


def _verify_components(path):
    for part in reversed((path, *path.parents)):
        _plain_stat(part, directory=True)


def _lock_directories(path):
    """Hold every parent against replacement while files are created on Windows."""
    handles = []
    try:
        if os.name == 'nt':
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            create = kernel.CreateFileW
            create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                               wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
            create.restype = wintypes.HANDLE
            close = kernel.CloseHandle
            close.argtypes = (wintypes.HANDLE,)
            close.restype = wintypes.BOOL
            class FileInfo(ctypes.Structure):
                _fields_ = [('attributes', wintypes.DWORD), ('creation', wintypes.FILETIME),
                            ('access', wintypes.FILETIME), ('write', wintypes.FILETIME),
                            ('volume', wintypes.DWORD), ('size_hi', wintypes.DWORD),
                            ('size_lo', wintypes.DWORD), ('links', wintypes.DWORD),
                            ('index_hi', wintypes.DWORD), ('index_lo', wintypes.DWORD)]
            get_info = kernel.GetFileInformationByHandle
            get_info.argtypes = (wintypes.HANDLE, ctypes.POINTER(FileInfo))
            get_info.restype = wintypes.BOOL
            for part in reversed((path, *path.parents)):
                _plain_stat(part, directory=True)
                # No FILE_SHARE_DELETE: an opened ancestor cannot be replaced.
                handle = create(str(part), 0, 0x1 | 0x2, None, 3, 0x02000000 | 0x00200000, None)
                if handle == wintypes.HANDLE(-1).value:
                    raise OSError(ctypes.get_last_error(), 'Unable to lock direct output directory')
                handles.append((close, handle))
                info = FileInfo()
                if not get_info(handle, ctypes.byref(info)) or info.attributes & _REPARSE:
                    raise ValueError('Direct output paths must not contain reparse points.')
                _plain_stat(part, directory=True)
        else:
            # The deployed server is Windows; keep local fake tests safe too.
            for part in reversed((path, *path.parents)):
                _plain_stat(part, directory=True)
                fd = os.open(part, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0))
                handles.append((os.close, fd))
        return handles
    except BaseException:
        for closer, handle in reversed(handles):
            closer(handle)
        raise


def _roots():
    try:
        lines = DIRECT_ROOTS_PATH.read_text(encoding='utf-8-sig').splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError('Direct output has no configured allowed roots.') from exc
    roots = []
    for line in lines:
        value = line.strip()
        if not value or value.startswith('#'):
            continue
        path = _plain_absolute(value)
        _verify_components(path)
        roots.append(path.resolve(strict=True))
    if not roots:
        raise ValueError('Direct output has no configured allowed roots.')
    return roots


class DirectOutput:
    """Own only files created exclusively in a verified fresh staging directory."""
    def __init__(self, spec, output_count, channels, timings):
        self.handles = []
        self.journal = None
        self.journal_key = secrets.token_bytes(32)
        self.bytes_written = 0
        self.timings = timings
        self.channels = channels
        try:
            expected = {'directory', 'probe', 'prefix', 'start_sequence', 'format',
                        'quality', 'compression_level', 'tail_indices'}
            if not isinstance(spec, dict) or set(spec) != expected:
                raise ValueError('Invalid direct output settings.')
            token = spec['probe']
            if not isinstance(token, str) or not re.fullmatch(r'[0-9a-f]{32}', token):
                raise ValueError('Invalid direct output probe.')
            self.directory = _plain_absolute(spec['directory'])
            if self.directory.name != 'vts-direct-' + token:
                raise ValueError('Direct output stage does not match its probe.')
            self.prefix = spec['prefix']
            if (not isinstance(self.prefix, str) or not self.prefix or self.prefix in ('.', '..')
                    or self.prefix[-1] in (' ', '.') or re.search(r'[<>:"/\\\\|?*\x00-\x1f]', self.prefix)):
                raise ValueError('Direct output prefix must be a Windows-safe filename.')
            self.format = spec['format']
            if self.format not in ('jpg', 'png', 'webp'):
                raise ValueError('Invalid direct output format.')
            self.start = spec['start_sequence']
            self.quality = spec['quality']
            self.compression = spec['compression_level']
            if (isinstance(self.start, bool) or not isinstance(self.start, int) or self.start < 0
                    or isinstance(self.quality, bool) or not isinstance(self.quality, int) or not 1 <= self.quality <= 101
                    or isinstance(self.compression, bool) or not isinstance(self.compression, int) or not 0 <= self.compression <= 9):
                raise ValueError('Invalid direct output sequence, quality or compression.')
            if len(self.prefix) + 2 + max(6, len(str(self.start + output_count - 1))) + len(self.format) > 255:
                raise ValueError('Direct output filename is too long.')
            indices = spec['tail_indices']
            if (not isinstance(indices, list) or len(indices) > 56
                    or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 or i >= output_count for i in indices)
                    or indices != sorted(set(indices))):
                raise ValueError('Invalid direct output tail indices.')
            self.tail = frozenset(indices)
            roots = _roots()
            self.handles = _lock_directories(self.directory)
            canonical = self.directory.resolve(strict=True)
            if not any(canonical != root and canonical.is_relative_to(root) for root in roots):
                raise ValueError('Direct output directory is outside configured roots.')
            with os.scandir(self.directory) as entries:
                first = next(entries, None)
                second = next(entries, None)
            if first is None or first.name != '.vts-probe' or second is not None:
                raise ValueError('Direct output stage must contain only its probe.')
            marker = self.directory / '.vts-probe'
            marker_info = _plain_stat(marker)
            if not stat.S_ISREG(marker_info.st_mode):
                raise ValueError('Invalid direct output probe file.')
            with marker.open('rb') as source:
                data = source.read(33)
                current = os.fstat(source.fileno())
            if (data != token.encode('ascii') or (current.st_dev, current.st_ino) != (marker_info.st_dev, marker_info.st_ino)):
                raise ValueError('Direct output probe does not match.')
            # Keep the bounded journal private: Windows temporary files are visible
            # until close and must not appear in the client's completed stage.
            self.journal = tempfile.TemporaryFile(mode='w+t', encoding='utf-8')
            with self._create('.vts-reply') as reply:
                reply.write(data)
        except BaseException:
            self.close(success=False)
            raise

    @staticmethod
    def _remove_if_owned(path, device, inode):
        try:
            info = _plain_stat(path)
            if inode and stat.S_ISREG(info.st_mode) and (info.st_dev, info.st_ino) == (device, inode):
                path.unlink()
        except (OSError, ValueError):
            pass

    def _create(self, filename):
        path = self.directory / filename
        handle = path.open('xb')
        info = os.fstat(handle.fileno())
        try:
            record = json.dumps([filename, info.st_dev, info.st_ino], separators=(',', ':'))
            signature = hashlib.blake2b(record.encode('utf-8'), key=self.journal_key, digest_size=16).hexdigest()
            self.journal.write(record + '\t' + signature + '\n')
        except BaseException:
            handle.close()
            self._remove_if_owned(path, info.st_dev, info.st_ino)
            raise
        return handle

    def _encode_to_file(self, filename, save):
        # The single bounded codec buffer is handed straight to the file without
        # a second bytes copy; the origin reservation covers its lifetime.
        with io.BytesIO() as buffer:
            with (self.timings.measure('direct_encode') if self.timings is not None else nullcontext()):
                save(buffer)
            with (self.timings.measure('direct_write') if self.timings is not None else nullcontext()):
                with self._create(filename) as output:
                    with buffer.getbuffer() as view:
                        output.write(view)
                        size = len(view)
                self.bytes_written += size
                return size

    def prepare_jpeg(self, index, rgba):
        """Prepare immutable JPEG artifacts without touching the journal or files.

        The optional lossless context precedes the numbered JPEG. This method may
        run concurrently; the caller must retain the input until it returns.
        """
        assert self.format == 'jpg'
        with ExitStack() as images:
            with (self.timings.measure('direct_prepare') if self.timings is not None else nullcontext()):
                if (self.channels == 3 and rgba.dtype.name == 'uint8' and rgba.ndim == 3
                        and rgba.shape[2] == 4 and rgba.flags.c_contiguous):
                    # Pillow maps contiguous RGBA without copying; converting from it
                    # avoids packing the strided RGB slice into an extra byte buffer.
                    mapped = images.enter_context(Image.fromarray(rgba))
                    image = images.enter_context(mapped.convert('RGB'))
                else:
                    pixels = rgba if self.channels == 4 else rgba[..., :3]
                    image = images.enter_context(Image.fromarray(pixels))
                if image.mode == 'RGBA':
                    jpeg = images.enter_context(Image.new('RGB', image.size, 'white'))
                    with image.getchannel('A') as alpha:
                        jpeg.paste(image, mask=alpha)
                else:
                    jpeg = image

            def encode(save):
                with io.BytesIO() as buffer:
                    with (self.timings.measure('direct_encode') if self.timings is not None else nullcontext()):
                        save(buffer)
                    return buffer.getvalue()

            files = []
            if index in self.tail:
                files.append((f'.vts-context-{index:06d}.png', encode(
                    lambda target: image.save(target, format='PNG', compress_level=1))))
            filename = f'{self.prefix}_{self.start + index:06d}.jpg'
            files.append((filename, encode(lambda target: jpeg.save(
                target, format='JPEG', quality=95 if self.quality == 101 else self.quality, optimize=True))))
            return tuple(files)

    def write_prepared(self, files):
        """Write prepared artifacts serially and return the numbered output size."""
        size = 0
        for filename, data in files:
            with (self.timings.measure('direct_write') if self.timings is not None else nullcontext()):
                with self._create(filename) as output:
                    output.write(data)
                size = len(data)
                self.bytes_written += size
        return size

    def write(self, index, rgba):
        """Encode one output and its optional lossless context before acknowledging."""
        if self.format == 'jpg':
            return self.write_prepared(self.prepare_jpeg(index, rgba))
        pixels = rgba if self.channels == 4 else rgba[..., :3]
        with Image.fromarray(pixels) as image:
            if index in self.tail:
                self._encode_to_file(f'.vts-context-{index:06d}.png',
                                     lambda target: image.save(target, format='PNG', compress_level=1))
            filename = f'{self.prefix}_{self.start + index:06d}.{self.format}'

            if self.format == 'webp':
                lossless = self.quality == 101
                return self._encode_to_file(filename, lambda target: image.save(
                    target, format='WEBP', lossless=lossless, quality=100 if lossless else self.quality,
                    method=min(self.compression, 6)))
            return self._encode_to_file(filename, lambda target: image.save(
                target, format='PNG', compress_level=self.compression, optimize=self.compression > 0))

    def close(self, *, success):
        try:
            if self.journal is not None and not success:
                try:
                    self.journal.flush()
                    self.journal.seek(0)
                    for line in self.journal:
                        try:
                            record, signature = line.rstrip('\n').rsplit('\t', 1)
                            expected = hashlib.blake2b(record.encode('utf-8'), key=self.journal_key, digest_size=16).hexdigest()
                            if not hmac.compare_digest(signature, expected):
                                continue
                            filename, device, inode = json.loads(record)
                            if not isinstance(filename, str) or Path(filename).name != filename:
                                continue
                            self._remove_if_owned(self.directory / filename, device, inode)
                        except (ValueError, TypeError):
                            continue
                except (OSError, UnicodeError):
                    pass
        finally:
            try:
                if self.journal is not None:
                    with suppress(OSError, ValueError):
                        self.journal.close()
                    self.journal = None
            finally:
                for closer, handle in reversed(self.handles):
                    with suppress(Exception):
                        closer(handle)
                self.handles.clear()
