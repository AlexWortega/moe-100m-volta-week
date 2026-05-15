"""Patch `huggingface_hub.HfFileSystem.open` to transparently decompress
gzip-encoded blob responses when the caller opens in text mode.

This works around a bug where the Hub serves dataset scripts with
`content-encoding: gzip` but `HfFileSystem.open(path, "r", encoding=...)`
forwards the still-gzipped bytes through a TextIOWrapper, which then
crashes with `UnicodeDecodeError` on the gzip magic bytes (0x1f 0x8b).

The symptom is `datasets/load.py` blowing up at:
    can_load_config_from_parquet_export = "DEFAULT_CONFIG_NAME" not in f.read()
during loading of `piqa`, `arc_easy`, and most other task datasets that
still rely on a `<name>.py` loader script.
"""
from __future__ import annotations

import gzip
import io


def _install():
    try:
        from huggingface_hub import HfFileSystem
    except ImportError:
        return
    if getattr(HfFileSystem, "_ml_intern_gzip_patched", False):
        return
    _orig_open = HfFileSystem.open

    def _patched_open(self, path, mode="rb", *args, **kwargs):
        # For READ in TEXT mode, fetch bytes via `cat_file`, sniff for
        # gzip, then wrap as a StringIO. cat_file uses a different code
        # path that does NOT hit the broken text-decoding wrapper.
        if isinstance(mode, str) and "r" in mode and "b" not in mode:
            encoding = kwargs.pop("encoding", "utf-8") or "utf-8"
            errors = kwargs.pop("errors", None) or "strict"
            kwargs.pop("newline", None)
            data = self.cat_file(path)
            if len(data) >= 2 and data[0] == 0x1f and data[1] == 0x8b:
                try:
                    data = gzip.decompress(data)
                except Exception:
                    pass
            return io.StringIO(data.decode(encoding, errors=errors))
        # All other paths (binary read, any write) fall through to the
        # original fsspec implementation.
        return _orig_open(self, path, mode, *args, **kwargs)

    HfFileSystem.open = _patched_open
    HfFileSystem._ml_intern_gzip_patched = True


_install()
