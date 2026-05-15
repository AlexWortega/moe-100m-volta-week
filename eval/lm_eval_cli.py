"""Wrapper around `lm_eval.__main__:cli_evaluate` that installs the
`HfFileSystem` text-mode gzip patch first. Used as a drop-in replacement
for `python -m lm_eval ...`.
"""
from eval import _hf_patch  # noqa: F401 — side-effect: monkey-patch
from lm_eval.__main__ import cli_evaluate


if __name__ == "__main__":
    cli_evaluate()
