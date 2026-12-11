"""Lazy optional metadata adapter; failures preserve baseline recovery."""

from functools import lru_cache
import importlib
import os
from pathlib import Path
import sys

_UNSET = object()


@lru_cache(maxsize=1)
def _load_module():
    try:
        root = str(Path(__file__).resolve().parents[2])
        if root not in sys.path:
            sys.path.insert(0, root)
        module = importlib.import_module("seh")
        return module if module.available() else None
    except Exception:
        return None


def optional_seh():
    if os.environ.get("TVM_SEH", "").strip().casefold() in ("0", "off", "no", "false"):
        return None
    return _load_module()


def enabled():
    return optional_seh() is not None


def table(image):
    module = optional_seh()
    if module is None:
        return None
    cached = getattr(image, "_seh_table", _UNSET)
    if cached is not _UNSET:
        return cached
    try:
        parsed = module.parse_unwind_table(image)
    except Exception:
        parsed = None
    try:
        image._seh_table = parsed
    except Exception:
        pass
    return parsed


def _query(image, name, default, *args):
    module = optional_seh()
    parsed = table(image)
    if module is None or parsed is None:
        return default
    try:
        return getattr(module, name)(image, parsed, *args)
    except Exception:
        return default


def code_anchors(image):
    return _query(image, "code_anchors", {})


def classify(image, address):
    return _query(image, "scope_classify", None, address)


def describe(image):
    return _query(image, "summary", {})
