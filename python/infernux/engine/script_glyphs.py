"""Project script literals used to warm font atlases before text is displayed."""

import json
import os
import sys
from itertools import chain
from pathlib import Path

from infernux.engine.filesystem import write_json_atomic


def collect_container_strings(container, out, seen, *, values_only=False):
    if id(container) in seen:
        return
    seen.add(id(container))
    values = container
    if isinstance(container, dict):
        values = container.values() if values_only else chain(container, container.values())
    for item in values:
        if isinstance(item, str):
            if 0 < len(item) <= 256 and "\x00" not in item:
                out.append(item)
        elif isinstance(item, (tuple, list, set, frozenset, dict)):
            collect_container_strings(item, out, seen)


def collect_code_strings(code, out, seen):
    if code is None or id(code) in seen:
        return
    seen.add(id(code))
    collect_container_strings(code.co_consts, out, set())
    for value in code.co_consts:
        if hasattr(value, "co_consts"):
            collect_code_strings(value, out, seen)


def _file_chars(path):
    try:
        code = compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
    except (SyntaxError, ValueError):
        # The script importer owns source diagnostics. An uncompiled source
        # contributes no literal glyphs to the runtime atlas.
        return ""
    strings = []
    collect_code_strings(code, strings, set())
    # Standalone UTF-16 surrogates in Python literals have no font glyph.
    return "".join(dict.fromkeys(ch for text in strings for ch in text
                                 if ch >= " " and not "\ud800" <= ch <= "\udfff"))


class ProjectScriptGlyphs:
    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / "Library" / "UI" / f"script-glyphs-1-{sys.implementation.cache_tag}.json"
        self.entries = {}
        self._chars = None
        self._dirty = False

    def prepare(self, roots, *, persistent=True):
        before = {}
        if persistent:
            try:
                before = json.loads(self.path.read_text(encoding="utf-8"))
            except (FileNotFoundError, ValueError):
                pass
            if not isinstance(before, dict):
                before = {}
        self.entries = {}
        self._chars = None
        for root in roots:
            for directory, _, names in os.walk(root):
                for name in names:
                    if name.lower().endswith(".py"):
                        path = Path(directory, name)
                        self._read(path, before.get(self._key(path)))
        self._dirty = persistent and self.entries != before
        self.flush()

    def _key(self, path):
        return os.path.normcase(os.path.relpath(path, self.root))

    def _read(self, path, previous):
        key = self._key(path)
        try:
            stat = path.stat()
            signature = [stat.st_mtime_ns, stat.st_size]
            self.entries[key] = (previous if previous and previous[:2] == signature
                                 else [*signature, _file_chars(path)])
        except FileNotFoundError:
            self.entries.pop(key, None)

    def changed(self, file_path, event_type):
        path = Path(file_path)
        if path.suffix.lower() != ".py":
            return
        key = self._key(path)
        if event_type == "deleted":
            self.entries.pop(key, None)
        else:
            # A published save is authoritative even for equal-length source
            # with a restored filesystem timestamp.
            self._read(path, None)
        self._chars = None
        self._dirty = True

    @property
    def characters(self):
        if self._chars is None:
            self._chars = "".join(dict.fromkeys(ch for key in sorted(self.entries)
                                                for ch in self.entries[key][2]))
        return self._chars

    def flush(self):
        if self._dirty:
            write_json_atomic(self.path, self.entries, indent=None)
            self._dirty = False
