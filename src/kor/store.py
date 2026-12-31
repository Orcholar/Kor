"""Files that outlive a run: `Store("my game").save("game1", {...})`, and `Settings` with defaults.

JSON in the user's data folder. A crash or power cut while saving leaves the version before: a save goes to a
temporary file that then takes the name, and load() falls back to the previous version if the newest can't be read."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path


def data_folder(app):
    """Where this system keeps an app's data for one user."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / _safe(app)


def _safe(name):
    if not re.fullmatch(r"[A-Za-z0-9_\-][A-Za-z0-9_\- .]*", name) or name[-1] in " .":
        raise ValueError(f"not a usable file name: {name!r}")
    return name


class Store:
    def __init__(self, app, folder=None):
        self.folder = Path(folder) if folder is not None else data_folder(app)

    def path(self, name):
        return self.folder / f"{_safe(name)}.json"

    def save(self, name, data):
        """Raises OSError if the disk refuses, TypeError or ValueError if the data isn't JSON; the old file stays."""
        path = self.path(name)
        text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1)
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if self._read(path) is not None:                      # never let a broken file push out a good backup
            os.replace(path, path.with_suffix(".bak"))
        os.replace(tmp, path)

    def load(self, name, default=None):
        path = self.path(name)
        for p in (path, path.with_suffix(".bak")):
            box = self._read(p)
            if box is not None:
                return box[0]
        return default

    @staticmethod
    def _read(path):
        """[data], or None if there is no such file or it is damaged."""
        try:
            return [json.loads(path.read_text(encoding="utf-8"))]
        except (OSError, ValueError):
            return None

    def names(self):
        """Everything saved, newest first."""
        files = {p.stem: p.stat().st_mtime for ext in ("bak", "json") for p in self.folder.glob(f"*.{ext}")}
        return sorted(files, key=files.get, reverse=True)

    def delete(self, name):
        for ext in (".json", ".bak"):
            self.path(name).with_suffix(ext).unlink(missing_ok=True)


class Settings:
    """Named values with defaults: `s = Settings(store, music=0.6, shake=True)`, then `s.music`, `s.music = 0.4`,
    `s.save()`. A saved value counts only if the name still exists and the type fits, so old files do no harm."""

    def __init__(self, store, name="settings", **defaults):
        for k in defaults:
            if k.startswith("_") or hasattr(Settings, k):
                raise ValueError(f"a setting can't be called {k!r}")
        self._store, self._name, self._defaults = store, name, defaults
        self.reset()
        saved = store.load(name, {})
        for k, v in (saved.items() if isinstance(saved, dict) else ()):
            if k in defaults and self._fits(v, defaults[k]):
                setattr(self, k, v)

    @staticmethod
    def _fits(v, d):
        if isinstance(v, bool) or isinstance(d, bool):        # to Python, True is an int
            return isinstance(v, bool) and isinstance(d, bool)
        return isinstance(v, (int, float) if isinstance(d, float) else type(d))

    def reset(self):
        for k, v in self._defaults.items():
            setattr(self, k, json.loads(json.dumps(v)))       # a copy: lists and dicts mustn't be shared

    def save(self):
        """False if it couldn't be written (a full or read-only disk shouldn't end a game)."""
        try:
            self._store.save(self._name, {k: getattr(self, k) for k in self._defaults})
            return True
        except OSError:
            return False
