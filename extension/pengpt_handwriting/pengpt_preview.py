"""Share recent layout and stroke results between Inkscape's preview processes."""

import hashlib
import json
import os
import sqlite3
from pathlib import Path
import tempfile
import time
import zlib


MAX_AGE = 10 * 60
TOUCH_INTERVAL = 30
MAX_ENTRIES = 40
MAX_PAYLOAD = 1024 * 1024
CACHE_FORMAT = 1


def cache_key(kind, *parts):
    digest = hashlib.sha256()
    for part in parts:
        if not isinstance(part, bytes):
            part = json.dumps(part, separators=(",", ":"), ensure_ascii=False).encode()
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return f"{kind}:{digest.hexdigest()}"


def stroke_key(prompts, writer, temperature, seed, checkpoint):
    return cache_key("strokes", prompts, writer, temperature, seed, checkpoint)


def paths_key(layout_id, recipe, checkpoint):
    return cache_key("paths", layout_id, recipe, checkpoint)


class PreviewCache:
    def __init__(self):
        self.db = None
        profile = os.getenv("INKSCAPE_PROFILE_DIR", "")
        namespace = cache_key("profile", str(Path(__file__).parent.resolve()), profile)[8:24]
        directory = Path(tempfile.gettempdir()) / f"inkscape-pengpt-{namespace}"
        try:
            directory.mkdir(mode=0o700, exist_ok=True)
            self.db = sqlite3.connect(directory / f"preview-{CACHE_FORMAT}.sqlite3", timeout=0.15)
            self.db.execute("PRAGMA secure_delete=FAST")
            with self.db:
                self.db.execute(
                    "CREATE TABLE IF NOT EXISTS previews ("
                    "key TEXT PRIMARY KEY, touched REAL, expires REAL, value BLOB)"
                )
                now = time.time()
                if self.db.execute("SELECT 1 FROM previews WHERE expires < ? LIMIT 1", (now,)).fetchone():
                    self.db.execute("DELETE FROM previews WHERE expires < ?", (now,))
        except (OSError, sqlite3.Error):
            self.close()

    @property
    def available(self):
        return self.db is not None

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def get(self, key):
        if self.db is None:
            return None
        try:
            now = time.time()
            row = self.db.execute(
                "SELECT value, touched FROM previews WHERE key = ? AND expires >= ?", (key, now)
            ).fetchone()
            if row is None:
                return None
            result = json.loads(zlib.decompress(row[0]))
        except (sqlite3.Error, ValueError, zlib.error):
            return None
        if now - row[1] >= TOUCH_INTERVAL:
            try:
                with self.db:
                    self.db.execute("UPDATE previews SET touched = ?, expires = ? WHERE key = ?",
                                    (now, now + MAX_AGE, key))
            except sqlite3.Error:
                pass
        return result

    def contains(self, key):
        if self.db is None:
            return False
        try:
            return self.db.execute(
                "SELECT 1 FROM previews WHERE key = ? AND expires >= ?", (key, time.time())
            ).fetchone() is not None
        except sqlite3.Error:
            return False

    def put(self, key, value):
        if self.db is None:
            return
        try:
            payload = zlib.compress(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode(), 1)
            if len(payload) > MAX_PAYLOAD:
                return
            with self.db:
                now = time.time()
                self.db.execute("INSERT OR REPLACE INTO previews VALUES (?, ?, ?, ?)",
                                (key, now, now + MAX_AGE, payload))
                self.db.execute(
                    "DELETE FROM previews WHERE key IN (SELECT key FROM previews "
                    "WHERE key <> 'preload' ORDER BY touched DESC LIMIT -1 OFFSET ?)",
                    (MAX_ENTRIES,)
                )
        except (sqlite3.Error, TypeError, ValueError):
            pass

    def claim_preload(self, token):
        """Only one background batch per editor profile at a time."""
        if self.db is None:
            return False
        try:
            with self.db:
                now = time.time()
                self.db.execute("DELETE FROM previews WHERE key = 'preload' AND expires < ?", (now,))
                inserted = self.db.execute(
                    "INSERT OR IGNORE INTO previews VALUES ('preload', ?, ?, ?)",
                    (now, now + 90, token)
                )
            return inserted.rowcount == 1
        except sqlite3.Error:
            return False

    def release_preload(self, token):
        if self.db is None:
            return
        try:
            with self.db:
                self.db.execute("DELETE FROM previews WHERE key = 'preload' AND value = ?", (token,))
        except sqlite3.Error:
            pass
