"""Writer and sampling settings for the styles shown in the Inkscape dialog."""

from typing import NamedTuple


class StylePreset(NamedTuple):
    name: str
    writer: str
    temperature: float
    seed: int


PRESETS = {
    "simple-print": StylePreset("Simple Print", "qap4n", 0.0, 0),
    "dense-print": StylePreset("Dense Print", "slc6v", 0.0, 0),
    "basic-cursive": StylePreset("Basic Cursive", "z5mpi", 0.0, 0),
    "intense-cursive": StylePreset("Intense Cursive", "7e381", 0.0, 0),
}
