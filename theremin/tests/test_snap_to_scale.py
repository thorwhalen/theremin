"""snap_to_scale gives the same notes as a linear nearest-note search."""

import numpy as np
import pytest
from tonal import scale_midi_notes

from theremin.audio import _scale_table, snap_to_scale


def _linear_snap(freq, scale):
    """The reference: rebuild the table and take the first closest note."""
    table = np.array(
        [
            440.0 * 2 ** ((12 * octave + st - 69) / 12)
            for octave in range(9)
            for st in scale_midi_notes(scale, midi_range=(0, 12))
        ]
    )
    return float(table[np.argmin(np.abs(table - freq))])


@pytest.mark.parametrize("scale", ["A penta", "C major", "B chromatic"])
def test_same_notes_as_linear_search(scale):
    table = np.array(_scale_table(scale))
    midpoints = (table[:-1] + table[1:]) / 2
    probes = np.concatenate(
        [
            table,
            midpoints,
            np.nextafter(midpoints, 0),
            np.nextafter(midpoints, np.inf),
            np.geomspace(1, 30000, 500),
            [-1.0, 0.0, np.inf, -np.inf, np.nan],
        ]
    )
    for freq in probes.tolist():
        assert snap_to_scale(freq, scale) == _linear_snap(freq, scale), freq


def test_exact_tie_takes_the_lower_note(monkeypatch):
    monkeypatch.setattr("theremin.audio._scale_table", lambda scale: (100.0, 200.0))
    assert snap_to_scale(150.0) == 100.0


def test_table_is_built_once_per_scale():
    assert _scale_table("A penta") is _scale_table("A penta")
