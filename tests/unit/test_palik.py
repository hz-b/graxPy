"""Palik layout parsing and download, with made-up numbers only."""

from __future__ import annotations

import io

import numpy as np
import pytest

import grax
import grax.optical_tables as optical_tables
import grax.palik as palik

# Two columns pairs "n n k k", a hole in the first pair between 5 and 20 eV that
# the second pair fills, and a later block for the two rays of a crystal.
SYNTHETIC = """;UO made-up test data
;L  Energy[eV]  Wavelength[cm-1]  Wavelength[um]  n  n  k  k
  30. 1 0.04  0.91 -0.0001  0.11 -0.0001
  25. 1 0.05  0.92 -0.0001  0.12 -0.0001
  20. 1 0.06  0.93    0.80  0.13    0.40
  15. 1 0.08 -0.0001  0.81 -0.0001  0.41
  10. 1 0.12 -0.0001  0.82 -0.0001  0.42
   5. 1 0.25  1.10    0.83  0.20    0.43
   4. 1 0.31  1.20 -0.0001  0.21 -0.0001
    Some page heading
      eV  cm-1  um  no  ko  ne  ke
   3. 1 0.41  1.50  0.01  1.60  0.02
   2. 1 0.62  1.40  0.01  1.50  0.02
"""


@pytest.fixture(autouse=True)
def _no_registered_directories(monkeypatch):
    monkeypatch.setattr(optical_tables, "_extra_directories", [])


def test_data_sets_stay_separate_and_holes_are_not_bridged():
    ranges = [(label, e[0], e[-1]) for label, e, _, _ in palik.parse_palik(SYNTHETIC)]
    assert ranges == [
        ("column 1", 4.0, 5.0),
        ("column 1", 20.0, 30.0),
        ("column 2", 5.0, 20.0),
        ("column 3, ordinary ray", 2.0, 3.0),
        ("column 4, extraordinary ray", 2.0, 3.0),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "1 2 3 4 5\n",
        ";L Energy[eV] Wavelength[cm-1] Wavelength[um] n e1\n 1 2 3 4 5\n",
        ";L Energy[eV] Wavelength[cm-1] Wavelength[um] n n\n 1 2 3 4 5\n",
        ";L Energy[eV] Wavelength[cm-1] Wavelength[um] n k\n 1 2 3 4\n",
    ],
)
def test_unrecognised_layouts_are_refused(text):
    with pytest.raises(ValueError, match="Unrecognised"):
        palik.parse_palik(text)


def test_fetch_stores_tables_in_the_chosen_folder(tmp_path, monkeypatch):
    requested = []

    def fake_urlopen(url, timeout):
        requested.append(url)
        return io.BytesIO(SYNTHETIC.encode("latin-1"))

    monkeypatch.setattr(palik, "urlopen", fake_urlopen)
    assert palik.main(["Al", "--data-dir", str(tmp_path)]) == 0
    assert requested == ["https://raw.githubusercontent.com/ulfgri/nk/master/palik/Al.nk"]
    tables = [table for table in grax.available_optical_tables("Al") if table.origin == "palik"]
    assert len(tables) == 5
    assert tables[0].id.startswith("palik-al-01-")
    assert np.all(tables[0].beta > 0)


def test_file_names_cannot_leave_the_palik_folder(tmp_path):
    with pytest.raises(ValueError, match="Invalid"):
        palik.fetch_palik("../secrets", tmp_path)


def test_misprinted_values_are_left_out_and_unpaired_columns_ignored():
    text = """;L Energy[eV] Wavelength[cm-1] Wavelength[um] n(o) k(o) kABS
 10. 1 0.1  0.90  0.10  9
  9. 1 0.1  0.91  l.1E-1  9
  8. 1 0.1  0.92  0.12  9
"""
    skipped = []
    ((_, energy, n, k),) = palik.parse_palik(text, unreadable=skipped)
    assert skipped == ["l.1E-1"]
    assert list(energy) == [8.0, 9.0, 10.0]
    assert k[1] == pytest.approx(0.11)  # Between its neighbours, not the misprint.


def test_downloaded_files_are_recognised_by_name(tmp_path, monkeypatch):
    assert {"Pt", "Al", "SiO2-a", "Si"} <= set(palik.PALIK_FILES)
    monkeypatch.setattr(palik, "urlopen", lambda url, timeout: io.BytesIO(SYNTHETIC.encode()))
    palik.fetch_palik("SiO2-a", tmp_path)
    assert palik.downloaded_palik_files(tmp_path) == {"SiO2-a"}
    assert "doi.org/10.1016" in grax.available_optical_tables("SiO2", directories=[tmp_path])[-1].source
