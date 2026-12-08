"""Download Palik optical constants onto the user's own computer.

grax does not distribute these data. The files come from
https://github.com/ulfgri/nk and carry the copyright notice of the Optical
Society of America for tables from E. D. Palik, *Handbook of Optical Constants
of Solids*. This module fetches a file on request and stores it as grax tables
on the machine that asked for it.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np

from .optical_tables import OpticalTable, content_digest, save_optical_table

PALIK_URL = "https://raw.githubusercontent.com/ulfgri/nk/master/palik/{name}.nk"
PALIK_CITATION = (
    "E. D. Palik (ed.), Handbook of Optical Constants of Solids, Academic Press (1985)."
)
PALIK_DOI = "10.1016/C2009-0-20920-2"  # Volume I.
PALIK_DOI_URL = f"https://doi.org/{PALIK_DOI}"
PALIK_NOTICE = (
    "Palik data: copyright (c) the Optical Society of America and Academic Press. "
    "grax does not distribute it; check that you may use it."
)
# Files of the collection that grax can read, as checked in December 2026.
PALIK_FILES: tuple[str, ...] = tuple("""
Ag Al Al09Ga90 Al14Ga86 Al18Ga82 Al19Ga80 Al2O3-A Al2O3-AP Al31Ga68 Al36Ga64 Al3Ga7As Al41Ga58
Al44Ga56 Al49Ga50 Al54Ga46 Al59Ga41 Al70Ga30 Al80Ga19 AlAs AlON AlSb As2S3-m As2S3-v As2Se3-m
As2Se3-v Au BaTiO3 Be BeO-cer C-diamon C-FILM C-graphi C2H4-pol CaF2 CdS-h CdS-poly CdSe CdTe
Co-c Co-h Cr CsI Cu Cu2O CuO Fe GaAs GaP GaSb Ge H2O Hg Hg09Cd91 Hg14Cd86 Hg24Cd76 Hg55Cd44
Hg55Cd45 Hg57Cd43 Hg71Cd29 Hg79Cd20 Hg80Cd20 HgTe InAs InP InSb Ir K KBr KCl Li LiF LiNbO3 MgF2
MgO Mo Na NaCl NaF Nb Ni Os Pb79Sn21 Pb83Sn17 Pb8Sn2Te Pb91Sn09 Pb9Sn1Te PbS PbSe PbTe Pd Pt Rh
Se Si Si-a Si25Ge75 Si3N4 Si50Ge50 Si80Ge20 SiC-6H SiO SiO2-a SiO2-t SnTe SrTiO3 Ta Te ThF4 TiC
TiN TiO2 V VC VN W Y2O3 ZnS-c ZnS-h ZnS-ir ZnSe-c ZnSe-IR ZnTe
""".split())
_MAX_BYTES = 2 * 1024 * 1024
_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")
_MISSING = -0.0001
# Neighbouring samples further apart than this in energy ratio, with other rows
# of the file between them, are a hole in a data set rather than coarse sampling.
_GAP_RATIO = 1.25


def parse_palik(
    text: str,
    *,
    unreadable: list[str] | None = None,
) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Split a Palik ``.nk`` file into gap-free data sets.

    A column line (``;L ...``, or ``eV cm-1 um ...`` for a later block) names the
    values after energy, wavenumber and wavelength. In each block the first ``n``
    column pairs with the first ``k`` column, and so on; a column without a
    partner is not used. -0.0001 marks a missing value, and a misprinted number
    (a letter ``l`` for ``1``, for example) is treated as missing rather than
    guessed. Data sets are never merged, and values are never interpolated
    across a hole.

    Args:
        text: Content of the file.
        unreadable: Receives the misprinted values that were left out.

    Returns:
        ``(label, energy_eV, n, k)`` for every usable data set, in file order.

    Raises:
        ValueError: If the layout is not the expected one.
    """

    datasets = []
    pair_number = 0
    for columns, rows in _blocks(text, [] if unreadable is None else unreadable):
        data = np.asarray(rows)
        data = data[data[:, 0] > 0]
        data = data[np.argsort(data[:, 0], kind="stable")]
        all_energies = np.unique(data[:, 0])
        n_columns = [(index + 3, name) for index, name in enumerate(columns) if name.startswith("n")]
        k_columns = [index + 3 for index, name in enumerate(columns) if name.startswith("k")]
        for (n_column, n_name), k_column in zip(n_columns, k_columns):
            pair_number += 1
            ray = {"no": ", ordinary ray", "ne": ", extraordinary ray"}.get(n_name, "")
            for n_energy, n_values in _segments(data, n_column, all_energies):
                for k_energy, k_values in _segments(data, k_column, all_energies):
                    low = max(n_energy[0], k_energy[0])
                    high = min(n_energy[-1], k_energy[-1])
                    if low >= high:
                        continue
                    energy = np.union1d(n_energy, k_energy)
                    energy = energy[(energy >= low) & (energy <= high)]
                    datasets.append(
                        (
                            f"column {pair_number}{ray}",
                            energy,
                            np.interp(energy, n_energy, n_values),
                            np.interp(energy, k_energy, k_values),
                        )
                    )
    if not datasets:
        raise ValueError("The Palik file holds no energy range with both n and k.")
    return datasets


def _number(token: str, unreadable: list[str]) -> float:
    """Return a value of a row, or the missing marker for a misprint."""

    try:
        return float(token)
    except ValueError:
        unreadable.append(token)
        return _MISSING


def _blocks(text: str, unreadable: list[str]) -> list[tuple[list[str], list[list[float]]]]:
    """Return ``(value column names, numeric rows)`` for every block of a file."""

    blocks: list[tuple[list[str], list[list[float]]]] = []
    for line in text.splitlines():
        stripped = line.strip()
        parts = stripped.split()
        if stripped.startswith(";L"):
            names = parts[1:]
        elif parts[:1] == ["eV"]:
            names = parts
        else:
            names = None
        if names is not None:
            # "n(o)" and "no" both mean the ordinary ray.
            columns = [re.sub(r"[()]", "", name.lower()) for name in names[3:]]
            if (
                not any(name.startswith("n") for name in columns)
                or not any(name.startswith("k") for name in columns)
                or not all(name.startswith(("n", "k")) for name in columns)
            ):
                raise ValueError("Unrecognised Palik file layout: expected n and k columns.")
            blocks.append((columns, []))
            continue
        if not stripped or stripped.startswith(";") or not (parts[0][0].isdigit() or parts[0][0] in "-."):
            continue  # Comments and the repeated page headings between blocks.
        if not blocks:
            raise ValueError("Unrecognised Palik file layout: no column line before the data.")
        columns, rows = blocks[-1]
        if len(parts) != len(columns) + 3:
            raise ValueError("Unrecognised Palik file layout: a row has the wrong number of columns.")
        rows.append([_number(part, unreadable) for part in parts])
    blocks = [(columns, rows) for columns, rows in blocks if rows]
    if not blocks:
        raise ValueError("Unrecognised Palik file layout: no data rows.")
    return blocks


def downloaded_palik_files(directory: str | Path) -> set[str]:
    """Return which of :data:`PALIK_FILES` already have tables in a folder."""

    stored = [path.stem for path in Path(directory).glob("palik-*.csv")]
    downloaded = set()
    for name in PALIK_FILES:
        pattern = re.compile(rf"palik-{re.escape(_slug(name))}-\d+-[0-9a-f]+")
        if any(pattern.fullmatch(table_id) for table_id in stored):
            downloaded.add(name)
    return downloaded


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def fetch_palik(
    name: str,
    directory: str | Path,
    *,
    material: str | None = None,
    timeout: float = 30.0,
) -> list[OpticalTable]:
    """Download one Palik file and store its data sets as tables.

    Args:
        name: File name without ``.nk``, such as ``"Al"`` or ``"SiO2-a"``.
        directory: Table folder that receives the data.
        material: Material name to file the tables under. Defaults to the part
            of ``name`` before the first ``-`` or ``_``.
        timeout: Download timeout in seconds.

    Returns:
        The stored tables.
    """

    if not _NAME_PATTERN.match(name):
        raise ValueError(f"Invalid Palik file name {name!r}.")
    url = PALIK_URL.format(name=quote(name))
    try:
        with urlopen(url, timeout=timeout) as response:  # noqa: S310 - fixed https URL
            content = response.read(_MAX_BYTES + 1)
    except HTTPError as error:
        if error.code != 404:
            raise
        raise ValueError(f"There is no Palik file named {name!r}. Names are case-sensitive.") from None
    if len(content) > _MAX_BYTES:
        raise ValueError("The downloaded file is unexpectedly large.")
    material_name = material or re.split(r"[-_]", name)[0]

    tables = []
    slug = _slug(name)
    unreadable: list[str] = []
    datasets = parse_palik(content.decode("latin-1"), unreadable=unreadable)
    note = f". {len(unreadable)} misprinted values in the file are left out" if unreadable else ""
    for number, (label, energy, n, k) in enumerate(datasets, start=1):
        # The number keeps the file's own order, so its main data set is preferred.
        table_id = f"palik-{slug}-{number:02d}-{content_digest(energy, 1.0 - n, k)}"
        tables.append(
            save_optical_table(
                directory,
                material=material_name,
                energy_ev=energy,
                delta=1.0 - n,
                beta=k,
                title=f"{material_name}, Palik {name} {label}",
                source=f"{PALIK_CITATION} {PALIK_DOI_URL}. (c) OSA. Downloaded from {url}{note}",
                origin="palik",
                table_id=table_id,
            )
        )
    return tables


def main(argv: list[str] | None = None) -> int:
    """Command line entry point ``grax-fetch-palik``."""

    parser = argparse.ArgumentParser(
        description="Download Palik optical constants for your own use.",
        epilog=PALIK_NOTICE,
    )
    parser.add_argument("names", nargs="+", help="file names without .nk, e.g. Al MgF2 SiO2-a")
    parser.add_argument(
        "--data-dir",
        default=".grax-web",
        help="grax-web database folder; tables go to its materials/ subfolder (default: %(default)s)",
    )
    arguments = parser.parse_args(argv)
    directory = Path(arguments.data_dir) / "materials"
    print(PALIK_NOTICE)
    print(f"In publications, cite: {PALIK_CITATION} {PALIK_DOI_URL}")
    failed = False
    for name in arguments.names:
        try:
            tables = fetch_palik(name, directory)
        except (OSError, ValueError) as error:
            print(f"{name}: {error}", file=sys.stderr)
            failed = True
            continue
        for table in tables:
            print(f"{table.id}: {table.title}")
    return 1 if failed else 0


def _segments(
    data: np.ndarray,
    column: int,
    all_energies: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the gap-free runs of one column as ``(energy, value)`` arrays."""

    present = ~np.isclose(data[:, column], _MISSING, rtol=0.0, atol=1e-12)
    energy, first = np.unique(data[present, 0], return_index=True)
    values = data[present, column][first]
    if len(energy) < 2:
        return []
    rows_between = np.searchsorted(all_energies, energy[1:]) - np.searchsorted(all_energies, energy[:-1]) - 1
    breaks = np.nonzero((energy[1:] / energy[:-1] > _GAP_RATIO) & (rows_between > 0))[0] + 1
    return [
        (part_energy, part_values)
        for part_energy, part_values in zip(np.split(energy, breaks), np.split(values, breaks))
        if len(part_energy) >= 2
    ]


if __name__ == "__main__":
    raise SystemExit(main())
