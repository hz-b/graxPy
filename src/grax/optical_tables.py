"""Tabulated optical constants beyond the packaged Henke scattering factors.

A table holds ``delta`` and ``beta`` against photon energy for one material, with
the convention ``n = 1 - delta + i beta``. Tables come from three places:

* ``shipped``: measured data distributed with grax,
* ``palik``: downloaded by the user with ``grax-fetch-palik``,
* ``user``: added with :func:`add_optical_table`.

All three use the same CSV file format::

    # id: al-rakic-1995
    # material: Al
    # title: Al, Rakic 1995
    # source: citation and URL
    # origin: shipped
    energy_eV,delta,beta
    ...
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import re
import tempfile

import numpy as np

SHIPPED_DIRECTORY = Path(__file__).resolve().parent / "optical_tables_data"
ORIGINS = ("shipped", "palik", "user")
HENKE = "henke"
COMBINE_SEPARATOR = "+"  # Joins the ids of combined tables.
HIDDEN_FILE = "hidden.txt"  # Ids of shipped tables a folder has deleted.
MAX_TABLE_ROWS = 200_000
HC_EV_NM = 1239.8419843320026

_TABLE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_extra_directories: list[Path] = []


@dataclass(frozen=True, eq=False, repr=False)
class OpticalTable:
    """Optical constants of one material from one source.

    Attributes:
        id: Stable identifier used to choose the table.
        material: Material name the table describes, such as ``"Al"``.
        title: Short human-readable name.
        origin: ``"shipped"``, ``"palik"`` or ``"user"``.
        energy_ev: Strictly increasing photon energies in electronvolts.
        delta: Refractive-index decrement at each energy.
        beta: Absorption index at each energy.
        source: Citation or provenance text.
    """

    id: str
    material: str
    title: str
    origin: str
    energy_ev: np.ndarray
    delta: np.ndarray
    beta: np.ndarray
    source: str = ""

    @property
    def energy_range_ev(self) -> tuple[float, float]:
        """Return the lowest and highest tabulated energy."""

        return float(self.energy_ev[0]), float(self.energy_ev[-1])

    @property
    def n(self) -> np.ndarray:
        """Return the refractive index at each energy."""

        return 1.0 - self.delta

    @property
    def k(self) -> np.ndarray:
        """Return the extinction coefficient at each energy."""

        return self.beta

    @property
    def digest(self) -> str:
        """Return a short hash of the numerical content."""

        return content_digest(self.energy_ev, self.delta, self.beta)

    def covers(self, energies_ev: object) -> bool:
        """Return whether every energy lies inside the tabulated range."""

        return not self.outside(energies_ev)

    def outside(self, energies_ev: object) -> list[float]:
        """Return the energies for which the table has no data."""

        return energies_outside(self.energy_range_ev, energies_ev)

    def refractive_index(self, photon_energy_ev: float) -> complex:
        """Interpolate the complex refractive index at one covered energy."""

        energy = float(photon_energy_ev)
        return complex(
            1.0 - np.interp(energy, self.energy_ev, self.delta),
            np.interp(energy, self.energy_ev, self.beta),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OpticalTable):
            return NotImplemented
        return self.id == other.id and self.digest == other.digest

    def __hash__(self) -> int:
        return hash((self.id, self.digest))

    def __repr__(self) -> str:
        return f"OpticalTable(id={self.id!r}, digest={self.digest!r})"


@dataclass(frozen=True, eq=False, repr=False)
class CombinedTable(OpticalTable):
    """Several tables of one material, used where no single one covers a run.

    Each energy is served by the first part, in order, that covers it. A part of
    ``None`` stands for the Henke data, which grax evaluates with the material
    density. ``energy_ev``, ``delta`` and ``beta`` only mark the outer limits.
    """

    parts: tuple[OpticalTable | None, ...] = ()
    part_ranges_ev: tuple[tuple[float, float], ...] = ()

    @property
    def digest(self) -> str:
        return hashlib.sha256(
            "|".join(HENKE if part is None else part.digest for part in self.parts).encode("ascii")
        ).hexdigest()[:12]

    @property
    def uses_henke(self) -> bool:
        """Return whether the Henke data serve part of the range."""

        return any(part is None for part in self.parts)

    def part_index(self, energy_ev: float) -> int | None:
        """Return which part serves an energy, or ``None`` when none does."""

        for index, energy_range in enumerate(self.part_ranges_ev):
            if not energies_outside(energy_range, energy_ev):
                return index
        return None

    def outside(self, energies_ev: object) -> list[float]:
        return [
            float(value)
            for value in np.atleast_1d(np.asarray(energies_ev, dtype=float))
            if self.part_index(value) is None
        ]

    def segments(self, energies_ev: object) -> list[tuple[int, tuple[float, float]]]:
        """Say which part serves which stretch of a run.

        Returns:
            ``(part index, (from, to))`` in order of energy.
        """

        energies = np.atleast_1d(np.asarray(energies_ev, dtype=float))
        low, high = float(energies.min()), float(energies.max())
        edges = {edge for pair in self.part_ranges_ev for edge in pair if low < edge < high}
        points = sorted({low, high, *edges})
        segments: list[tuple[int, tuple[float, float]]] = []
        for start, stop in zip(points, points[1:] or points):
            index = self.part_index(0.5 * (start + stop))
            if index is None:
                continue
            if segments and segments[-1][0] == index and segments[-1][1][1] == start:
                segments[-1] = (index, (segments[-1][1][0], stop))
            else:
                segments.append((index, (start, stop)))
        return segments

    def refractive_index(self, photon_energy_ev: float) -> complex:
        raise TypeError("A combined table is evaluated through MaterialSpec.")


def combine_tables(
    material: str,
    parts: list[tuple[str, tuple[float, float], OpticalTable | None]],
) -> CombinedTable:
    """Combine ``(id, range, table)`` parts, the preferred one first.

    The table of the Henke part is ``None``.
    """

    ranges = tuple(energy_range for _, energy_range, _ in parts)
    return CombinedTable(
        id=COMBINE_SEPARATOR.join(part_id for part_id, _, _ in parts),
        material=material,
        title=" + ".join("Henke" if table is None else table.title for _, _, table in parts),
        origin="combined",
        energy_ev=np.array([min(low for low, _ in ranges), max(high for _, high in ranges)]),
        delta=np.zeros(2),
        beta=np.zeros(2),
        parts=tuple(table for _, _, table in parts),
        part_ranges_ev=ranges,
    )


def energies_outside(energy_range_ev: tuple[float, float], energies_ev: object) -> list[float]:
    """Return the energies that fall outside a closed energy range.

    A relative tolerance of 2e-5 keeps nominal end points inside: tables given as
    rounded wavelengths end at, say, 39.9997 eV where 40 eV is meant.
    """

    low, high = energy_range_ev
    energies = np.atleast_1d(np.asarray(energies_ev, dtype=float))
    outside = (energies < low * (1.0 - 2e-5)) | (energies > high * (1.0 + 2e-5))
    return [float(value) for value in energies[outside]]


def add_optical_table_directory(directory: str | Path) -> None:
    """Make the tables stored in a directory available in this process."""

    path = Path(directory).resolve()
    if path not in _extra_directories:
        _extra_directories.append(path)


def available_optical_tables(
    material: str | None = None,
    *,
    directories: list[str | Path] | None = None,
) -> tuple[OpticalTable, ...]:
    """List tables, shipped ones first.

    Args:
        material: Only return tables for this material name.
        directories: Directories to search besides the shipped data. Defaults to
            those registered with :func:`add_optical_table_directory`.
    """

    searched = _extra_directories if directories is None else [Path(path) for path in directories]
    hidden = set().union(*(_hidden_ids(folder) for folder in searched)) if searched else set()
    tables: dict[str, OpticalTable] = {}
    for directory in [SHIPPED_DIRECTORY, *searched]:
        for path in sorted(Path(directory).glob("*.csv")):
            try:
                table = load_optical_table(path)
            except (OSError, ValueError):
                continue
            if table.origin == "shipped" and table.id in hidden:
                continue
            tables.setdefault(table.id, table)
    wanted = None if material is None else material_key(material)
    return tuple(
        sorted(
            (table for table in tables.values() if wanted is None or material_key(table.material) == wanted),
            key=lambda table: (ORIGINS.index(table.origin), table.id),
        )
    )


def get_optical_table(
    table_id: str,
    *,
    directories: list[str | Path] | None = None,
) -> OpticalTable:
    """Return one table by id.

    Raises:
        ValueError: If no table has this id.
    """

    for table in available_optical_tables(directories=directories):
        if table.id == table_id:
            return table
    raise ValueError(f"No optical table with id {table_id!r} is available.")


def load_optical_table(path: str | Path) -> OpticalTable:
    """Load one table file in the grax CSV format."""

    resolved = Path(path)
    return _load_cached(resolved, resolved.stat().st_mtime_ns)


def add_optical_table(
    source_file: str | Path,
    material: str,
    directory: str | Path,
    *,
    title: str | None = None,
    source: str = "",
) -> OpticalTable:
    """Read a text file of optical constants and store it as a table.

    The file needs a header line naming the columns: ``energy_eV``,
    ``wavelength_nm`` or ``wavelength_um``, followed by ``n`` and ``k`` or
    ``delta`` and ``beta``. Columns are separated by commas, tabs or spaces, and
    lines starting with ``#`` or ``;`` are ignored.

    Args:
        source_file: File to read.
        material: Material name the data describes.
        directory: Folder that receives the stored table. It is registered for
            this process.
        title: Display name. Defaults to the material and file name.
        source: Citation or provenance text.

    Returns:
        The stored table.
    """

    path = Path(source_file)
    energy, delta, beta = parse_optical_constants(path.read_text(encoding="utf-8-sig"))
    return save_optical_table(
        directory,
        material=material,
        energy_ev=energy,
        delta=delta,
        beta=beta,
        title=title or f"{material.strip()}, {path.stem}",
        source=source,
        origin="user",
    )


def save_optical_table(
    directory: str | Path,
    *,
    material: str,
    energy_ev: object,
    delta: object,
    beta: object,
    title: str,
    source: str = "",
    origin: str = "user",
    table_id: str | None = None,
) -> OpticalTable:
    """Validate arrays and write them as a table file.

    The default id ends in a hash of the data, so an id never changes meaning.
    """

    name = material.strip()
    if not name:
        raise ValueError("A material name is required.")
    if origin not in ORIGINS:
        raise ValueError(f"Unknown table origin {origin!r}.")
    energy, delta_values, beta_values = _validated_arrays(energy_ev, delta, beta)
    if table_id is None:
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "material"
        table_id = f"{origin}-{slug}-{content_digest(energy, delta_values, beta_values)}"
    if not _TABLE_ID_PATTERN.match(table_id):
        raise ValueError(f"Invalid optical table id {table_id!r}.")

    header = {
        "id": table_id,
        "material": name,
        "title": title,
        "source": source,
        "origin": origin,
    }
    lines = [f"# {key}: {' '.join(str(value).split())}" for key, value in header.items()]
    lines.append("energy_eV,delta,beta")
    lines.extend(
        f"{e:.10g},{d:.10g},{b:.10g}" for e, d, b in zip(energy, delta_values, beta_values)
    )
    folder = Path(directory)
    target = folder / f"{table_id}.csv"
    _write_atomically(target, "\n".join(lines) + "\n")
    add_optical_table_directory(folder)
    return load_optical_table(target)


def remove_optical_table(table_id: str, directory: str | Path) -> None:
    """Delete one table as seen through a directory.

    A downloaded or user table is deleted from the directory. A shipped table
    stays in grax: the directory records that it is deleted, which
    :func:`restore_optical_table` undoes.
    """

    if not _TABLE_ID_PATTERN.match(table_id):
        raise ValueError(f"Invalid optical table id {table_id!r}.")
    if Path(directory).resolve() == SHIPPED_DIRECTORY:
        raise ValueError("Shipped optical tables cannot be removed from grax itself.")
    if (SHIPPED_DIRECTORY / f"{table_id}.csv").is_file():
        _write_hidden_ids(directory, _hidden_ids(directory) | {table_id})
        add_optical_table_directory(directory)
        return
    path = Path(directory) / f"{table_id}.csv"
    if not path.is_file():
        raise ValueError(f"No optical table with id {table_id!r} is stored there.")
    path.unlink()


def restore_optical_table(table_id: str, directory: str | Path) -> None:
    """Bring back a shipped table that was deleted through a directory."""

    hidden = _hidden_ids(directory)
    if table_id not in hidden:
        raise ValueError(f"The optical table {table_id!r} is not deleted there.")
    _write_hidden_ids(directory, hidden - {table_id})


def hidden_optical_tables(directory: str | Path) -> tuple[OpticalTable, ...]:
    """Return the shipped tables deleted through a directory."""

    hidden = _hidden_ids(directory)
    return tuple(
        table for table in available_optical_tables(directories=[]) if table.id in hidden
    )


def _hidden_ids(directory: str | Path) -> set[str]:
    try:
        return set((Path(directory) / HIDDEN_FILE).read_text(encoding="utf-8").split())
    except FileNotFoundError:
        return set()


def _write_hidden_ids(directory: str | Path, ids: set[str]) -> None:
    _write_atomically(
        Path(directory) / HIDDEN_FILE, "".join(f"{table_id}\n" for table_id in sorted(ids))
    )


def _write_atomically(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        stream.write(text)
    os.chmod(temporary, 0o644)  # mkstemp creates the file private to its owner.
    os.replace(temporary, target)


def install_optical_table(table_file: str | Path, directory: str | Path) -> OpticalTable:
    """Copy a stored table, for example from another computer, into a directory.

    Args:
        table_file: A downloaded or user table in the grax CSV format, named
            ``<table id>.csv``.
        directory: Folder that receives it. A table with the same id that is
            already there is kept.

    Raises:
        ValueError: If the file is not such a table.
    """

    path = Path(table_file)
    table = load_optical_table(path)
    if table.origin == "shipped" or table.id != path.stem:
        raise ValueError(f"{path.name} is not a downloaded or user optical table.")
    target = Path(directory) / f"{table.id}.csv"
    if not target.exists():
        save_optical_table(
            directory,
            material=table.material,
            energy_ev=table.energy_ev,
            delta=table.delta,
            beta=table.beta,
            title=table.title,
            source=table.source,
            origin=table.origin,
            table_id=table.id,
        )
    return table


def material_key(material: str) -> str:
    """Return the name under which tables and choices for a material are filed."""

    stripped = str(material).strip()
    if stripped.isalpha() and len(stripped) <= 2:
        return stripped[:1].upper() + stripped[1:].lower()
    return stripped


def parse_optical_constants(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse energy or wavelength columns with ``n, k`` or ``delta, beta``.

    Returns:
        Energy in eV, delta and beta, sorted by increasing energy.

    Raises:
        ValueError: If the header or the data cannot be understood.
    """

    columns: list[str] | None = None
    rows: list[list[float]] = []
    for number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith(("#", ";")):
            continue
        parts = [part for part in re.split(r"[,;\s]+", line) if part]
        if columns is None:
            columns = _header_columns(parts)
            if columns is None and _all_numbers(parts):
                break
            continue
        try:
            values = [float(part) for part in parts[:3]]
        except ValueError:
            raise ValueError(f"Line {number} contains a value that is not a number.") from None
        if len(values) != 3:
            raise ValueError(f"Line {number} needs three columns.")
        rows.append(values)
        if len(rows) > MAX_TABLE_ROWS:
            raise ValueError(f"The table has more than {MAX_TABLE_ROWS} rows.")

    if columns is None:
        raise ValueError(
            "No header line was found. Name the columns, for example 'energy_eV,n,k' "
            "or 'wavelength_nm,delta,beta'."
        )
    if not rows:
        raise ValueError("The table has no data rows.")
    data = np.asarray(rows, dtype=float)
    abscissa, first, second = data[:, 0], data[:, 1], data[:, 2]
    if np.any(~np.isfinite(abscissa)) or np.any(abscissa <= 0):
        raise ValueError("Energies and wavelengths must be positive numbers.")
    if columns[0] == "wavelength_nm":
        abscissa = HC_EV_NM / abscissa
    elif columns[0] == "wavelength_um":
        abscissa = HC_EV_NM / (abscissa * 1000.0)
    if columns[1] == "n":
        if np.any(first <= 0):
            raise ValueError("The refractive index n must be positive.")
        first = 1.0 - first
    return _validated_arrays(abscissa, first, second)


def _header_columns(parts: list[str]) -> list[str] | None:
    """Return normalised column names when a split line is a recognised header."""

    names = {
        "energy_ev": "energy_ev",
        "energy(ev)": "energy_ev",
        "wavelength_nm": "wavelength_nm",
        "wavelength(nm)": "wavelength_nm",
        "wavelength_um": "wavelength_um",
        "wavelength(um)": "wavelength_um",
        "n": "n",
        "k": "k",
        "delta": "delta",
        "beta": "beta",
    }
    columns = [names.get(part.lower()) for part in parts]
    if len(columns) != 3 or columns[0] not in ("energy_ev", "wavelength_nm", "wavelength_um"):
        return None
    if columns[1:] not in (["n", "k"], ["delta", "beta"]):
        return None
    return columns


def _all_numbers(parts: list[str]) -> bool:
    """Return whether every part of a split line is a number."""

    try:
        [float(part) for part in parts]
    except ValueError:
        return False
    return True


def _validated_arrays(
    energy_ev: object,
    delta: object,
    beta: object,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Check table columns and sort them by energy."""

    arrays = [np.asarray(values, dtype=float) for values in (energy_ev, delta, beta)]
    if any(array.ndim != 1 for array in arrays) or len({len(array) for array in arrays}) != 1:
        raise ValueError("Energy, delta and beta must be columns of equal length.")
    if len(arrays[0]) < 2:
        raise ValueError("An optical table needs at least two energies.")
    if not all(np.all(np.isfinite(array)) for array in arrays):
        raise ValueError("The table contains values that are not finite.")
    order = np.argsort(arrays[0], kind="stable")
    energy, delta_values, beta_values = (array[order] for array in arrays)
    if energy[0] <= 0:
        raise ValueError("Energies must be positive.")
    if np.any(np.diff(energy) <= 0):
        raise ValueError("Each energy may appear only once.")
    if np.any(beta_values < 0):
        raise ValueError("k (beta) must not be negative.")
    return energy, delta_values, beta_values


def content_digest(*arrays: np.ndarray) -> str:
    """Return a short content hash, stable across a save and reload."""

    text = "\n".join(",".join(f"{value:.10g}" for value in array) for array in arrays)
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:12]


@lru_cache(maxsize=256)
def _load_cached(path: Path, modified_ns: int) -> OpticalTable:
    """Read one table file; the modification time invalidates the cache."""

    del modified_ns
    header: dict[str, str] = {}
    data_lines: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if raw_line.startswith("#"):
            key, separator, value = raw_line[1:].partition(":")
            if separator:
                header[key.strip()] = value.strip()
        else:
            data_lines.append(raw_line)
    energy, delta, beta = parse_optical_constants("\n".join(data_lines))
    missing = [key for key in ("id", "material", "origin") if not header.get(key)]
    if missing or header["origin"] not in ORIGINS or not _TABLE_ID_PATTERN.match(header["id"]):
        raise ValueError(f"{path.name} is not a grax optical table.")
    return OpticalTable(
        id=header["id"],
        material=header["material"],
        title=header.get("title") or header["id"],
        origin=header["origin"],
        source=header.get("source", ""),
        energy_ev=energy,
        delta=delta,
        beta=beta,
    )


__all__ = [
    "CombinedTable",
    "OpticalTable",
    "add_optical_table",
    "add_optical_table_directory",
    "available_optical_tables",
    "combine_tables",
    "get_optical_table",
    "hidden_optical_tables",
    "install_optical_table",
    "load_optical_table",
    "parse_optical_constants",
    "remove_optical_table",
    "restore_optical_table",
    "save_optical_table",
]
