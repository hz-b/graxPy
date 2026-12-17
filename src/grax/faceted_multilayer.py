"""Exact lateral cuts and period-aligned depth sampling for conformal gratings."""

from __future__ import annotations

import math

import numpy as np

from .materials import resolve_refractive_index
from .stacks import MultilayerStack

try:
    from numba import njit
except ImportError:
    njit = None


def _facet_crossings(x, heights, interfaces, indices, z):
    """Walk interfaces in x order, visiting only those crossed by each facet."""
    capacity = (len(x) - 1) * len(interfaces)
    cuts = np.empty(capacity)
    left = np.empty(capacity, dtype=np.complex128)
    count = 0
    layer = np.searchsorted(interfaces, z - heights[0], side="right")
    for i in range(len(x) - 1):
        end = np.searchsorted(interfaces, z - heights[i + 1], side="right")
        if layer == end:
            continue
        # A vertical wall crosses all intervening films at a single x.
        if x[i] == x[i + 1]:
            if indices[layer] != indices[end]:
                cuts[count] = x[i]
                left[count] = indices[layer]
                count += 1
            layer = end
            continue
        step = 1 if end > layer else -1
        while layer != end:
            if indices[layer] != indices[layer + step]:
                boundary = min(layer, layer + step)
                fraction = (z - interfaces[boundary] - heights[i]) / (heights[i + 1] - heights[i])
                cuts[count] = x[i] + fraction * (x[i + 1] - x[i])
                left[count] = indices[layer]
                count += 1
            layer += step
    # Retain only the crossings, not the scratch space for the full stack.
    return cuts[:count].copy(), left[:count].copy(), indices[layer]


if njit is not None:
    _facet_crossings = njit(cache=True)(_facet_crossings)


def _facet_cut(x, heights, interfaces, indices, z):
    """Return one texture at a slab midpoint away from all facet vertices."""
    cuts, left, index = _facet_crossings(x, heights, interfaces, indices, z)
    return [cuts, left] if len(cuts) else complex(index)


def faceted_textures(
    points: tuple[np.ndarray, np.ndarray],
    stack: MultilayerStack,
    energy: float,
    incident: complex,
    dz: float,
    base: float,
    total_height: float,
) -> tuple[list[object], tuple[np.ndarray, np.ndarray]]:
    """Build the end regions and one interior period in substrate-first order."""
    x, heights = points
    # Between successive corner heights vertical walls have an invariant
    # cross-section. One slab is exact, regardless of the requested step.
    vertical = np.all((np.diff(x) == 0) | (np.diff(heights) == 0))
    depth = float(np.max(heights))
    pitch = stack.d_period_nm
    end = pitch * stack.n_bilayers
    bottom, top = stack.bilayer_materials_bottom_up
    first_width, _ = stack.bilayer_thicknesses_bottom_up
    substrate, lower, upper = (
        resolve_refractive_index(material, energy)
        for material in (stack.substrate_material, bottom, top)
    )
    starts = np.arange(stack.n_bilayers) * pitch
    interfaces = np.append(np.column_stack((starts, starts + first_width)).ravel(), end)
    media = [substrate] + [lower, upper] * stack.n_bilayers
    if stack.top_cap_material is not None and stack.top_cap_thickness_nm > 0:
        interfaces = np.append(interfaces, end + stack.top_cap_thickness_nm)
        media.append(resolve_refractive_index(stack.top_cap_material, energy))
    indices = np.asarray([*media, incident], dtype=complex)
    textures: list[object] = [incident, substrate]

    # Split exactly at corners, including horizontal terraces and thin caps.
    corners = np.unique((interfaces[:, None] + heights).ravel())
    tolerance = 32 * np.finfo(float).eps * max(1.0, total_height)

    def section(lo, hi):
        rows = []
        bounds = np.r_[lo, corners[(corners > lo) & (corners < hi)], hi]
        start = lo
        for stop in bounds[1:]:
            if stop - start <= tolerance:
                continue
            count = 1 if vertical else max(1, math.ceil((stop - start - tolerance) / dz))
            width = (stop - start) / count
            for j in range(count):
                z = start + (j + 0.5) * width
                texture = _facet_cut(x, heights, interfaces, indices, z)
                rows.append((width, len(textures)))
                textures.append(texture)
            start = stop
        return rows

    # Once every lateral position is inside the coating, shifting by one
    # pitch leaves all materials unchanged. Keep a normal expanded profile
    # for callers that consume individual slices, reusing the texture IDs.
    transition = min(stack.n_bilayers, math.ceil(depth / pitch))
    rows = [(base, 1)]
    rows.extend(section(0.0, transition * pitch))
    repeats = stack.n_bilayers - transition
    if repeats:
        rows.extend(section(transition * pitch, (transition + 1) * pitch) * repeats)
    crest = interfaces[-1] + depth
    rows.extend(section(end, crest))
    if total_height > base + crest:
        rows.append((total_height - base - crest, 0))
    thickness, ids = zip(*reversed(rows), strict=True)
    return textures, (np.array([0.0, *thickness, 0.0]), np.array([0, *ids, 1]))
