"""Rigorous coupled-wave (modal) solver for 1D gratings.

Each finite layer is treated as z-invariant. Thin layers can use matrix
series directly, while thicker patterned layers use an eigendecomposition.
The resulting Dirichlet-to-Neumann blocks are cascaded by the shared
routine in :mod:`grax.solvers.common`, which also extracts the diffraction
efficiencies.

The differential-method solver in :mod:`grax.solvers.neviere` replaces only the
per-layer block construction; everything else is shared, so the two solvers can
be compared directly.
"""

from __future__ import annotations

import hashlib
import logging
from collections import Counter
from contextlib import nullcontext as _nullcontext
from math import factorial
from time import perf_counter

import numpy as np

from ..simulation._profiling import SolverProfiler
from .common import (
    ArrayLike,
    BoundaryBlockCache,
    EigenCache,
    Parameters,
    RepeatedLayers,
    Res1Result,
    Res2Result,
    Texture1D,
    _MAX_BASIS_SIZE,
    apply_optional_roughness,
    layer_field_operators,
    njit,
    prepare_layer_stack,
    solve_stack_from_layer_blocks,
)

logger = logging.getLogger(__name__)


def res2(
    aa: Res1Result,
    profile: tuple[ArrayLike, ArrayLike],
    parm: Parameters | None = None,
    *,
    roughness_sigma_nm: float | None = None,
    _profiler: SolverProfiler | None = None,
) -> Res2Result:
    """Solve the RCWA layer stack.

    Args:
        aa: Fourier-space texture data returned by :func:`grax.res1`.
        profile: Thickness and texture-index profile for one RCWA layer stack.
        parm: Optional solver parameters.
        roughness_sigma_nm: Optional rms interface roughness in nanometers. When
            provided, reflected and transmitted diffraction efficiencies are
            uniformly damped by a scalar Debye-Waller factor,
            ``exp(-(4*pi*sigma*sin(theta)/wavelength)^2)``. Here ``theta`` is
            the grazing incidence angle from the surface. This simple model
            reduces total intensity to mimic scattering losses; it does not
            alter geometry, RCWA matrices, diffraction amplitudes, or introduce
            stochastic rough surfaces.

    Returns:
        Reflected and transmitted diffraction results for incidence from top.
    """

    if roughness_sigma_nm is not None and roughness_sigma_nm < 0.0:
        raise ValueError("roughness_sigma_nm must be >= 0 when provided.")

    # Polarization comes from aa (set by res1); parm is ignored for polarization selection.
    polarization = aa.polarization
    n_top, n_bottom, layers = prepare_layer_stack(aa, profile)

    with _profiler.record("res2_total") if _profiler is not None else _nullcontext():
        reflected, transmitted = _solve_modal_stack(
            wavelength=aa.wavelength,
            period=aa.period,
            orders=aa.orders,
            beta0=aa.beta0,
            n_top=n_top,
            n_bottom=n_bottom,
            polarization=polarization,
            layers=layers,
            _profiler=_profiler,
        )

    reflected, transmitted = apply_optional_roughness(
        reflected,
        transmitted,
        aa=aa,
        roughness_sigma_nm=roughness_sigma_nm,
    )

    return Res2Result(
        inc_top_reflected=reflected,
        inc_top_transmitted=transmitted,
    )


def _solve_te_stack(
    wavelength: float,
    period: float,
    orders: np.ndarray,
    beta0: float,
    n_top: complex,
    n_bottom: complex,
    layers: list[tuple[float, Texture1D]],
    *,
    _profiler: SolverProfiler | None = None,
):
    """Solve the 1D TE stack with modal layer blocks."""

    return _solve_modal_stack(
        wavelength=wavelength,
        period=period,
        orders=orders,
        beta0=beta0,
        n_top=n_top,
        n_bottom=n_bottom,
        polarization=1,
        layers=layers,
        _profiler=_profiler,
    )


def _solve_tm_stack(
    wavelength: float,
    period: float,
    orders: np.ndarray,
    beta0: float,
    n_top: complex,
    n_bottom: complex,
    layers: list[tuple[float, Texture1D]],
    *,
    _profiler: SolverProfiler | None = None,
):
    """Solve the 1D TM stack with modal layer blocks.

    Uses the inverse-permittivity convolution operator and TM boundary
    admittances. Only the layer operator and the semi-infinite derivatives
    differ from the TE path.
    """

    return _solve_modal_stack(
        wavelength=wavelength,
        period=period,
        orders=orders,
        beta0=beta0,
        n_top=n_top,
        n_bottom=n_bottom,
        polarization=-1,
        layers=layers,
        _profiler=_profiler,
    )


def _repeated_layers(layers: list[tuple[float, Texture1D]]) -> RepeatedLayers | None:
    """Find a long periodic interior using a frequent slice as an anchor.

    Only identical thicknesses and the very same Fourier textures qualify.
    A missed repeat simply takes the sequential path.
    """
    keys = [(d, id(t)) for d, t in reversed(layers)]
    if not keys:
        return None
    anchor, frequency = Counter(keys).most_common(1)[0]
    if frequency < 4:
        return None
    positions = [i for i, key in enumerate(keys) if key == anchor]
    mid = frequency // 2
    start = positions[mid - 1]
    size = positions[mid] - start
    stop = start + size
    while start > 0 and keys[start - 1] == keys[start + size - 1]:
        start -= 1
    while stop < len(keys) and keys[stop] == keys[stop - size]:
        stop += 1
    count = (stop - start) // size
    return RepeatedLayers(start, size, count) if count >= 4 else None


def _solve_modal_stack(
    *,
    wavelength: float,
    period: float,
    orders: np.ndarray,
    beta0: float,
    n_top: complex,
    n_bottom: complex,
    polarization: int,
    layers: list[tuple[float, Texture1D]],
    _profiler: SolverProfiler | None = None,
):
    """Solve one 1D stack using modal layer blocks."""

    # At a half-wave resonance the two boundary terms have poles that
    # cancel only in exact arithmetic. Insert an internal interface away
    # from the nodes so each slab has a well-conditioned boundary block.
    k0 = 2 * np.pi / wavelength
    kx = k0 * beta0 + 2 * np.pi * orders / period
    stable_layers = []
    for thickness, texture in layers:
        n = texture.homogeneous_index
        if n is not None:
            phase = thickness * np.sqrt((k0 * n)**2 - kx**2 + 0j)
            near_pole = (np.abs(phase.real) > 1) & (np.abs(phase.imag) < 1e-6)
            if np.any(np.abs(np.sin(phase.real[near_pole])) < 1e-6):
                first = thickness / np.sqrt(2.0)
                stable_layers.append((first, texture))
                thickness -= first
        stable_layers.append((thickness, texture))

    repeat = _repeated_layers(stable_layers)
    full_layers = stable_layers
    if repeat is not None:
        end = len(stable_layers) - repeat.start
        start = end - repeat.count * repeat.size
        stable_layers = stable_layers[:start] + stable_layers[end - repeat.size:]
        if _profiler is not None:
            _profiler.add_detail_count("periods_reused", repeat.count - 1)

    # A fine mesh may have hundreds of distinct slices. Retain dense
    # matrices only when the same texture occurs again in this stack.
    occurrences = Counter(id(texture) for _, texture in stable_layers)
    eigen_cache: EigenCache = {}
    boundary_block_cache: BoundaryBlockCache = {}

    def layer_block_fn(**kwargs: object) -> np.ndarray:
        repeated = occurrences[id(kwargs["texture"])] > 1
        return _layer_boundary_block(
            eigen_cache=eigen_cache if repeated else {},
            boundary_block_cache=boundary_block_cache if repeated else {},
            **kwargs,  # type: ignore[arg-type]
        )

    def solve(stack, repeated):
        return solve_stack_from_layer_blocks(
            wavelength=wavelength, period=period, orders=orders, beta0=beta0,
            n_top=n_top, n_bottom=n_bottom, polarization=polarization,
            layers=stack, layer_block_fn=layer_block_fn, repeat=repeated, _profiler=_profiler,
        )

    try:
        return solve(stable_layers, repeat)
    except (np.linalg.LinAlgError, ValueError):
        if repeat is None:
            raise
        # A finite period may have a pole even when the loaded stack is regular.
        return solve(full_layers, None)



def _layer_boundary_block(
    *,
    thickness: float,
    texture: Texture1D,
    orders: np.ndarray,
    k0: float,
    kx: np.ndarray,
    kx_matrix_sq: np.ndarray,
    polarization: int = 1,
    eigen_cache: EigenCache,
    boundary_block_cache: BoundaryBlockCache,
    _profiler: SolverProfiler | None = None,
) -> np.ndarray:
    """Return the interface-response block for one finite RCWA layer."""

    basis_size = len(orders)
    logger.debug(f"  _layer_boundary_block: thickness={thickness:.4f} nm, basis_size={basis_size}")

    if basis_size > _MAX_BASIS_SIZE:
        raise ValueError(f"Fourier orders too large: {basis_size} modes. "
                        "Try reducing fourier_orders to 50 or less.")

    # Both caches live for one stack, with fixed orders, angle and polarization.
    cache_key = texture.signature
    boundary_cache_key = (cache_key, float(thickness))
    cached_block = boundary_block_cache.get(boundary_cache_key)
    if cached_block is not None:
        if _profiler is not None:
            _profiler.add_detail_count("layer_boundary_block_cache_hits", 1)
        return cached_block
    if _profiler is not None:
        _profiler.add_detail_count("layer_boundary_block_cache_misses", 1)

    # In a uniform slab each Fourier order is already an independent mode.
    if texture.homogeneous_index is not None:
        epsilon = texture.homogeneous_index ** 2
        q_squared = kx**2 - k0**2 * epsilon
        if not np.isfinite(q_squared).all():
            raise ValueError("Layer operator contains NaN/Inf values")
        q = np.sqrt(q_squared + 0j)
        scale = 1 / epsilon if polarization == -1 else 1
        admittance = scale * _modal_q_coth(q, thickness)
        coupling = scale * _modal_q_csch(q, thickness)
        block = np.zeros((2 * basis_size, 2 * basis_size), dtype=complex)
        idx = np.arange(basis_size)
        lower = idx + basis_size
        block[idx, idx] = -admittance
        block[idx, lower] = coupling
        block[lower, idx] = -coupling
        block[lower, lower] = admittance
        boundary_block_cache[boundary_cache_key] = block
        return block

    with _profiler.record("layer_operator_build") if _profiler is not None else _nullcontext():
        operators = layer_field_operators(
            texture=texture,
            orders=orders,
            k0=k0,
            kx=kx,
            kx_matrix_sq=kx_matrix_sq,
            polarization=polarization,
        )
        operator = operators.operator
        inv_epsilon_conv_tm = operators.inv_epsilon_conv

    if _profiler is not None:
        operator_key = hashlib.sha1(operator.tobytes()).hexdigest()
        _profiler.add_unique_value("layer_operator_unique", operator_key)
        _profiler.add_detail_count("layer_operator_rows_total", int(operator.shape[0]))
        _profiler.add_detail_count("layer_operator_cols_total", int(operator.shape[1]))
        _profiler.add_detail_count("layer_operator_calls", 1)
        _profiler.update_detail_peak("layer_operator_rows_peak", float(operator.shape[0]))
        _profiler.update_detail_peak("layer_operator_cols_peak", float(operator.shape[1]))
    direct = None
    # A symmetric basis with 10 orders on either side has 21 modes.
    if basis_size >= 21:
        with _profiler.record("layer_direct_matrices") if _profiler is not None else _nullcontext():
            direct = _thin_layer_matrices(operator, thickness)
    if direct is not None:
        admittance, coupling = direct
        if _profiler is not None:
            _profiler.add_detail_count("layer_direct_matrix_calls", 1)
    else:
        if cache_key in eigen_cache:
            eigenvalues, eigenvectors = eigen_cache[cache_key]
            if _profiler is not None:
                _profiler.add_detail_count("layer_eigensolve_cache_hits", 1)
        else:
            if _profiler is not None:
                _profiler.add_detail_count("layer_eigensolve_cache_misses", 1)
            with _profiler.record("layer_eigensolve") if _profiler is not None else _nullcontext():
                t0 = perf_counter() if _profiler is not None else None
                eigenvalues, eigenvectors = np.linalg.eig(operator)
                if _profiler is not None and t0 is not None:
                    _profiler.add_detail_timing("layer_eigensolve_call", perf_counter() - t0)
            eigen_cache[cache_key] = (eigenvalues, eigenvectors)
        if _profiler is not None:
            _profiler.increment("layer_eigensolve_calls")

        with _profiler.record("layer_modal_values") if _profiler is not None else _nullcontext():
            q_values = np.sqrt(eigenvalues + 0j)
            q_coth = _modal_q_coth(q_values, thickness)
            q_csch = _modal_q_csch(q_values, thickness)
        with _profiler.record("layer_modal_matrices") if _profiler is not None else _nullcontext():
            t0 = perf_counter() if _profiler is not None else None
            admittance, coupling = _modal_function_matrices(eigenvectors, q_coth, q_csch)
            if _profiler is not None and t0 is not None:
                _profiler.add_detail_timing("layer_modal_matrices_call", perf_counter() - t0)
                _profiler.add_detail_count("layer_modal_matrices_calls", 1)
    with _profiler.record("layer_block_assembly") if _profiler is not None else _nullcontext():
        if polarization == -1 and inv_epsilon_conv_tm is not None:
            # TM: block tracks [H; E_x] where E_x = [1/eps] @ dH/dz
            admittance = inv_epsilon_conv_tm @ admittance
            coupling = inv_epsilon_conv_tm @ coupling
        block = np.empty((2 * basis_size, 2 * basis_size), dtype=complex)
        block[:basis_size, :basis_size] = -admittance
        block[:basis_size, basis_size:] = coupling
        block[basis_size:, :basis_size] = -coupling
        block[basis_size:, basis_size:] = admittance
    boundary_block_cache[boundary_cache_key] = block
    return block


def _thin_polynomials(x, x2):
    """Fuse elementwise terms while leaving matrix products to BLAS."""
    p = x2 * (2 / 93555) - x * (1 / 4725)
    q = x * (127 / 604800) - x2 * (73 / 3421440)
    return p, q


def _thin_quotients(x, x2, a, b):
    """Add the low-order terms of the two thin-layer series."""
    return x * (1 / 3) - x2 * (1 / 45) + a, -x * (1 / 6) + x2 * (7 / 360) + b


if njit is not None:
    _thin_polynomials = njit(cache=True)(_thin_polynomials)
    _thin_quotients = njit(cache=True)(_thin_quotients)


def _thin_layer_matrices(
    operator: np.ndarray, thickness: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Evaluate the two modal functions without diagonalizing a thin layer.

    For X = d² A, C = cosh(sqrt(X)), S = sinh(sqrt(X))/sqrt(X),
    the boundary matrices are S^-1 [C, I] / d. Both series are entire.
    At ||X||_inf <= 1 the degree-9 tail of C is below 5e-19 and
    ||S - I||_inf <= sinh(1) - 1, so the solve is well conditioned.
    """
    x = operator * thickness**2
    norm = np.linalg.norm(x, ord=np.inf)
    if not np.isfinite(norm) or norm > 1:
        return None

    # At very fine z resolution evaluate the quotients directly. Their
    # degree-5 tails are bounded by 4*r**6/(1-r), r = ||X|| / pi²,
    # from the partial fractions of coth and csch.
    if norm <= 0.01:
        x2 = x @ x
        x3 = x2 @ x
        p, q = _thin_polynomials(x, x2)
        p.flat[::len(x) + 1] += 2 / 945
        q.flat[::len(x) + 1] -= 31 / 15120
        a, b = _thin_quotients(x, x2, x3 @ p, x3 @ q)
        a.flat[::len(x) + 1] += 1
        b.flat[::len(x) + 1] += 1
        return a / thickness, b / thickness

    identity = np.eye(len(x), dtype=complex)
    c = identity.copy()
    s = identity.copy()
    power = x
    for k in range(1, 10):
        c += power * (1 / factorial(2 * k))
        s += power * (1 / factorial(2 * k + 1))
        if k < 9:
            power = power @ x
    solved = np.linalg.solve(s, np.hstack((c, identity))) / thickness
    return solved[:, :len(x)], solved[:, len(x):]


def _modal_q_coth(q_values: np.ndarray, thickness: float) -> np.ndarray:
    """Return modal ``q / tanh(q * thickness)`` with a small-argument limit."""

    argument = q_values * thickness
    values = np.empty_like(q_values, dtype=complex)
    small = np.abs(argument) < 1e-8
    values[small] = (1.0 / thickness) + (q_values[small] ** 2 * thickness / 3.0)
    values[~small] = q_values[~small] / np.tanh(argument[~small])
    return values


def _modal_q_csch(q_values: np.ndarray, thickness: float) -> np.ndarray:
    """Return modal ``q / sinh(q * thickness)`` with a small-argument limit."""

    argument = q_values * thickness
    values = np.empty_like(q_values, dtype=complex)
    small = np.abs(argument) < 1e-8
    values[small] = (1.0 / thickness) - (q_values[small] ** 2 * thickness / 6.0)
    values[~small] = q_values[~small] / np.sinh(argument[~small])
    return values


def _modal_function_matrix(
    eigenvectors: np.ndarray,
    modal_values: np.ndarray,
) -> np.ndarray:
    """Return ``V @ diag(modal_values) @ V^-1`` without forming ``V^-1``."""

    left_factor = eigenvectors * modal_values[np.newaxis, :]
    result = np.linalg.solve(eigenvectors.T, left_factor.T).T
    if np.any(np.isnan(result)) or np.any(np.isinf(result)):
        raise ValueError("Modal layer function produced NaN/Inf values")
    return result


def _modal_function_matrices(
    eigenvectors: np.ndarray,
    first_modal_values: np.ndarray,
    second_modal_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return two ``V @ diag(m) @ V^-1`` matrices from one shared solve."""

    first_left_factor = eigenvectors * first_modal_values[np.newaxis, :]
    second_left_factor = eigenvectors * second_modal_values[np.newaxis, :]
    stacked_rhs = np.hstack((first_left_factor.T, second_left_factor.T))
    solved = np.linalg.solve(eigenvectors.T, stacked_rhs)
    split_index = eigenvectors.shape[0]
    first_result = solved[:, :split_index].T
    second_result = solved[:, split_index:].T
    if not np.isfinite(solved).all():
        raise ValueError("Modal layer function produced NaN/Inf values")
    return first_result, second_result
