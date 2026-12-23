"""Locally periodic diffraction for parallel illumination of plane VLS gratings."""

from dataclasses import dataclass, replace

import numpy as np

from .gratings import ProfileGrating


@dataclass(frozen=True)
class VLS:
    """Groove density in lines/mm, x in mm from the optical center."""

    n0: float
    length_mm: float
    n1: float = 0.0
    n2: float = 0.0
    n3: float = 0.0
    n4: float = 0.0
    n5: float = 0.0
    n6: float = 0.0

    @property
    def normal_coefficients(self):
        """Ray-UI d1 through d6 in ascending powers of local z (graxPy x)."""
        return (self.n1, self.n2, self.n3, self.n4, self.n5, self.n6)

    @classmethod
    def from_ray_standard(cls, n0, length_mm, b2=0.0, b3=0.0, b4=0.0, b5=0.0, b6=0.0, b7=0.0):
        """Differentiate the RAY Standard groove count to obtain local density."""
        coefficients = (b2, b3, b4, b5, b6, b7)
        return cls(n0, length_mm, *(n0 * k * b for k, b in enumerate(coefficients, 2)))

    @classmethod
    def from_design(cls, n0, length_mm, *, entrance_mm, exit_mm, alpha_deg, energy_ev, order):
        """Design a plane grating for two real conjugates in the dispersion plane.

        Arms are in mm and alpha is measured from the surface normal. The
        signed order follows Ray-UI. Position increases along the incident
        beam projection. Expand both optical paths through seventh order
        to obtain the six nonconstant terms of the groove density.
        """
        from .optical_tables import HC_EV_NM

        if not np.isfinite([n0, entrance_mm, exit_mm, alpha_deg, energy_ev, order]).all():
            raise ValueError("VLS design inputs must be finite.")
        if min(n0, entrance_mm, exit_mm, energy_ev) <= 0:
            raise ValueError("Density, design arm lengths and energy must be positive.")
        if not 0 <= alpha_deg < 90:
            raise ValueError("Design incidence from the normal must be in [0°, 90°).")
        if order == 0 or int(order) != order:
            raise ValueError("Design diffraction order must be a nonzero integer.")
        q = order * n0 * HC_EV_NM / energy_ev / 1e6
        incident = np.sin(np.deg2rad(alpha_deg))
        outgoing = q - incident
        if not q or abs(outgoing) > 1:
            raise ValueError("The design order does not propagate at this energy and incidence.")

        def path_terms(sine, arm):
            # sqrt(1 + 2*sine*t + t²), t = position / arm. Match the
            # coefficients of the square to avoid finite differencing.
            c = [1.0, sine, (1.0 - sine * sine) / 2.0]
            for k in range(3, 8):
                c.append(-0.5 * sum(c[j] * c[k - j] for j in range(1, k)))
            return np.array(c[2:]) * (1.0 / arm) ** np.arange(1, 7)

        b = (path_terms(incident, entrance_mm) + path_terms(outgoing, exit_mm)) / q
        return cls.from_ray_standard(n0, length_mm, *map(float, b))

    @property
    def ray_standard(self):
        """Return B2 through B7 in Ray-UI parameter order."""
        return tuple(d / (k * self.n0) for k, d in enumerate(self.normal_coefficients, 2))

    def __post_init__(self):
        """Validate density over the entire physical aperture."""
        if (
            not np.isfinite([self.length_mm, self.n0, *self.normal_coefficients]).all()
            or self.length_mm <= 0
        ):
            raise ValueError("Use finite VLS coefficients and a positive grating length.")
        half = self.length_mm / 2
        # Check stationary points too, even when they fall between samples.
        roots = np.roots([i * d for i, d in enumerate(self.normal_coefficients, 1)][::-1])
        for x in [0.0, -half, half, *(r.real for r in roots if r.imag == 0 and abs(r.real) < half)]:
            self.density(x)

    def density(self, x):
        """Return the local groove density in lines/mm."""
        if not np.isfinite(x) or abs(x) > self.length_mm / 2:
            raise ValueError("Position outside the grating.")
        value = 0.0
        for coefficient in reversed(self.normal_coefficients):
            value = (value + coefficient) * x
        value += self.n0
        if not np.isfinite(value) or value <= 0:
            raise ValueError("VLS density must remain positive and finite across the grating.")
        return float(value)

    def at_position(self, grating, x_mm):
        """Rebuild the unit cell, including angle-dependent blaze depth."""
        if isinstance(grating, ProfileGrating):
            raise ValueError("VLS requires an analytical groove profile.")
        return replace(grating, period_lpermm=self.density(x_mm))

    def samples(
        self,
        mode,
        center=0.0,
        width=None,
        count=11,
        illumination="uniform",
        sigma=None,
        profile=None,
    ):
        """Return positions and normalized incident power weights (zero for a scan).

        profile is a pair of arrays of absolute positions and incident power/mm.
        Gaussian sigma is in surface mm, centered on the footprint.
        """
        self.density(center)
        if mode == "single":
            return np.array([center]), np.ones(1)
        width = self.length_mm if width is None else width
        if not 0 < width or abs(center) + width / 2 > self.length_mm / 2:
            raise ValueError("The footprint must have positive length and fit on the grating.")
        if not 2 <= count <= 501:
            raise ValueError("Choose 2 to 501 positions.")
        if mode == "scan":
            return np.linspace(center - width / 2, center + width / 2, count), np.zeros(count)
        if mode != "integrated":
            raise ValueError("Unknown VLS mode.")
        nodes, w = np.polynomial.legendre.leggauss(count)
        x = center + nodes * width / 2
        if illumination == "gaussian":
            if sigma is None or not np.isfinite(sigma) or sigma <= 0:
                raise ValueError("Gaussian sigma must be positive.")
            w *= np.exp(-0.5 * ((x - center) / sigma) ** 2)
        elif illumination == "custom":
            if profile is None:
                raise ValueError("Provide position and intensity pairs.")
            p, y = np.asarray(profile, float)
            if (
                p.ndim != 1
                or len(p) < 2
                or not np.isfinite([p, y]).all()
                or np.any(np.diff(p) <= 0)
                or np.any(y < 0)
            ):
                raise ValueError("Use increasing positions and nonnegative intensities.")
            w *= np.interp(x, p, y, left=0, right=0)
        elif illumination != "uniform":
            raise ValueError("Unknown illumination.")
        if not np.isfinite(w.sum()) or w.sum() <= 0:
            raise ValueError("No incident power sampled. Check illumination and sampling.")
        return x, w / w.sum()

    def cases(self, central_cases, positions):
        """Expand energy cases after calculating the nominal incidence geometry."""
        for case in central_cases:
            for i, x in enumerate(positions):
                yield {
                    **case,
                    "case_id": f"{case['case_id']}-x{i:04d}",
                    "grating": self.at_position(case["grating"], x),
                    "label": f"x = {x:.12g} mm",
                }


def integrate_orders(results, weights):
    """Power average one energy in position order. Never renormalize failed cases."""
    if len(results) != len(weights) or not results or any(r.status != "ok" for r in results):
        raise ValueError("Integration requires a successful result at every position.")
    weights = np.asarray(weights, float)
    if (
        weights.shape != (len(results),)
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or not weights.sum() > 0
    ):
        raise ValueError("Supply nonnegative incident weights with positive total power.")
    first = results[0]
    if any(
        r.energy_ev != first.energy_ev or not np.array_equal(first.orders, r.orders)
        for r in results
    ):
        raise ValueError("VLS samples must have matching energies and orders.")
    powers = np.asarray([r.efficiency_all for r in results])
    selected = np.asarray([r.selected_efficiency for r in results])
    if not np.isfinite(powers).all() or not np.isfinite(selected).all():
        raise ValueError("Nonfinite local diffraction efficiency.")
    return replace(
        first,
        case_id=first.case_id.rsplit("-x", 1)[0],
        label="Footprint average",
        selected_efficiency=float(np.average(selected, weights=weights)),
        efficiency_all=np.average(powers, axis=0, weights=weights),
        selected_diffraction_angle_deg=np.nan,
        diffraction_angle_all=np.full_like(first.orders, np.nan, dtype=float),
    )
