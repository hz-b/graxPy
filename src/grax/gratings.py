"""Grating profile objects shared by both electromagnetic solvers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import hashlib
import warnings

import numpy as np

from .faceted_multilayer import faceted_textures
from .materials import material_label, resolve_refractive_index, validate_material_input
from .roughness import RoughnessSpec
from .stacks import BaseStack, MultilayerStack, SingleLayerStack

# Clearance below the conformal multilayer, shared by every geometry path.
_MULTILAYER_BASE_NM = 1.0

# Default lateral autocorrelation length for random-interface roughness, as a
# fraction of the grating period, used when RoughnessSpec.correlation_length_nm
# is unset. period/10 keeps visible per-period structure at any pitch.
_DEFAULT_CORRELATION_PERIOD_FRACTION = 0.1


@dataclass
class BaseGrating(ABC):
    """Base class for grating profiles and material stacks.

    Attributes:
        period_lpermm: Grating period in lines per millimeter.
        coating_stack: Optional coating stack configuration.
        substrate_material: Substrate material identifier.
        layer_material: Layer material identifier.
        layer_thickness_nm: Layer thickness in nanometers.
        top_cap_material: Optional top cap material identifier.
        top_cap_thickness_nm: Top cap thickness in nanometers.
        z_resolution_nm: Vertical resolution for profile discretization.
        x_resolution_nm: Horizontal resolution for profile discretization.
        roughness: Optional roughness model selected at grating construction time.
    """

    period_lpermm: float = 400
    coating_stack: BaseStack | None = None
    substrate_material: Any = "Si"
    layer_material: Any = "Pt"
    layer_thickness_nm: float = 28.77
    top_cap_material: Any | None = None
    top_cap_thickness_nm: float = 0.0
    z_resolution_nm: float = 0.1
    x_resolution_nm: float = 1.0
    roughness: RoughnessSpec | None = None

    @property
    def period_nm(self) -> float:
        """Return the grating period in nanometers."""

        return 1e6 / self.period_lpermm

    @abstractmethod
    def profile_points(self) -> tuple[np.ndarray, np.ndarray]:
        """Return one grating period as x and height arrays."""

    @abstractmethod
    def profile_depth_nm(self) -> float:
        """Return the grating profile depth in nanometers."""

    def _tiled_profile_points(self, num_periods: int = 3) -> tuple[np.ndarray, np.ndarray]:
        """Return profile points repeated over multiple periods.

        Args:
            num_periods: Number of periods to tile.

        Returns:
            Tiled x positions and heights.
        """

        if num_periods < 1:
            raise ValueError("num_periods must be at least 1.")

        base_positions, base_heights = self.profile_points()
        tiled_positions = []
        tiled_heights = []
        for period_index in range(num_periods):
            offset = period_index * self.period_nm
            if period_index == 0:
                tiled_positions.extend((base_positions + offset).tolist())
                tiled_heights.extend(base_heights.tolist())
            else:
                tiled_positions.extend((base_positions[1:] + offset).tolist())
                tiled_heights.extend(base_heights[1:].tolist())
        return np.asarray(tiled_positions, dtype=float), np.asarray(tiled_heights, dtype=float)

    def resolved_stack(self) -> BaseStack:
        """Return the common coating stack used by the grating."""

        if self.coating_stack is not None:
            return self.coating_stack
        return SingleLayerStack(
            substrate_material=self.substrate_material,
            layer_material=self.layer_material,
            layer_thickness_nm=self.layer_thickness_nm,
            top_cap_material=self.top_cap_material,
            top_cap_thickness_nm=self.top_cap_thickness_nm,
        )

    def _material_labels(self, *, include_incident_medium: bool) -> list[str]:
        return self.resolved_stack().material_names(
            include_incident_medium=include_incident_medium
        )

    def _material_plot_data(
        self,
        num_periods: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """Return discretized material data for profile visualization.

        Args:
            num_periods: Number of periods to include.

        Returns:
            X grid, z grid, material-code map, and material labels.
        """

        coating_stack = self.resolved_stack()
        if self._random_interface_active():
            num_periods = self._roughness_num_supercells()
        x_grid = self._build_x_grid(num_periods=num_periods)
        z_grid = self._build_plot_z_grid(coating_stack)
        surface = self._surface_profile_on_grid(x_grid, num_periods=num_periods)
        material_labels = self._material_labels(include_incident_medium=False)
        material_codes = {label: index for index, label in enumerate(material_labels)}
        material_map = self._build_material_code_grid(
            x_grid=x_grid,
            z_grid=z_grid,
            surface=surface,
            coating_stack=coating_stack,
            material_codes=material_codes,
            include_incident_medium=False,
        )

        return x_grid, z_grid, material_map, material_labels

    def plot_profile(self, output_filename: str | Path) -> None:
        """Save a plot showing the profile and the material stack."""

        import matplotlib.pyplot as plt

        positions, heights = self._tiled_profile_points(num_periods=3)
        x_grid, z_grid, material_map, material_labels = self._material_plot_data(num_periods=3)

        figure, axes = plt.subplots(
            2,
            1,
            figsize=(10, 7),
            sharex=True,
            gridspec_kw={"height_ratios": [2.0, 1.0]},
        )
        profile_axis, material_axis = axes

        profile_axis.fill_between(
            positions,
            0.0,
            heights,
            color="tab:blue",
            alpha=0.35,
            label="Grating groove",
        )
        profile_axis.plot(positions, heights, color="tab:blue", linewidth=2.0)
        profile_axis.set_xlim(0.0, 3.0 * self.period_nm)
        profile_axis.set_ylim(0.0, max(float(np.max(heights)) * 1.15, 1.0))
        profile_axis.set_ylabel("Depth (nm)")
        profile_axis.set_title(f"{self.__class__.__name__} Profile (Three Periods)")
        profile_axis.grid(True, alpha=0.3)
        profile_axis.legend(loc="best")
        self._annotate_profile(profile_axis)

        material_colors = self._plot_material_colors(coating_stack=self.resolved_stack(), material_labels=material_labels)
        color_map = plt.matplotlib.colors.ListedColormap(material_colors)
        color_map.set_bad(color="#ffffff", alpha=1.0)
        masked_material_map = np.ma.masked_less(material_map, 0)
        material_axis.imshow(
            masked_material_map,
            origin="lower",
            aspect="auto",
            extent=[x_grid[0], x_grid[-1], z_grid[0], z_grid[-1]],
            cmap=color_map,
            interpolation="nearest",
            vmin=0,
            vmax=max(len(material_labels) - 1, 1),
        )
        legend_handles = [
            plt.matplotlib.patches.Patch(color=color_map.colors[index], label=label)
            for index, label in enumerate(material_labels)
        ]
        material_axis.set_xlabel("x (nm)")
        material_axis.set_ylabel("z (nm)")
        material_axis.set_title("Material Stack")
        material_axis.legend(handles=legend_handles, loc="upper right")
        material_axis.grid(False)

        figure.tight_layout()
        figure.savefig(output_filename, dpi=150, bbox_inches="tight")
        plt.close(figure)

    def plot_roughness(self, output_filename: str | Path) -> None:
        """Render the actual interfaces and material map for this realization."""
        import matplotlib.pyplot as plt
        span = self._roughness_num_supercells()
        x, z, codes, labels = self._material_plot_data(num_periods=span)
        surface = self._surface_profile_on_grid(x, num_periods=span)
        substrate, layers, top = self._rough_geometry(x, surface, self.resolved_stack())
        fig, (interfaces, materials) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        interfaces.plot(x, substrate, label="Substrate", linewidth=1)
        for index, (material, _, upper) in enumerate(layers, 1):
            interfaces.plot(x, upper, linewidth=0.8,
                            label=f"{index}: {material_label(material)}" if len(layers) <= 10 else None)
        interfaces.set_title(f"Random interfaces — realization 1, seed {self.roughness.seed}")
        interfaces.set_ylabel("z (nm)")
        interfaces.legend(loc="best", fontsize=8)
        colors = self._plot_material_colors(coating_stack=self.resolved_stack(), material_labels=labels)
        cmap = plt.matplotlib.colors.ListedColormap(colors).with_extremes(bad="white")
        materials.imshow(np.ma.masked_less(codes, 0), origin="lower", aspect="auto",
                         extent=[x[0], x[-1], z[0], z[-1]], interpolation="nearest",
                         cmap=cmap, vmin=0, vmax=max(len(labels) - 1, 1))
        materials.set_title("Material map — same realization")
        materials.set_xlabel("x (nm)")
        materials.set_ylabel("z (nm)")
        materials.legend(handles=[plt.matplotlib.patches.Patch(color=colors[i], label=label)
                                  for i, label in enumerate(labels)], fontsize=8)
        fig.tight_layout()
        fig.savefig(output_filename, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _annotate_profile(self, axes: Any) -> None:
        """Add geometry annotations when the profile provides them."""

    def _annotate_facet_angles(
        self, axes: Any, *, left_foot: float, left_run: float,
        right_foot: float, right_run: float, left_label: str, right_label: str,
        width_nm: float, left_height: float | None = None,
    ) -> None:
        """Draw angle arcs from the horizontal reference to each plotted facet.

        ``left_height`` is the rise over ``left_run`` when the left facet stops
        below the full profile height.
        """
        height = self.profile_depth_nm()
        if height <= 0:
            return
        axes.set_ylim(-0.24 * height, 1.55 * height)
        radius_x, radius_z = 0.22 * width_nm, 0.35 * height
        color = "#9c3b10"
        facets = (
            (left_foot, left_run, height if left_height is None else left_height, 1),
            (right_foot, right_run, height, -1),
        )
        for foot, run, rise, direction in facets:
            sweep = np.arctan2(rise * radius_x, run * radius_z)
            angles = np.linspace(0.0, sweep, 80)
            axes.plot(foot + direction * radius_x * np.cos(angles),
                      radius_z * np.sin(angles), color=color, linewidth=1.8, zorder=5)
            axes.plot([foot, foot + direction * radius_x * 1.3], [0, 0],
                      linestyle="--", color=color, linewidth=1.1, zorder=5)
        box = dict(facecolor="white", edgecolor="none", alpha=0.85)
        axes.text(left_foot + radius_x * 1.1, height * 0.08,
                  left_label, color=color, bbox=box)
        axes.text(right_foot - radius_x * 1.4, height * 0.43,
                  right_label, color=color, ha="center", bbox=box)
        axes.text(0.02, 0.93, "Angles relative to horizontal (axes use different scales)",
                  transform=axes.transAxes, fontsize=9, color="#555555")

    def save_structure_debug_data(
        self,
        photon_energy_ev: float,
        output_directory: str | Path,
        *,
        num_periods: int = 1,
        n_inc: complex = 1.0 + 0.0j,
    ) -> None:
        """Write discretized structure debug data to CSV files.

        Args:
            photon_energy_ev: Photon energy used to interpolate optical constants.
            output_directory: Destination directory for the CSV files.
            num_periods: Number of grating periods to export in x.
            n_inc: Refractive index of the incident medium.
        """

        output_path = Path(output_directory)
        output_path.mkdir(parents=True, exist_ok=True)

        coating_stack = self.resolved_stack()
        if self._random_interface_active():
            num_periods = self._roughness_num_supercells()
        x_grid = self._build_x_grid(num_periods=num_periods)
        z_grid = self._build_solver_z_grid(coating_stack)
        surface = self._surface_profile_on_grid(x_grid, num_periods=num_periods)
        material_labels = self._material_labels(include_incident_medium=True)
        material_codes = {label: index for index, label in enumerate(material_labels)}
        material_map = self._build_material_code_grid(
            x_grid=x_grid,
            z_grid=z_grid,
            surface=surface,
            coating_stack=coating_stack,
            material_codes=material_codes,
            include_incident_medium=True,
        )
        index_grid = self._build_refractive_index_grid(
            x_grid=x_grid,
            z_grid=z_grid,
            surface=surface,
            coating_stack=coating_stack,
            photon_energy_ev=photon_energy_ev,
            n_inc=n_inc,
        )

        np.savetxt(output_path / "x.csv", x_grid, delimiter=",")
        np.savetxt(output_path / "z.csv", z_grid, delimiter=",")
        np.savetxt(output_path / "surface.csv", surface, delimiter=",")
        np.savetxt(output_path / "material_id.csv", material_map, fmt="%d", delimiter=",")
        np.savetxt(output_path / "index_real.csv", np.real(index_grid), delimiter=",")
        np.savetxt(output_path / "index_imag.csv", np.imag(index_grid), delimiter=",")
        (output_path / "material_labels.txt").write_text("\n".join(material_labels), encoding="utf-8")

    def build_textures(
        self,
        photon_energy_ev: float,
        *,
        n_inc: complex = 1.0 + 0.0j,
        _memory_mode: str = "low_memory",
    ) -> tuple[list[object], tuple[np.ndarray, np.ndarray]]:
        """Build textures and profile arrays for the discretized profile.

        Smooth conformal multilayers on two-facet blazed, double-blazed and
        laminar profiles use exact x intersections when the thinner film spans
        at least eight depth steps. In that case z_resolution_nm is a maximum
        step for varying slices. Constant sections use one exact slab.
        x_resolution_nm only affects the sampled preview.

        Args:
            photon_energy_ev: Photon energy used to resolve optical constants.
            n_inc: Incident-medium refractive index.
            _memory_mode: Internal texture-generation mode. ``"low_memory"``
                generates one solver row at a time and compresses consecutive
                identical rows before RCWA conversion. ``"legacy_dense"`` keeps
                the older dense-grid path available for regression/debug use.

        Returns:
            Texture descriptors and the RCWA profile tuple.
        """

        if _memory_mode not in {"legacy_dense", "low_memory"}:
            raise ValueError("memory_mode must be 'low_memory' or 'legacy_dense'.")
        self._validate_simulation_materials()
        self._warn_if_roughness_underresolved()

        if _memory_mode == "low_memory":
            return self._build_textures_low_memory(
                photon_energy_ev,
                n_inc=n_inc,
            )
        return self._build_textures_legacy_dense(
            photon_energy_ev,
            n_inc=n_inc,
        )

    def _validate_simulation_materials(self) -> None:
        """Validate stack materials before resolving optical constants."""

        coating_stack = self.resolved_stack()
        validate_material_input(coating_stack.substrate_material, field_name="substrate_material")
        if isinstance(coating_stack, MultilayerStack):
            validate_material_input(coating_stack.material_a, field_name="material_a")
            validate_material_input(coating_stack.material_b, field_name="material_b")
        else:
            for layer_index, (material_name, _) in enumerate(coating_stack.layer_sequence_bottom_up()):
                field_name = "layer_material" if layer_index == 0 else f"layer_sequence[{layer_index}]"
                validate_material_input(material_name, field_name=field_name)
        if coating_stack.top_cap_material is not None and coating_stack.top_cap_thickness_nm > 0.0:
            validate_material_input(coating_stack.top_cap_material, field_name="top_cap_material")

    def _build_textures_legacy_dense(
        self,
        photon_energy_ev: float,
        *,
        n_inc: complex,
    ) -> tuple[list[object], tuple[np.ndarray, np.ndarray]]:
        """Build textures using the dense 2D refractive-index grid path."""

        coating_stack = self.resolved_stack()
        n_sub = resolve_refractive_index(
            coating_stack.substrate_material,
            photon_energy_ev,
        )
        num_periods = self._roughness_num_supercells()
        x = self._build_x_grid(num_periods=num_periods)
        z = self._build_solver_z_grid(coating_stack)
        surface = self._surface_profile_on_grid(x, num_periods=num_periods)
        index_grid = self._build_refractive_index_grid(
            x_grid=x,
            z_grid=z,
            surface=surface,
            coating_stack=coating_stack,
            photon_energy_ev=photon_energy_ev,
            n_inc=n_inc,
        )

        textures: list[object] = [n_inc]
        for row in range(index_grid.shape[0]):
            row_values = index_grid[row]
            row_changes = np.nonzero(np.diff(row_values) != 0)[0]
            if len(row_changes) == 0:
                textures.append(complex(row_values[0]))
            else:
                textures.append([x[row_changes + 1], row_values[row_changes]])

        textures.append(n_sub)
        thicknesses = np.concatenate(
            (
                np.asarray([0.0], dtype=float),
                np.full(index_grid.shape[0], self.z_resolution_nm, dtype=float),
                np.asarray([0.0], dtype=float),
            )
        )
        texture_sequence = np.arange(len(textures), dtype=int)
        return textures, (np.asarray(thicknesses, dtype=float), np.asarray(texture_sequence, dtype=int))

    def _build_textures_low_memory(
        self,
        photon_energy_ev: float,
        *,
        n_inc: complex,
    ) -> tuple[list[object], tuple[np.ndarray, np.ndarray]]:
        """Build textures row-by-row without materializing a full 2D grid."""

        coating_stack = self.resolved_stack()
        # Keep the sampled geometry for coarse, legacy and rough profiles.
        # A one-facet blaze also uses the x grid to define its reset width.
        if (
            type(coating_stack) is MultilayerStack
            and type(self) in (BlazedGrating, DoubleBlazedGrating, LaminarGrating)
            and not (isinstance(self, BlazedGrating) and self.anti_blaze_angle_deg is None)
            and not self._random_interface_active()
            and 8 * self.z_resolution_nm <= min(coating_stack.bilayer_thicknesses_bottom_up)
        ):
            points = self.profile_points()
            if isinstance(self, LaminarGrating):
                # tan(90°) is finite in floating point. Snap nominally
                # vertical walls before testing which intervals are constant.
                x, _ = points
                if self.left_wall_angle_deg == 90:
                    x[1] = x[2]
                if self.right_wall_angle_deg == 90:
                    x[4] = x[3]
            return faceted_textures(
                points, coating_stack, photon_energy_ev, n_inc,
                self.z_resolution_nm, _MULTILAYER_BASE_NM,
                len(self._build_solver_z_grid(coating_stack)) * self.z_resolution_nm,
            )
        n_sub = resolve_refractive_index(coating_stack.substrate_material, photon_energy_ev)
        num_periods = self._roughness_num_supercells()
        x_grid = self._build_x_grid(num_periods=num_periods)
        z_grid = self._build_solver_z_grid(coating_stack)
        surface = self._surface_profile_on_grid(x_grid, num_periods=num_periods)
        texture_registry: dict[tuple[object, ...], int] = {}
        textures: list[object] = []
        prepared_multilayer = None
        if isinstance(coating_stack, MultilayerStack) and not (
            self.roughness is not None and self.roughness.kind == "random-interface"
        ):
            prepared_multilayer = _prepare_multilayer_texture_builder(
                x_grid=x_grid,
                surface=surface,
                coating_stack=coating_stack,
                photon_energy_ev=photon_energy_ev,
                n_inc=complex(n_inc),
                n_sub=complex(n_sub),
            )

        def register_texture(texture: object, *, signature: tuple[object, ...] | None = None) -> int:
            texture_signature = (
                self._texture_descriptor_signature(texture)
                if signature is None
                else signature
            )
            if texture_signature in texture_registry:
                return texture_registry[texture_signature]
            texture_index = len(textures)
            textures.append(texture)
            texture_registry[texture_signature] = texture_index
            return texture_index

        incident_index = register_texture(complex(n_inc))
        profile_thicknesses: list[float] = [0.0]
        profile_indices: list[int] = [incident_index]

        for z_value in z_grid:
            if prepared_multilayer is not None:
                row_texture, row_signature = _texture_descriptor_for_prepared_multilayer_row(
                    z_value=float(z_value),
                    prepared=prepared_multilayer,
                )
                row_index = register_texture(row_texture, signature=row_signature)
            else:
                row_texture = self._texture_descriptor_for_row(
                    z_value=float(z_value),
                    x_grid=x_grid,
                    surface=surface,
                    coating_stack=coating_stack,
                    photon_energy_ev=photon_energy_ev,
                    n_inc=complex(n_inc),
                    n_sub=complex(n_sub),
                )
                row_index = register_texture(row_texture)
            if len(profile_indices) > 1 and profile_indices[-1] == row_index:
                profile_thicknesses[-1] += float(self.z_resolution_nm)
            else:
                profile_thicknesses.append(float(self.z_resolution_nm))
                profile_indices.append(row_index)

        substrate_index = register_texture(complex(n_sub))
        profile_thicknesses.append(0.0)
        profile_indices.append(substrate_index)
        return textures, (
            np.asarray(profile_thicknesses, dtype=float),
            np.asarray(profile_indices, dtype=int),
        )

    def _texture_descriptor_for_row(
        self,
        *,
        z_value: float,
        x_grid: np.ndarray,
        surface: np.ndarray,
        coating_stack: BaseStack,
        photon_energy_ev: float,
        n_inc: complex,
        n_sub: complex,
    ) -> object:
        """Return one texture descriptor for a single solver row."""

        row_values = self._refractive_index_row(
            z_value=z_value,
            x_grid=x_grid,
            surface=surface,
            coating_stack=coating_stack,
            photon_energy_ev=photon_energy_ev,
            n_inc=n_inc,
            n_sub=n_sub,
        )
        row_changes = np.nonzero(np.diff(row_values) != 0)[0]
        if len(row_changes) == 0:
            return complex(row_values[0])
        return [x_grid[row_changes + 1], row_values[row_changes]]

    def _texture_descriptor_signature(self, texture: object) -> tuple[object, ...]:
        """Return a hashable signature for one texture descriptor."""

        if not isinstance(texture, (list, tuple)):
            value = complex(texture)
            return ("homogeneous", round(float(np.real(value)), 12), round(float(np.imag(value)), 12))
        x_positions = np.asarray(texture[0], dtype=float).ravel()
        n_left = np.asarray(texture[1], dtype=complex).ravel()
        return (
            "patterned",
            tuple(np.round(x_positions, 12)),
            tuple(
                (round(float(np.real(value)), 12), round(float(np.imag(value)), 12))
                for value in n_left
            ),
        )

    def _refractive_index_row(
        self,
        *,
        z_value: float,
        x_grid: np.ndarray,
        surface: np.ndarray,
        coating_stack: BaseStack,
        photon_energy_ev: float,
        n_inc: complex,
        n_sub: complex,
    ) -> np.ndarray:
        """Return refractive indices for one solver row."""

        if self._random_interface_active():
            return self._rough_value_row(z_value, x_grid, surface, coating_stack, complex(n_sub), complex(n_inc),
                                         lambda material: resolve_refractive_index(material, photon_energy_ev))
        row_values = np.full(surface.shape, n_sub, dtype=complex)
        if isinstance(coating_stack, MultilayerStack):
            n_material_a = resolve_refractive_index(coating_stack.material_a, photon_energy_ev)
            n_material_b = resolve_refractive_index(coating_stack.material_b, photon_energy_ev)
            bottom_material, top_material = coating_stack.bilayer_materials_bottom_up
            bottom_thickness_nm, _ = coating_stack.bilayer_thicknesses_bottom_up
            stack_base = surface + _MULTILAYER_BASE_NM
            for bilayer_index in range(coating_stack.n_bilayers):
                lower_interface = self._rough_interface(
                    stack_base + coating_stack.d_period_nm * bilayer_index,
                    x_grid=x_grid,
                    interface_index=2 * bilayer_index,
                )
                middle_interface = self._rough_interface(
                    stack_base + coating_stack.d_period_nm * bilayer_index + bottom_thickness_nm,
                    x_grid=x_grid,
                    interface_index=2 * bilayer_index + 1,
                )
                upper_interface = self._rough_interface(
                    stack_base + coating_stack.d_period_nm * (bilayer_index + 1),
                    x_grid=x_grid,
                    interface_index=2 * bilayer_index + 2,
                )
                lower_mask = (z_value >= lower_interface) & (z_value < middle_interface)
                upper_mask = (z_value >= middle_interface) & (z_value < upper_interface)
                if np.any(lower_mask):
                    row_values[lower_mask] = (
                        n_material_a if _material_matches(bottom_material, coating_stack.material_a) else n_material_b
                    )
                if np.any(upper_mask):
                    row_values[upper_mask] = (
                        n_material_a if _material_matches(top_material, coating_stack.material_a) else n_material_b
                    )
            current_top = self._rough_interface(
                stack_base + coating_stack.d_period_nm * coating_stack.n_bilayers,
                x_grid=x_grid,
                interface_index=2 * coating_stack.n_bilayers,
            )
            if coating_stack.top_cap_material is not None and coating_stack.top_cap_thickness_nm > 0.0:
                n_top_cap = resolve_refractive_index(coating_stack.top_cap_material, photon_energy_ev)
                top_cap_upper = self._rough_interface(
                    stack_base
                    + coating_stack.d_period_nm * coating_stack.n_bilayers
                    + coating_stack.top_cap_thickness_nm,
                    x_grid=x_grid,
                    interface_index=2 * coating_stack.n_bilayers + 1,
                )
                top_cap_mask = (z_value >= current_top) & (z_value < top_cap_upper)
                if np.any(top_cap_mask):
                    row_values[top_cap_mask] = n_top_cap
                current_top = top_cap_upper
            incident_mask = z_value >= current_top
            if np.any(incident_mask):
                row_values[incident_mask] = n_inc
            return row_values

        for material_name, current_lower, current_upper in self._iter_rough_layer_interfaces(
            coating_stack, x_grid=x_grid, surface=surface
        ):
            if material_name is None:
                incident_mask = z_value >= current_lower
                if np.any(incident_mask):
                    row_values[incident_mask] = n_inc
                break
            layer_mask = (z_value >= current_lower) & (z_value < current_upper)
            if np.any(layer_mask):
                row_values[layer_mask] = resolve_refractive_index(material_name, photon_energy_ev)
        return row_values

    def _build_x_grid(self, *, num_periods: int) -> np.ndarray:
        """Return the x grid used for discretized structure generation."""

        x_span_nm = num_periods * self.period_nm
        return np.linspace(0.0, x_span_nm, int(round(x_span_nm / self.x_resolution_nm)) + 1)

    def _random_interface_active(self) -> bool:
        return self.roughness is not None and self.roughness.kind == "random-interface"

    def _rough_geometry(self, x_grid: np.ndarray, surface: np.ndarray, stack: BaseStack):
        """Build and validate one shared realization for plotting and all solver paths."""
        sigmas = stack.interface_roughness_sigmas_bottom_up(self.roughness.sigma_nm)
        xis = stack.interface_correlation_lengths_bottom_up(self._roughness_correlation_length_nm())
        sequence = stack.layer_sequence_bottom_up()
        key = (x_grid.tobytes(), surface.tobytes(), repr(self.roughness), tuple(sigmas),
               tuple(xis), tuple((id(material), float(t)) for material, t in sequence),
               )
        cached = self.__dict__.get("_rough_geometry_cache")
        if cached is not None and cached[0] == key:
            return cached[1]
        if any(not np.isfinite(sigma) or sigma < 0 for sigma in sigmas):
            raise ValueError("Interface RMS roughness must be finite and at least 0 nm.")

        def offset(sigma, xi, index):
            if sigma == 0:
                return np.zeros_like(x_grid)
            if xi is None:
                xi = self._roughness_correlation_length_nm()
            if not np.isfinite(xi) or xi < 0:
                raise ValueError("Correlation length must be finite and at least 0 nm.")
            rng = np.random.default_rng(int(self.roughness.seed) + index)
            values = self._roughness_random_field(x_grid, rng, xi)
            values -= np.mean(values)
            rms = np.sqrt(np.mean(values ** 2))
            return values * (sigma / rms) if rms > 0 else np.zeros_like(values)

        nominal = surface + (_MULTILAYER_BASE_NM if isinstance(stack, MultilayerStack) else 0)
        base = nominal + offset(sigmas[0], xis[0], 0)
        substrate = base
        layers = []
        lower = base
        thickness = 0.0
        for index, (material, depth) in enumerate(sequence, 1):
            thickness += depth
            upper = nominal + thickness + offset(sigmas[index], xis[index], index)
            if np.any(upper < lower):
                raise ValueError(
                    f"Coating interfaces {index - 1} and {index} cross in realization seed "
                    f"{self.roughness.seed}. Reduce their RMS roughness or increase layer {index} thickness."
                )
            layers.append((material, lower, upper))
            lower = upper
        result = (substrate, layers, lower)
        self.__dict__["_rough_geometry_cache"] = (key, result)
        return result

    def _rough_value_row(self, z_value, x_grid, surface, stack, substrate_value, incident_value, resolve):
        substrate, layers, top = self._rough_geometry(x_grid, surface, stack)
        row = np.full(x_grid.size, substrate_value)
        for material, lower, upper in layers:
            row[(z_value >= lower) & (z_value < upper)] = resolve(material)
        row[z_value >= top] = incident_value
        return row

    def _build_solver_z_grid(self, coating_stack: BaseStack) -> np.ndarray:
        """Return the solver z grid, matching the Octave helper orientation."""

        extra_rows = 0
        if isinstance(coating_stack, MultilayerStack):
            thickness_nm = self.profile_depth_nm() + coating_stack.d_period_nm * coating_stack.n_bilayers
            thickness_nm += coating_stack.top_cap_thickness_nm + 25.0 * self.z_resolution_nm
            # The historical 25-row buffer can be smaller than the base offset.
            # Extend above the crest without shifting any existing interfaces.
            crest = float(np.max(self.profile_points()[1])) + _MULTILAYER_BASE_NM
            crest += coating_stack.d_period_nm * coating_stack.n_bilayers + coating_stack.top_cap_thickness_nm
            if thickness_nm <= crest:
                extra_rows = int(np.ceil((crest - thickness_nm) / self.z_resolution_nm)) + 1
        else:
            thickness_nm = self.profile_depth_nm() + coating_stack.total_thickness_nm + 5.0
        if self._random_interface_active():
            x = self._build_x_grid(num_periods=self._roughness_num_supercells())
            surface = self._surface_profile_on_grid(x, num_periods=self._roughness_num_supercells())
            substrate, layers, top = self._rough_geometry(x, surface, coating_stack)
            lower = min(0.0, float(np.min(substrate)))
            upper = max(thickness_nm, float(np.max(top)) + self.z_resolution_nm)
            if lower < 0 or upper > thickness_nm:
                bottom = np.floor(lower / self.z_resolution_nm) * self.z_resolution_nm
                top_z = np.ceil(upper / self.z_resolution_nm) * self.z_resolution_nm
                return np.arange(top_z, bottom - self.z_resolution_nm * 0.5, -self.z_resolution_nm)
        grid = np.linspace(thickness_nm, 0.0, int(round(thickness_nm / self.z_resolution_nm)) + 1)
        if extra_rows:
            extension = thickness_nm + np.arange(extra_rows, 0, -1) * self.z_resolution_nm
            return np.concatenate((extension, grid))
        return grid

    def _build_plot_z_grid(self, coating_stack: BaseStack) -> np.ndarray:
        """Return the plot z grid with increasing depth."""

        solver_z = self._build_solver_z_grid(coating_stack)
        return solver_z[::-1]

    def _surface_profile_on_grid(self, x_grid: np.ndarray, *, num_periods: int) -> np.ndarray:
        """Return the surface profile interpolated on the requested x grid."""

        positions, heights = self._tiled_profile_points(num_periods=num_periods)
        return np.interp(x_grid, positions, heights)

    def _interface_sigmas(self) -> list[float]:
        """Return the per-interface roughness sigmas for the resolved stack.

        Interface 0 is the substrate boundary; interface ``j + 1`` is the top of
        layer ``j``. Layers without an explicit sigma fall back to the
        grating-level ``roughness.sigma_nm``.
        """

        default = float(self.roughness.sigma_nm) if self.roughness is not None else 0.0
        return self.resolved_stack().interface_roughness_sigmas_bottom_up(default)

    def _warn_if_roughness_underresolved(self) -> None:
        """Warn when enabled roughness is finer than the configured grid."""

        if self.roughness is None:
            return
        max_sigma_nm = max(self._interface_sigmas())
        if max_sigma_nm == 0.0:
            return
        threshold_nm = max_sigma_nm / self.roughness.resolution_factor
        underresolved_axes = []
        if self.x_resolution_nm >= threshold_nm:
            underresolved_axes.append(f"x_resolution_nm={self.x_resolution_nm:g}")
        if self.z_resolution_nm >= threshold_nm:
            underresolved_axes.append(f"z_resolution_nm={self.z_resolution_nm:g}")
        if not underresolved_axes:
            return
        warnings.warn(
            "Roughness may be underresolved: "
            + ", ".join(underresolved_axes)
            + f" should be smaller than roughness/factor={threshold_nm:g} nm.",
            UserWarning,
            stacklevel=3,
        )

    def _roughness_num_supercells(self) -> int:
        """Return the number of grating periods spanned by the roughness field.

        Only ``"random-interface"`` roughness can span more than one period;
        all other cases (no roughness, or ``"debye-waller"``) simulate exactly
        one period, as before.
        """

        if self.roughness is not None and self.roughness.kind == "random-interface":
            return int(self.roughness.num_supercells)
        return 1

    def _roughness_correlation_length_nm(self) -> float:
        """Return the resolved lateral autocorrelation length in nanometers.

        Falls back to ``period / 10`` when ``correlation_length_nm`` is unset so
        the roughness always keeps visible per-period structure.
        """

        if self.roughness is None:
            return 0.0
        if self.roughness.correlation_length_nm is None:
            return self.period_nm * _DEFAULT_CORRELATION_PERIOD_FRACTION
        return float(self.roughness.correlation_length_nm)

    def _roughness_interface_offset(self, x_grid: np.ndarray, interface_index: int) -> np.ndarray:
        """Return the deterministic roughness offset for one interface.

        The offset is a periodic Gaussian random field with a Gaussian
        autocorrelation of length ``correlation_length_nm`` (see
        :class:`~grax.roughness.RoughnessSpec`). A correlation length of ``0``
        reproduces the legacy uncorrelated (white-noise) interface.
        """

        if self.roughness is None or self.roughness.kind != "random-interface":
            return np.zeros_like(x_grid, dtype=float)
        sigmas = self._interface_sigmas()
        sigma_nm = (
            sigmas[interface_index]
            if 0 <= interface_index < len(sigmas)
            else float(self.roughness.sigma_nm)
        )
        if sigma_nm == 0.0:
            return np.zeros_like(x_grid, dtype=float)
        rng = np.random.default_rng(int(self.roughness.seed) + int(interface_index))
        correlation_length_nm = self.resolved_stack().interface_correlation_lengths_bottom_up(
            self._roughness_correlation_length_nm())[interface_index]
        offsets = self._roughness_random_field(x_grid, rng, correlation_length_nm)
        offsets = offsets - float(np.mean(offsets))
        rms = float(np.sqrt(np.mean(offsets**2)))
        if rms == 0.0:
            return np.zeros_like(x_grid, dtype=float)
        return offsets * (sigma_nm / rms)

    def _roughness_random_field(
        self,
        x_grid: np.ndarray,
        rng: np.random.Generator,
        correlation_length_nm: float,
    ) -> np.ndarray:
        """Return a zero-mean periodic random field over the full span of ``x_grid``.

        The span is one grating period, or ``num_supercells`` periods when
        supercell roughness is active. When ``correlation_length_nm > 0`` the
        field is synthesised from a Gaussian power spectrum (Gaussian
        autocorrelation), as one continuous field over the whole span rather
        than independent copies per period. When it is ``0`` an uncorrelated
        white-noise field is returned. The last sample duplicates the first so
        the field is periodic over the span.
        """

        num_samples = x_grid.size
        if correlation_length_nm <= 0.0 or num_samples < 3:
            offsets = rng.normal(loc=0.0, scale=1.0, size=num_samples)
            if offsets.size > 1:
                offsets[-1] = offsets[0]
            return offsets

        # x_grid[-1] duplicates x_grid[0] of the next period, so synthesise on the
        # N unique samples and append the first to restore periodicity.
        n_unique = num_samples - 1
        dx_nm = float(x_grid[-1] - x_grid[0]) / n_unique
        k = 2.0 * np.pi * np.fft.rfftfreq(n_unique, d=dx_nm)
        amplitude = np.exp(-0.25 * (k * correlation_length_nm) ** 2)
        spectrum = (
            rng.normal(size=k.size) + 1j * rng.normal(size=k.size)
        ) * amplitude
        spectrum[0] = 0.0  # zero mean
        field = np.fft.irfft(spectrum, n=n_unique)
        return np.concatenate([field, field[:1]])

    def _rough_interface(
        self,
        base_interface_nm: np.ndarray,
        *,
        x_grid: np.ndarray,
        interface_index: int,
    ) -> np.ndarray:
        """Return one material interface with optional grating-level roughness."""

        return np.asarray(base_interface_nm, dtype=float) + self._roughness_interface_offset(
            x_grid,
            interface_index,
        )

    def _iter_rough_layer_interfaces(
        self,
        coating_stack: BaseStack,
        *,
        x_grid: np.ndarray,
        surface: np.ndarray,
    ):
        """Yield ``(material_name, lower_interface, upper_interface)`` bottom-up.

        For each layer of a non-multilayer ``coating_stack`` the rough lower and
        upper interface arrays (already evaluated on ``x_grid``) are yielded in
        deposition order. A final tuple ``(None, top_interface, None)`` marks the
        incident medium above the last layer. This is the shared spine of
        :meth:`_refractive_index_row`, :meth:`_build_material_code_grid`, and
        :meth:`_build_refractive_index_grid`; callers add their own masking and
        payload assignment.
        """

        cumulative_thickness_nm = 0.0
        lower = self._rough_interface(
            surface + cumulative_thickness_nm,
            x_grid=x_grid,
            interface_index=0,
        )
        for layer_index, (material_name, layer_thickness_nm) in enumerate(
            coating_stack.layer_sequence_bottom_up()
        ):
            cumulative_thickness_nm += layer_thickness_nm
            upper = self._rough_interface(
                surface + cumulative_thickness_nm,
                x_grid=x_grid,
                interface_index=layer_index + 1,
            )
            yield material_name, lower, upper
            lower = upper
        yield None, lower, None

    def _build_material_code_grid(
        self,
        *,
        x_grid: np.ndarray,
        z_grid: np.ndarray,
        surface: np.ndarray,
        coating_stack: BaseStack,
        material_codes: dict[str, int],
        include_incident_medium: bool,
    ) -> np.ndarray:
        """Return the discretized material-code grid for plotting."""

        if self._random_interface_active():
            return np.asarray([
                self._rough_value_row(z, x_grid, surface, coating_stack,
                    material_codes[material_label(coating_stack.substrate_material)],
                    material_codes["Incident Medium"] if include_incident_medium else -1,
                    lambda material: material_codes[material_label(material)])
                for z in z_grid
            ])
        substrate_code = material_codes[material_label(coating_stack.substrate_material)]
        z_mesh = np.repeat(z_grid[:, None], x_grid.size, axis=1)
        material_map = np.full((z_grid.size, x_grid.size), substrate_code, dtype=int)
        incident_code = material_codes["Incident Medium"] if include_incident_medium else -1

        if isinstance(coating_stack, MultilayerStack):
            bottom_material, top_material = coating_stack.bilayer_materials_bottom_up
            bottom_thickness_nm, top_thickness_nm = coating_stack.bilayer_thicknesses_bottom_up
            stack_base = surface + _MULTILAYER_BASE_NM
            for bilayer_index in range(coating_stack.n_bilayers):
                lower_interface = self._rough_interface(
                    stack_base + coating_stack.d_period_nm * bilayer_index,
                    x_grid=x_grid,
                    interface_index=2 * bilayer_index,
                )
                middle_interface = self._rough_interface(
                    stack_base + coating_stack.d_period_nm * bilayer_index + bottom_thickness_nm,
                    x_grid=x_grid,
                    interface_index=2 * bilayer_index + 1,
                )
                upper_interface = self._rough_interface(
                    stack_base + coating_stack.d_period_nm * (bilayer_index + 1),
                    x_grid=x_grid,
                    interface_index=2 * bilayer_index + 2,
                )
                lower_mask = (z_mesh >= lower_interface[None, :]) & (z_mesh < middle_interface[None, :])
                upper_mask = (z_mesh >= middle_interface[None, :]) & (z_mesh < upper_interface[None, :])
                material_map[lower_mask] = material_codes[material_label(bottom_material)]
                material_map[upper_mask] = material_codes[material_label(top_material)]

            current_top = self._rough_interface(
                stack_base + coating_stack.d_period_nm * coating_stack.n_bilayers,
                x_grid=x_grid,
                interface_index=2 * coating_stack.n_bilayers,
            )
            if (
                coating_stack.top_cap_material is not None
                and coating_stack.top_cap_thickness_nm > 0.0
            ):
                top_cap_upper = self._rough_interface(
                    stack_base
                    + coating_stack.d_period_nm * coating_stack.n_bilayers
                    + coating_stack.top_cap_thickness_nm,
                    x_grid=x_grid,
                    interface_index=2 * coating_stack.n_bilayers + 1,
                )
                top_cap_mask = (z_mesh >= current_top[None, :]) & (z_mesh < top_cap_upper[None, :])
                material_map[top_cap_mask] = material_codes[
                    material_label(coating_stack.top_cap_material)
                ]
                current_top = top_cap_upper

            if include_incident_medium:
                material_map[z_mesh >= current_top[None, :]] = incident_code
            else:
                material_map[z_mesh >= current_top[None, :]] = -1
            return material_map

        for material_name, current_lower, current_upper in self._iter_rough_layer_interfaces(
            coating_stack, x_grid=x_grid, surface=surface
        ):
            if material_name is None:
                material_map[z_mesh >= current_lower[None, :]] = (
                    incident_code if include_incident_medium else -1
                )
                break
            layer_mask = (z_mesh >= current_lower[None, :]) & (z_mesh < current_upper[None, :])
            material_map[layer_mask] = material_codes[material_label(material_name)]
        return material_map

    def _plot_material_colors(
        self,
        *,
        coating_stack: BaseStack,
        material_labels: list[str],
    ) -> list[str]:
        """Return deterministic unique colors for ordered material labels."""

        import matplotlib.pyplot as plt

        del coating_stack
        unique_labels = list(dict.fromkeys(material_labels))
        base_palette = list(plt.cm.tab20.colors) + list(plt.cm.tab20b.colors) + list(plt.cm.tab20c.colors)
        if not base_palette:
            return ["#808080" for _ in material_labels]

        palette_size = len(base_palette)
        assigned: dict[str, str] = {}
        used_indices: set[int] = set()
        for label in unique_labels:
            digest = hashlib.sha256(label.encode("utf-8")).digest()
            start_index = int.from_bytes(digest[:8], byteorder="big", signed=False) % palette_size
            candidate_index = start_index
            while candidate_index in used_indices:
                candidate_index = (candidate_index + 1) % palette_size
                if candidate_index == start_index:
                    break
            assigned[label] = base_palette[candidate_index]
            used_indices.add(candidate_index)

        return [assigned[label] for label in material_labels]

    def _build_refractive_index_grid(
        self,
        *,
        x_grid: np.ndarray,
        z_grid: np.ndarray,
        surface: np.ndarray,
        coating_stack: BaseStack,
        photon_energy_ev: float,
        n_inc: complex,
    ) -> np.ndarray:
        """Return the refractive-index grid used to derive the textures."""

        if self._random_interface_active():
            substrate = complex(resolve_refractive_index(coating_stack.substrate_material, photon_energy_ev))
            return np.asarray([
                self._rough_value_row(z, x_grid, surface, coating_stack, substrate, complex(n_inc),
                    lambda material: resolve_refractive_index(material, photon_energy_ev))
                for z in z_grid
            ])
        n_sub = resolve_refractive_index(
            coating_stack.substrate_material,
            photon_energy_ev,
        )
        z_mesh = np.repeat(z_grid[:, None], x_grid.size, axis=1)
        index_grid = np.full((z_grid.size, x_grid.size), n_sub, dtype=complex)
        if isinstance(coating_stack, MultilayerStack):
            n_material_a = resolve_refractive_index(
                coating_stack.material_a,
                photon_energy_ev,
            )
            n_material_b = resolve_refractive_index(
                coating_stack.material_b,
                photon_energy_ev,
            )
            refractive_index_by_material = [
                (coating_stack.material_a, n_material_a),
                (coating_stack.material_b, n_material_b),
            ]
            bottom_material, top_material = coating_stack.bilayer_materials_bottom_up
            bottom_thickness_nm, _ = coating_stack.bilayer_thicknesses_bottom_up
            stack_base = surface + _MULTILAYER_BASE_NM
            for bilayer_index in range(coating_stack.n_bilayers):
                lower_interface = self._rough_interface(
                    stack_base + coating_stack.d_period_nm * bilayer_index,
                    x_grid=x_grid,
                    interface_index=2 * bilayer_index,
                )
                middle_interface = self._rough_interface(
                    stack_base + coating_stack.d_period_nm * bilayer_index + bottom_thickness_nm,
                    x_grid=x_grid,
                    interface_index=2 * bilayer_index + 1,
                )
                upper_interface = self._rough_interface(
                    stack_base + coating_stack.d_period_nm * (bilayer_index + 1),
                    x_grid=x_grid,
                    interface_index=2 * bilayer_index + 2,
                )
                lower_mask = (z_mesh >= lower_interface[None, :]) & (z_mesh < middle_interface[None, :])
                upper_mask = (z_mesh >= middle_interface[None, :]) & (z_mesh < upper_interface[None, :])
                index_grid[lower_mask] = _index_for_material(
                    bottom_material,
                    refractive_index_by_material,
                )
                index_grid[upper_mask] = _index_for_material(
                    top_material,
                    refractive_index_by_material,
                )

            current_top = self._rough_interface(
                stack_base + coating_stack.d_period_nm * coating_stack.n_bilayers,
                x_grid=x_grid,
                interface_index=2 * coating_stack.n_bilayers,
            )
            if (
                coating_stack.top_cap_material is not None
                and coating_stack.top_cap_thickness_nm > 0.0
            ):
                n_top_cap = resolve_refractive_index(
                    coating_stack.top_cap_material,
                    photon_energy_ev,
                )
                top_cap_upper = self._rough_interface(
                    stack_base
                    + coating_stack.d_period_nm * coating_stack.n_bilayers
                    + coating_stack.top_cap_thickness_nm,
                    x_grid=x_grid,
                    interface_index=2 * coating_stack.n_bilayers + 1,
                )
                top_cap_mask = (z_mesh >= current_top[None, :]) & (z_mesh < top_cap_upper[None, :])
                index_grid[top_cap_mask] = n_top_cap
                current_top = top_cap_upper

            index_grid[z_mesh >= current_top[None, :]] = n_inc
            return index_grid

        for material_name, current_lower, current_upper in self._iter_rough_layer_interfaces(
            coating_stack, x_grid=x_grid, surface=surface
        ):
            if material_name is None:
                index_grid[z_mesh >= current_lower[None, :]] = n_inc
                break
            layer_mask = (z_mesh >= current_lower[None, :]) & (z_mesh < current_upper[None, :])
            index_grid[layer_mask] = resolve_refractive_index(material_name, photon_energy_ev)
        return index_grid


def _index_for_material(
    material: Any,
    refractive_index_by_material: list[tuple[Any, complex]],
) -> complex:
    """Return a refractive index from a small material/index lookup list."""

    for candidate, refractive_index in refractive_index_by_material:
        if material is candidate:
            return refractive_index
        try:
            is_match = material == candidate
        except Exception:
            is_match = False
        if isinstance(is_match, bool) and is_match:
            return refractive_index
    raise KeyError(f"Unable to resolve refractive index for {material_label(material)}.")


@dataclass(frozen=True)
class _PreparedMultilayerTextureBuilder:
    """Precomputed constants for one multilayer low-memory texture build."""

    x_grid: np.ndarray
    surface_base_nm: np.ndarray
    bilayer_period_nm: float
    stack_height_nm: float
    bottom_thickness_nm: float
    top_cap_thickness_nm: float
    n_sub: complex
    n_inc: complex
    n_bottom: complex
    n_top: complex
    n_top_cap: complex | None


def _prepare_multilayer_texture_builder(
    *,
    x_grid: np.ndarray,
    surface: np.ndarray,
    coating_stack: MultilayerStack,
    photon_energy_ev: float,
    n_inc: complex,
    n_sub: complex,
) -> _PreparedMultilayerTextureBuilder:
    """Return cached constants for one multilayer texture-generation pass."""

    n_material_a = resolve_refractive_index(coating_stack.material_a, photon_energy_ev)
    n_material_b = resolve_refractive_index(coating_stack.material_b, photon_energy_ev)
    refractive_index_by_material = [
        (coating_stack.material_a, n_material_a),
        (coating_stack.material_b, n_material_b),
    ]
    bottom_material, top_material = coating_stack.bilayer_materials_bottom_up
    bottom_thickness_nm, _ = coating_stack.bilayer_thicknesses_bottom_up
    n_top_cap = None
    if coating_stack.top_cap_material is not None and coating_stack.top_cap_thickness_nm > 0.0:
        n_top_cap = resolve_refractive_index(coating_stack.top_cap_material, photon_energy_ev)
    return _PreparedMultilayerTextureBuilder(
        x_grid=np.asarray(x_grid, dtype=float),
        surface_base_nm=np.asarray(surface, dtype=float) + _MULTILAYER_BASE_NM,
        bilayer_period_nm=float(coating_stack.d_period_nm),
        stack_height_nm=float(coating_stack.d_period_nm * coating_stack.n_bilayers),
        bottom_thickness_nm=float(bottom_thickness_nm),
        top_cap_thickness_nm=float(coating_stack.top_cap_thickness_nm),
        n_sub=complex(n_sub),
        n_inc=complex(n_inc),
        n_bottom=_index_for_material(bottom_material, refractive_index_by_material),
        n_top=_index_for_material(top_material, refractive_index_by_material),
        n_top_cap=None if n_top_cap is None else complex(n_top_cap),
    )


def _texture_descriptor_for_prepared_multilayer_row(
    *,
    z_value: float,
    prepared: _PreparedMultilayerTextureBuilder,
) -> tuple[object, tuple[object, ...]]:
    """Return one row texture descriptor and its signature for a multilayer row."""

    row_values = np.full(prepared.surface_base_nm.shape, prepared.n_sub, dtype=complex)
    relative_height_nm = float(z_value) - prepared.surface_base_nm
    multilayer_mask = (relative_height_nm >= 0.0) & (relative_height_nm < prepared.stack_height_nm)
    if np.any(multilayer_mask):
        bilayer_phase_nm = np.mod(relative_height_nm[multilayer_mask], prepared.bilayer_period_nm)
        row_values[multilayer_mask] = np.where(
            bilayer_phase_nm < prepared.bottom_thickness_nm,
            prepared.n_bottom,
            prepared.n_top,
        )
    if prepared.top_cap_thickness_nm > 0.0 and prepared.n_top_cap is not None:
        top_cap_mask = (
            (relative_height_nm >= prepared.stack_height_nm)
            & (relative_height_nm < prepared.stack_height_nm + prepared.top_cap_thickness_nm)
        )
        if np.any(top_cap_mask):
            row_values[top_cap_mask] = prepared.n_top_cap
    incident_mask = relative_height_nm >= prepared.stack_height_nm + prepared.top_cap_thickness_nm
    if np.any(incident_mask):
        row_values[incident_mask] = prepared.n_inc

    row_changes = np.flatnonzero(np.diff(row_values) != 0)
    if row_changes.size == 0:
        value = complex(row_values[0])
        return value, ("homogeneous", round(float(np.real(value)), 12), round(float(np.imag(value)), 12))

    x_positions = prepared.x_grid[row_changes + 1]
    n_left = row_values[row_changes]
    signature = (
        "patterned",
        tuple(np.round(x_positions, 12)),
        tuple(
            (round(float(np.real(value)), 12), round(float(np.imag(value)), 12))
            for value in n_left
        ),
    )
    return [x_positions, n_left], signature


def _material_matches(material: Any, candidate: Any) -> bool:
    """Return whether two material identifiers should be treated as equal."""

    if material is candidate:
        return True
    try:
        is_match = material == candidate
    except Exception:
        return False
    return bool(is_match) if isinstance(is_match, bool) else False


@dataclass
class ProfileGrating(BaseGrating):
    """Grating profile defined by explicit sampled points.

    Attributes:
        period_lpermm: Grating period in lines per millimeter.
        coating_stack: Optional coating stack configuration.
        substrate_material: Substrate material identifier.
        layer_material: Layer material identifier.
        layer_thickness_nm: Layer thickness in nanometers.
        top_cap_material: Optional top cap material identifier.
        top_cap_thickness_nm: Top cap thickness in nanometers.
        z_resolution_nm: Vertical resolution for profile discretization.
        x_resolution_nm: Horizontal resolution for profile discretization.
        x_points_nm: Profile x coordinates for one period in nanometers.
        z_points_nm: Profile z coordinates for one period in nanometers.
    """

    x_points_nm: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    z_points_nm: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))

    def __post_init__(self) -> None:
        """Validate explicit profile arrays."""

        self.x_points_nm = np.asarray(self.x_points_nm, dtype=float)
        self.z_points_nm = np.asarray(self.z_points_nm, dtype=float)
        if self.x_points_nm.ndim != 1 or self.z_points_nm.ndim != 1:
            raise ValueError("x_points_nm and z_points_nm must be one-dimensional arrays.")
        if self.x_points_nm.size != self.z_points_nm.size:
            raise ValueError("x_points_nm and z_points_nm must have equal length.")
        if self.x_points_nm.size < 2:
            raise ValueError("x_points_nm and z_points_nm must contain at least two points.")
        if not np.all(np.isfinite(self.x_points_nm)) or not np.all(np.isfinite(self.z_points_nm)):
            raise ValueError("x_points_nm and z_points_nm must contain finite values.")
        if not np.all(np.diff(self.x_points_nm) >= 0.0):
            raise ValueError("x_points_nm must be monotonically non-decreasing.")

    def profile_points(self) -> tuple[np.ndarray, np.ndarray]:
        """Return explicit profile points for one period."""

        return self.x_points_nm, self.z_points_nm

    def profile_depth_nm(self) -> float:
        """Return the explicit profile peak-to-trough depth."""

        return float(np.max(self.z_points_nm) - np.min(self.z_points_nm))


@dataclass
class SinusoidalGrating(BaseGrating):
    """Sinusoidally profiled substrate with optional conformal coatings.

    ``depth_nm`` is the peak-to-valley depth. One period starts and ends at
    zero depth, with the maximum depth centered in the period.
    """

    depth_nm: float = 20.0

    def __post_init__(self) -> None:
        """Validate the geometry and discretization inputs."""

        if not np.isfinite(self.period_lpermm) or self.period_lpermm <= 0:
            raise ValueError("period_lpermm must be finite and greater than 0.")
        if not np.isfinite(self.depth_nm) or self.depth_nm <= 0:
            raise ValueError("depth_nm must be finite and greater than 0 nm.")
        if not np.isfinite(self.x_resolution_nm) or self.x_resolution_nm <= 0:
            raise ValueError("x_resolution_nm must be finite and greater than 0 nm.")

    def profile_points(self) -> tuple[np.ndarray, np.ndarray]:
        """Return one smoothly sampled sinusoidal period."""

        segment_count = max(64, int(np.ceil(self.period_nm / self.x_resolution_nm)))
        if segment_count % 2:
            segment_count += 1
        positions = np.linspace(0.0, self.period_nm, segment_count + 1, dtype=float)
        heights = 0.5 * self.depth_nm * (
            1.0 - np.cos(2.0 * np.pi * positions / self.period_nm)
        )
        return positions, heights

    def _annotate_profile(self, axes: Any) -> None:
        """Mark the peak-to-valley depth in the centered plotted period."""

        center_x = 1.5 * self.period_nm
        axes.annotate(
            "",
            xy=(center_x, 0.0),
            xytext=(center_x, self.depth_nm),
            arrowprops={"arrowstyle": "<->", "color": "black", "linewidth": 1.0},
        )
        axes.annotate(
            f"Depth = {self.depth_nm:g} nm",
            xy=(center_x, 0.5 * self.depth_nm),
            xytext=(center_x + 0.08 * self.period_nm, 0.5 * self.depth_nm),
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )

    def profile_depth_nm(self) -> float:
        """Return the configured peak-to-valley depth."""

        return float(self.depth_nm)


@dataclass
class LaminarGrating(BaseGrating):
    """Laminar or trapezoidal grating profile.

    The substrate surface places the land top at ``z = 0`` and the groove
    floor at ``z = depth_nm``. ``width_to_period_ratio`` is the land-width
    fraction of one period. Sidewall angles are measured from the horizontal,
    so ``90`` degrees corresponds to vertical walls.

    Attributes:
        period_lpermm: Grating period in lines per millimeter.
        coating_stack: Optional coating stack configuration.
        substrate_material: Substrate material identifier.
        layer_material: Layer material identifier.
        layer_thickness_nm: Layer thickness in nanometers.
        top_cap_material: Optional top cap material identifier.
        top_cap_thickness_nm: Top cap thickness in nanometers.
        z_resolution_nm: Vertical resolution for profile discretization.
        x_resolution_nm: Horizontal resolution for profile discretization.
        width_to_period_ratio: Land width fraction of one period.
        depth_nm: Groove depth in nanometers.
        left_wall_angle_deg: Left sidewall angle from horizontal.
        right_wall_angle_deg: Right sidewall angle from horizontal.
    """

    width_to_period_ratio: float = 0.67
    depth_nm: float = 14.9
    left_wall_angle_deg: float = 15.0
    right_wall_angle_deg: float = 15.0

    def profile_points(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the laminar profile for one period."""

        if not 0.0 < self.width_to_period_ratio < 1.0:
            raise ValueError("width_to_period_ratio must be in (0, 1).")
        if self.left_wall_angle_deg <= 0.0 or self.left_wall_angle_deg > 90.0:
            raise ValueError("left_wall_angle_deg must be in (0, 90].")
        if self.right_wall_angle_deg <= 0.0 or self.right_wall_angle_deg > 90.0:
            raise ValueError("right_wall_angle_deg must be in (0, 90].")

        groove_floor_nm = (1.0 - self.width_to_period_ratio) * self.period_nm
        left_wall_foot_nm = self.depth_nm / np.tan(np.deg2rad(self.left_wall_angle_deg))
        right_wall_foot_nm = self.depth_nm / np.tan(np.deg2rad(self.right_wall_angle_deg))
        land_nm = self.period_nm - groove_floor_nm - left_wall_foot_nm - right_wall_foot_nm

        boundary_tolerance_nm = 1e-12 * max(self.period_nm, self.depth_nm, 1.0)
        if land_nm < -boundary_tolerance_nm:
            raise ValueError(
                "LaminarGrating walls overlap: depth={depth:.3f} nm, "
                "left wall angle={left:.3f} deg, right wall angle={right:.3f} deg, "
                "period={period:.3f} nm, groove width={groove:.3f} nm, "
                "wall footprint={footprint:.3f} nm, available land={land:.3f} nm. "
                "Reduce depth, increase either wall angle, or adjust "
                "width_to_period_ratio."
                .format(
                    depth=self.depth_nm,
                    left=self.left_wall_angle_deg,
                    right=self.right_wall_angle_deg,
                    period=self.period_nm,
                    groove=groove_floor_nm,
                    footprint=left_wall_foot_nm + right_wall_foot_nm,
                    land=land_nm,
                )
            )
        land_nm = max(land_nm, 0.0)

        left_land_nm = land_nm / 2.0
        x_land_r = left_land_nm
        x_floor_l = x_land_r + left_wall_foot_nm
        x_floor_r = x_floor_l + groove_floor_nm
        x_land_l = x_floor_r + right_wall_foot_nm

        positions = np.array(
            [0.0, x_land_r, x_floor_l, x_floor_r, x_land_l, self.period_nm],
            dtype=float,
        )
        heights = np.array([0.0, 0.0, self.depth_nm, self.depth_nm, 0.0, 0.0], dtype=float)
        return positions, heights

    def _annotate_profile(self, axes: Any) -> None:
        """Mark the two sidewall angles relative to the horizontal."""
        positions, _ = self.profile_points()
        self._annotate_facet_angles(
            axes, left_foot=positions[1], left_run=positions[2] - positions[1],
            right_foot=self.period_nm + positions[4], right_run=positions[4] - positions[3],
            left_label=f"Left wall = {self.left_wall_angle_deg:g}°",
            right_label=f"Right wall = {self.right_wall_angle_deg:g}°",
            width_nm=self.period_nm,
        )

    def profile_depth_nm(self) -> float:
        """Return the laminar groove depth."""

        return float(self.depth_nm)


@dataclass
class BlazedGrating(BaseGrating):
    """Blazed grating profile.

    The legacy form uses a single blaze angle and an abrupt reset at the end
    of the period. When ``anti_blaze_angle_deg`` is provided, the profile is
    built as a two-facet triangle when ``anti_blaze_angle_deg`` is provided.

    Attributes:
        period_lpermm: Grating period in lines per millimeter.
        coating_stack: Optional coating stack configuration.
        substrate_material: Substrate material identifier.
        layer_material: Layer material identifier.
        layer_thickness_nm: Layer thickness in nanometers.
        top_cap_material: Optional top cap material identifier.
        top_cap_thickness_nm: Top cap thickness in nanometers.
        z_resolution_nm: Vertical resolution for profile discretization.
        x_resolution_nm: Horizontal resolution for profile discretization.
        blaze_angle_deg: Blaze angle in degrees.
        anti_blaze_angle_deg: Optional anti-blaze angle for two-facet triangle profile.
    """

    blaze_angle_deg: float = 0.9
    anti_blaze_angle_deg: float | None = None

    def __post_init__(self) -> None:
        """Set depth from the configured blaze geometry."""

        if self.blaze_angle_deg <= 0.0:
            raise ValueError("blaze_angle_deg must be > 0.")

        if self.anti_blaze_angle_deg is None:
            self.depth_nm = self.period_nm * np.tan(np.deg2rad(self.blaze_angle_deg))
            return

        if self.anti_blaze_angle_deg <= 0.0:
            raise ValueError("anti_blaze_angle_deg must be > 0 when provided.")

        blaze_tangent = np.tan(np.deg2rad(self.blaze_angle_deg))
        anti_blaze_tangent = np.tan(np.deg2rad(self.anti_blaze_angle_deg))
        self.depth_nm = (
            self.period_nm
            * blaze_tangent
            * anti_blaze_tangent
            / (blaze_tangent + anti_blaze_tangent)
        )

    def profile_points(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the blazed profile for one period."""

        if self.anti_blaze_angle_deg is not None:
            blaze_tangent = np.tan(np.deg2rad(self.blaze_angle_deg))
            anti_blaze_tangent = np.tan(np.deg2rad(self.anti_blaze_angle_deg))
            apex_x = self.period_nm * anti_blaze_tangent / (blaze_tangent + anti_blaze_tangent)
            positions = np.array([0.0, apex_x, self.period_nm], dtype=float)
            heights = np.array([0.0, self.depth_nm, 0.0], dtype=float)
            return positions, heights

        # Use a one-step drop at period end to emulate the sawtooth reset.
        edge_step_nm = max(self.x_resolution_nm, self.period_nm * 1e-6)
        x_peak = self.period_nm - edge_step_nm

        positions = np.array([0.0, x_peak, self.period_nm], dtype=float)
        heights = np.array([0.0, self.depth_nm, 0.0], dtype=float)
        return positions, heights

    def _annotate_profile(self, axes: Any) -> None:
        """Mark the blaze and anti-blaze angles, including the legacy reset."""
        positions, _ = self.profile_points()
        anti_blaze = 90.0 if self.anti_blaze_angle_deg is None else self.anti_blaze_angle_deg
        self._annotate_facet_angles(
            axes, left_foot=0.0, left_run=positions[1],
            right_foot=2.0 * self.period_nm, right_run=self.period_nm - positions[1],
            left_label=f"Blaze = {self.blaze_angle_deg:g}°",
            right_label=f"Anti-blaze = {anti_blaze:g}°" + (" (reset)" if self.anti_blaze_angle_deg is None else ""),
            width_nm=self.period_nm,
        )

    def profile_depth_nm(self) -> float:
        """Return the blazed groove depth derived from blaze geometry."""

        return float(self.depth_nm)


@dataclass
class DoubleBlazedGrating(BaseGrating):
    """Blazed profile with two rising facets and one falling facet.

    Going along x from the foot at ``x = 0``, the surface rises at
    ``blaze_angle_1_deg``, continues at ``blaze_angle_2_deg`` up to the apex,
    then falls at ``anti_blaze_angle_deg`` back to zero at the end of the period.

    The kink is convex when the upper facet is shallower and concave when it is
    steeper. Equal angles, or ``second_facet_fraction = 1``, give a plain blazed
    profile, and ``blaze_angle_1_deg = 0`` gives a flat land at the valley.

    Attributes:
        blaze_angle_1_deg: Angle of the lower rising facet, in degrees, from 0 up
            to but not including 90.
        blaze_angle_2_deg: Angle of the upper rising facet, in degrees, between 0
            and 90 (exclusive).
        anti_blaze_angle_deg: Angle of the falling facet, in degrees.
        second_facet_fraction: Share of the rising width taken by the upper
            facet, ``A2 / (A1 + A2)``, above 0 and at most 1.
    """

    blaze_angle_1_deg: float = 1.5
    blaze_angle_2_deg: float = 0.75
    anti_blaze_angle_deg: float = 30.0
    second_facet_fraction: float = 0.5

    def __post_init__(self) -> None:
        """Validate the geometry and discretization inputs."""

        if not np.isfinite(self.period_lpermm) or self.period_lpermm <= 0:
            raise ValueError("period_lpermm must be finite and greater than 0.")
        if not np.isfinite(self.x_resolution_nm) or self.x_resolution_nm <= 0:
            raise ValueError("x_resolution_nm must be finite and greater than 0 nm.")
        if not 0.0 <= self.blaze_angle_1_deg < 90.0:
            raise ValueError("blaze_angle_1_deg must be in [0, 90).")
        if not 0.0 < self.blaze_angle_2_deg < 90.0:
            raise ValueError("blaze_angle_2_deg must be in (0, 90).")
        if not 0.0 < self.anti_blaze_angle_deg <= 90.0:
            raise ValueError("anti_blaze_angle_deg must be in (0, 90].")
        if not 0.0 < self.second_facet_fraction <= 1.0:
            raise ValueError("second_facet_fraction must be in (0, 1].")

    def _facet_geometry(self) -> tuple[float, float, float, float]:
        """Return the facet rises and widths ``(h1, h2, a1, a2)`` in nm."""

        tan_1 = np.tan(np.deg2rad(self.blaze_angle_1_deg))
        tan_2 = np.tan(np.deg2rad(self.blaze_angle_2_deg))
        cot_anti = 1.0 / np.tan(np.deg2rad(self.anti_blaze_angle_deg))
        share = self.second_facet_fraction
        # Written with tangents so that blaze_angle_1_deg = 0 and share = 1 stay finite.
        ratio_1 = tan_1 * cot_anti
        ratio_2 = tan_2 * cot_anti
        # upper_base is the width of the triangle above the kink height.
        upper_base = self.period_nm * share / (
            share + (1.0 - share) * (1.0 + ratio_1) / (1.0 + ratio_2)
        )
        a1 = (self.period_nm - upper_base) / (1.0 + ratio_1)
        a2 = upper_base / (1.0 + ratio_2)
        return float(a1 * tan_1), float(a2 * tan_2), float(a1), float(a2)

    @property
    def depth_nm(self) -> float:
        """Return the total groove depth from the facet angles."""

        h1, h2, _, _ = self._facet_geometry()
        return h1 + h2

    def profile_points(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the double blazed profile for one period."""

        h1, h2, a1, a2 = self._facet_geometry()
        if a1 == 0.0:
            # Without a lower facet the kink would repeat the foot point.
            return (
                np.array([0.0, a2, self.period_nm], dtype=float),
                np.array([0.0, h2, 0.0], dtype=float),
            )
        positions = np.array([0.0, a1, a1 + a2, self.period_nm], dtype=float)
        heights = np.array([0.0, h1, h1 + h2, 0.0], dtype=float)
        return positions, heights

    def _annotate_profile(self, axes: Any) -> None:
        """Mark the two blaze angles and the anti-blaze angle."""

        h1, _, a1, a2 = self._facet_geometry()
        if a1 == 0.0:
            self._annotate_facet_angles(
                axes, left_foot=0.0, left_run=a2,
                right_foot=2.0 * self.period_nm, right_run=self.period_nm - a2,
                left_label=f"Blaze 2 = {self.blaze_angle_2_deg:g}°",
                right_label=f"Anti-blaze = {self.anti_blaze_angle_deg:g}°",
                width_nm=self.period_nm,
            )
            return
        self._annotate_facet_angles(
            axes, left_foot=0.0, left_run=a1, left_height=h1,
            right_foot=2.0 * self.period_nm, right_run=self.period_nm - a1 - a2,
            left_label=f"Blaze 1 = {self.blaze_angle_1_deg:g}°",
            right_label=f"Anti-blaze = {self.anti_blaze_angle_deg:g}°",
            width_nm=self.period_nm,
        )
        axes.annotate(
            f"Blaze 2 = {self.blaze_angle_2_deg:g}°\n"
            f"Upper facet share p = {self.second_facet_fraction:g}",
            xy=(self.period_nm + a1 + 0.5 * a2, h1 + 0.5 * (self.depth_nm - h1)),
            xytext=(self.period_nm + a1 + 0.5 * a2, 1.3 * self.depth_nm),
            ha="center",
            color="#9c3b10",
            arrowprops={"arrowstyle": "-", "color": "#9c3b10", "linewidth": 1.0},
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )

    def profile_depth_nm(self) -> float:
        """Return the total groove depth derived from the facet angles."""

        return self.depth_nm
