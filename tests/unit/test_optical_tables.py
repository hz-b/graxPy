"""Table selection, range errors and user tables."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import grax
import grax.optical_tables as optical_tables
from grax.materials import resolve_refractive_index


@pytest.fixture(autouse=True)
def _no_registered_directories(monkeypatch):
    """Keep tables registered by one test away from the others."""

    monkeypatch.setattr(optical_tables, "_extra_directories", [])


def _grating(layer="Al", cap=None):
    return grax.BlazedGrating(
        period_lpermm=1200,
        blaze_angle_deg=6.2,
        coating_stack=grax.SingleLayerStack(
            substrate_material="Si",
            layer_material=layer,
            layer_thickness_nm=60.0,
            top_cap_material=cap,
            top_cap_thickness_nm=25.0 if cap is not None else 0.0,
        ),
    )


def test_shipped_tables_cover_the_vacuum_ultraviolet():
    ids = {table.id for table in grax.available_optical_tables()}
    assert ids >= {
        "al-rakic-1995",
        "mgf2-rodriguez-de-marcos-2017",
        "sio2-rodriguez-de-marcos-2016",
        "si-franta-2017",
    }
    for table in grax.available_optical_tables():
        assert table.covers([3.7, 40.0])
        assert table.source


@pytest.mark.parametrize(
    "material",
    ["Al", grax.MaterialSpec("MgF2", 3.15), grax.MaterialSpec("Al", table="henke")],
)
def test_energies_outside_every_choice_raise_instead_of_clamping(material):
    with pytest.raises(grax.OpticalRangeError):
        resolve_refractive_index(material, 0.001)


def test_henke_is_used_where_it_covers_and_a_measured_table_below():
    assert resolve_refractive_index("Al", 100.0) == resolve_refractive_index(
        grax.MaterialSpec("Al", table="henke"), 100.0
    )
    table = grax.get_optical_table("al-rakic-1995")
    assert resolve_refractive_index("Al", 10.0) == table.refractive_index(10.0)
    with pytest.raises(grax.OpticalRangeError, match="al-rakic-1995"):
        resolve_refractive_index(grax.MaterialSpec("Al", table="henke"), 10.0)


def test_one_table_serves_a_whole_run_where_one_can():
    report = grax.check_optical_tables(_grating(), [10.0, 100.0])
    checks = {check.material: check for check in report.checks}
    # Henke covers 100 eV, but the run also needs 10 eV and Al has one table for both.
    assert checks["Al"].table_id == "al-rakic-1995" and not checks["Al"].combined
    assert checks["Si"].table_id == "henke+si-franta-2017" and checks["Si"].combined
    assert report.ok


def test_tables_are_combined_by_energy_and_reported():
    report = grax.check_optical_tables(grax.MaterialSpec("Si"), [10.0, 35.0, 100.0])
    check = report.checks[0]
    assert [segment["table_id"] for segment in check.segments] == ["si-franta-2017", "henke"]
    assert check.segments[0]["energy_range_ev"][0] == 10.0
    assert check.segments[1]["energy_range_ev"][1] == 100.0
    assert check.title.startswith("Combined:") and check.record()["segments"]

    with pytest.warns(UserWarning, match="combined"):
        pinned = grax.apply_optical_tables(grax.MaterialSpec("Si"), report)
    table = grax.get_optical_table("si-franta-2017")
    assert resolve_refractive_index(pinned, 10.0) == table.refractive_index(10.0)
    assert resolve_refractive_index(pinned, 35.0) == resolve_refractive_index(
        grax.MaterialSpec("Si", table="henke"), 35.0
    )
    # The recorded id gives the same data back, in workers and on a restart.
    assert grax.MaterialSpec("Si", table=check.table_id) == pinned
    assert pickle.loads(pickle.dumps(pinned)) == pinned
    again = grax.check_optical_tables(
        grax.MaterialSpec("Si"), [10.0, 100.0], choices={"Si": check.table_id}
    )
    assert again.ok and again.checks[0].table_id == check.table_id


def test_a_chosen_single_table_is_not_extended():
    report = grax.check_optical_tables(
        grax.MaterialSpec("Si"), [10.0, 100.0], choices={"Si": "si-franta-2017"}
    )
    assert not report.ok and "Automatic combines" in report.message


def test_only_energies_without_any_data_are_flagged():
    report = grax.check_optical_tables(grax.MaterialSpec("Si"), [0.001, 10.0, 100.0])
    assert report.checks[0].energies_outside_ev == (0.001,)


def test_density_cannot_be_varied_with_combined_tables():
    materials = [grax.MaterialSpec("Si", density) for density in (2.2, 2.33)]
    report = grax.check_optical_tables(materials, [10.0, 100.0])
    assert not report.ok and "density" in report.message


def test_results_from_earlier_versions_are_recognised():
    affected = grax.clamped_by_earlier_versions(["Al", "Pt"], [10.0, 20.0, 100.0])
    assert [item["material"] for item in affected] == ["Al"]
    assert affected[0]["energies_ev"] == [10.0, 20.0]


def test_pinning_leaves_henke_materials_and_the_input_unchanged():
    grating = _grating()
    high = grax.check_optical_tables(grating, [100.0])
    assert grax.apply_optical_tables(grating, high) is grating

    low = grax.apply_optical_tables(grating, grax.check_optical_tables(grating, [10.0]))
    assert low.coating_stack.layer_material.table.id == "al-rakic-1995"
    assert grating.coating_stack.layer_material == "Al"
    restored = pickle.loads(pickle.dumps(low))
    assert restored.coating_stack.layer_material == low.coating_stack.layer_material


def test_user_choice_overrides_the_automatic_one():
    report = grax.check_optical_tables(_grating(), [35.0], choices={"Al": "al-rakic-1995"})
    assert {check.material: check.table_id for check in report.checks} == {
        "Al": "al-rakic-1995",
        "Si": "henke",
    }


def test_density_cannot_be_varied_with_a_measured_table():
    gratings = [_grating(grax.MaterialSpec("Al", density)) for density in (2.5, 2.7)]
    report = grax.check_optical_tables(gratings, [10.0])
    assert not report.ok and "density" in report.message


def test_batch_stops_before_running_when_an_energy_is_not_covered(tmp_path):
    runner = grax.BatchSimulationRunner(checkpoint_dir=tmp_path / "run", show_progress=False)
    cases = grax.fixed_angle_cases(grating=_grating(), energies_ev=[0.001, 100.0], grazing_angle_deg=80.0)
    with pytest.raises(grax.OpticalRangeError):
        list(runner.run_cases(cases))
    assert not (tmp_path / "run").exists()


def test_batch_records_the_tables_it_used():
    runner = grax.BatchSimulationRunner(fourier_orders=3, show_progress=False, on_error="fail_fast")
    cases = grax.fixed_angle_cases(
        grating=_grating(cap=grax.MaterialSpec("MgF2", 3.15)),
        energies_ev=[8.0],
        grazing_angle_deg=80.0,
    )
    (result,) = list(runner.run_cases(cases))
    assert result.status == "ok"
    assert {record["table_id"] for record in runner.optical_tables} == {
        "al-rakic-1995",
        "mgf2-rodriguez-de-marcos-2017",
        "si-franta-2017",
    }


def test_user_table_is_an_extra_choice_for_any_material_name(tmp_path):
    source = tmp_path / "resist.txt"
    source.write_text("# measured\nwavelength_nm n k\n100 1.2 0.1\n400 1.5 0.0\n", encoding="utf-8")
    table = grax.add_optical_table(source, "Photoresist", tmp_path / "materials")
    assert table.id.startswith("user-photoresist-")
    assert table.energy_range_ev == pytest.approx((3.0996, 12.398), rel=1e-4)
    assert resolve_refractive_index("Photoresist", 12.39842) == pytest.approx(complex(1.2, 0.1), rel=1e-4)
    grax.remove_optical_table(table.id, tmp_path / "materials")
    assert grax.available_optical_tables("Photoresist") == ()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("10 1.0 0.1\n20 1.0 0.1\n", "No header"),
        ("energy_eV,n,k\n10,1.0,-0.1\n20,1.0,0.1\n", "must not be negative"),
        ("energy_eV,n,k\n10,1.0,0.1\n10,1.0,0.1\n", "only once"),
        ("energy_eV,n,k\n10,one,0.1\n", "not a number"),
    ],
)
def test_unreadable_files_are_refused(text, message):
    with pytest.raises(ValueError, match=message):
        optical_tables.parse_optical_constants(text)


def test_delta_beta_files_are_read_as_given():
    energy, delta, beta = optical_tables.parse_optical_constants(
        "Energy(eV)\tDelta\tBeta\n200 0.002 0.001\n100 0.004 0.002\n"
    )
    assert energy.tolist() == [100.0, 200.0]
    assert delta.tolist() == [0.004, 0.002]
    assert np.all(beta > 0)


def test_an_included_table_can_be_deleted_from_a_folder_and_restored(tmp_path):
    folder = tmp_path / "tables"
    grax.remove_optical_table("al-rakic-1995", folder)
    listed = grax.available_optical_tables("Al", directories=[folder])
    assert "al-rakic-1995" not in [table.id for table in listed]
    assert [table.id for table in grax.hidden_optical_tables(folder)] == ["al-rakic-1995"]
    report = grax.check_optical_tables(grax.MaterialSpec("Al"), [10.0], directories=[folder])
    assert not report.ok
    # Other folders still see it.
    assert grax.check_optical_tables(grax.MaterialSpec("Al"), [10.0], directories=[]).ok

    grax.restore_optical_table("al-rakic-1995", folder)
    assert grax.check_optical_tables(grax.MaterialSpec("Al"), [10.0], directories=[folder]).ok
    with pytest.raises(ValueError):
        grax.restore_optical_table("al-rakic-1995", folder)
