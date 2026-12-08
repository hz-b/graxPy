# ruff: noqa: D100,D103

from __future__ import annotations

import io
import time
from pathlib import Path
from urllib.error import HTTPError

import pytest
from werkzeug.datastructures import MultiDict

import grax.palik
from grax.web.app import create_app
from grax.web.files import read_json, write_json_atomically
from grax.web.grating_forms import _spec_from_form
from grax.web.persistence import GratingStore, PlaneMirrorStore
from grax.web.pgm_jobs import create_pgm_run, mirror_from_form, parse_pgm_form, pgm_store
from grax.web.pgm_presets import DEFAULT_PGM_PRESET, PGM_PRESETS
from grax.web.run_state import _active_runs

pytest.importorskip("flask")

GRATING = {
    "name": "NIM",
    "grating_type": "blazed",
    "period_lpermm": "1200",
    "x_resolution_nm": "4.0",
    "z_resolution_nm": "1.0",
    "blaze_angle_deg": "6.2",
    "anti_blaze_angle_deg": "",
    "stack_type": "single_layer",
    "substrate_material": "Si",
    "layer_material": "Al",
    "layer_thickness_nm": "60.0",
}
RUN = {
    "workflow": "energy_sweep",
    "energy_start_ev": "8",
    "energy_stop_ev": "10",
    "energy_points": "2",
    "grazing_angle_deg": "80",
    "diffraction_order": "1",
    "fourier_orders": "3",
    "polarization": "p",
}
MIRROR = {
    "mirror_name": "Al mirror",
    "stack_type": "single_layer",
    "substrate_material": "Si",
    "layer_material": "Al",
    "layer_thickness_nm": "30",
}
SCAN = {
    "scan_mode": "energy_sweep",
    "energy_min": "8",
    "energy_max": "10",
    "energy_points": "3",
    "fixed_angle_deg": "45",
    "polarization": "p",
    "roughness_sigma_nm": "0",
    "grading_mode": "none",
}


@pytest.fixture
def app(tmp_path: Path):
    return create_app(data_dir=tmp_path)


def _wait_for_completion(manifest_path: Path, app=None) -> dict:
    """Wait for a run to finish.

    With ``app``, also wait for the worker thread to end, so the manifest is not
    written again afterwards (the worker records its elapsed time last).
    """
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        manifest = read_json(manifest_path)
        if manifest["status"] in {"completed", "failed", "error"}:
            if app is None:
                return manifest
            active = _active_runs(app).get(manifest["id"])
            worker = active.worker_thread if active is not None else None
            if worker is not None:
                worker.join(max(deadline - time.monotonic(), 0.0))
                assert not worker.is_alive(), "The run did not finish."
            return read_json(manifest_path)
        time.sleep(0.05)
    raise AssertionError("The run did not finish.")


def _grating_id(client, tmp_path: Path) -> str:
    assert client.post("/gratings", data=GRATING).status_code == 302
    return GratingStore(tmp_path / "saved_gratings").list()[0]["id"]


def _check(client, context: str, object_id: str, form: dict) -> dict:
    data = {**form, "optical_context": context, "optical_object_id": object_id}
    return client.post("/_materials/check", data=data).get_json()


def test_grating_form_is_told_which_tables_and_which_field_is_wrong(app, tmp_path) -> None:
    client = app.test_client()
    grating_id = _grating_id(client, tmp_path)

    answer = _check(client, "grating_run", grating_id, RUN)
    assert answer["ok"] is True
    assert {table["material"]: table["table_id"] for table in answer["tables"]} == {
        "Al": "al-rakic-1995",
        "Si": "si-franta-2017",
    }

    answer = _check(client, "grating_run", grating_id, {**RUN, "energy_stop_ev": "100"})
    assert answer["ok"] is True
    tables = {table["material"]: table for table in answer["tables"]}
    assert tables["Si"]["combined"] is True
    assert [part["table_id"] for part in tables["Si"]["segments"]] == ["si-franta-2017", "henke"]
    assert tables["Al"]["combined"] is False

    answer = _check(client, "grating_run", grating_id, {**RUN, "energy_start_ev": "0.001"})
    assert answer["ok"] is False
    assert "Si" in answer["message"]
    assert answer["invalid_fields"] == ["energy_start_ev"]


def test_combined_run_names_its_tables_and_can_be_restarted(app, tmp_path) -> None:
    client = app.test_client()
    grating_id = _grating_id(client, tmp_path)
    form = {**RUN, "energy_stop_ev": "100"}
    assert client.post(f"/gratings/{grating_id}/runs", data=form).status_code == 302
    (manifest_path,) = (tmp_path / "runs").glob("*/manifest.json")
    manifest = _wait_for_completion(manifest_path)
    assert manifest["status"] == "completed", manifest.get("error_text")
    records = {record["material"]: record for record in manifest["optical_tables"]}
    assert records["Si"]["table_id"] == "henke+si-franta-2017"
    assert "Combined:" in client.get(f"/runs/{manifest['id']}").get_data(as_text=True)

    assert client.post(f"/runs/{manifest['id']}/restart").status_code == 302
    restarted = _wait_for_completion(manifest_path)
    assert restarted["status"] == "completed", restarted.get("error_text")
    assert restarted["optical_tables"] == manifest["optical_tables"]


def test_upload_from_a_run_form_answers_with_the_new_table(app, tmp_path) -> None:
    client = app.test_client()
    headers = {"Accept": "application/json"}
    upload = {"material": "Al", "table_file": (io.BytesIO(b"energy_eV,n,k\n5,0.2,2\n20,0.7,0.1\n"), "a.csv")}
    answer = client.post("/materials", data=upload, headers=headers).get_json()
    assert answer["id"].startswith("user-al-") and answer["energy_range_ev"] == [5.0, 20.0]

    bad = {"material": "Al", "table_file": (io.BytesIO(b"1 2 3\n"), "a.txt")}
    response = client.post("/materials", data=bad, headers=headers)
    assert response.status_code == 422 and "header" in response.get_json()["error"]


def test_uncovered_grating_run_creates_nothing(app, tmp_path) -> None:
    client = app.test_client()
    grating_id = _grating_id(client, tmp_path)
    response = client.post(f"/gratings/{grating_id}/runs", data={**RUN, "energy_start_ev": "0.001"})
    assert response.status_code >= 400
    assert not list((tmp_path / "runs").glob("*"))


def test_grating_run_records_tables_and_a_refused_restart_keeps_results(app, tmp_path) -> None:
    client = app.test_client()
    grating_id = _grating_id(client, tmp_path)
    assert client.post(f"/gratings/{grating_id}/runs", data=RUN).status_code == 302
    (manifest_path,) = (tmp_path / "runs").glob("*/manifest.json")
    manifest = _wait_for_completion(manifest_path)
    assert manifest["status"] == "completed", manifest.get("error_text")
    assert {record["table_id"] for record in manifest["optical_tables"]} == {
        "al-rakic-1995",
        "si-franta-2017",
    }
    assert b"al" in client.get(f"/runs/{manifest['id']}").data.lower()

    # A saved run from an older version, with energies no table covers.
    manifest["run_input"]["energy_start_ev"] = "0.001"
    write_json_atomically(manifest_path, manifest)
    results = manifest_path.parent / "all_orders.csv"
    assert results.exists()
    response = client.post(f"/runs/{manifest['id']}/restart")
    assert response.status_code >= 400
    assert results.exists()


def test_mirror_scan_uses_and_records_measured_tables(app, tmp_path) -> None:
    client = app.test_client()
    assert client.post("/plane-mirrors", data=MIRROR).status_code == 302
    mirror_id = PlaneMirrorStore(tmp_path / "saved_plane_mirrors").list()[0]["id"]

    answer = _check(client, "mirror_run", mirror_id, SCAN)
    assert answer["ok"] is True
    answer = _check(client, "mirror_run", mirror_id, {**SCAN, "energy_min": "0.001"})
    assert answer["ok"] is False
    assert "energy_min" in answer["invalid_fields"]

    data = {**SCAN, "optical_table__Al": "henke"}
    assert client.post(f"/plane-mirrors/{mirror_id}/runs", data=data).status_code == 422
    assert not list((tmp_path / "runs").glob("*"))

    assert client.post(f"/plane-mirrors/{mirror_id}/runs", data=SCAN).status_code == 302
    (manifest_path,) = (tmp_path / "runs").glob("*/manifest.json")
    manifest = _wait_for_completion(manifest_path, app)
    assert manifest["status"] == "completed", manifest.get("error_text")
    assert "al-rakic-1995" in {record["table_id"] for record in manifest["optical_tables"]}
    assert b"Optical data" in client.get(f"/plane-mirror-runs/{manifest['id']}").data
    assert "optical_table__Al" not in manifest["cases"][0]["stack"]

    # A run saved by an older version records its tables when computed again.
    del manifest["optical_tables"]
    write_json_atomically(manifest_path, manifest)
    assert client.post(f"/plane-mirror-runs/{manifest['id']}/restart").status_code == 302
    restarted = _wait_for_completion(manifest_path)
    assert restarted["status"] == "completed", restarted.get("error_text")
    assert "al-rakic-1995" in {record["table_id"] for record in restarted["optical_tables"]}


def test_computing_an_old_run_again_records_its_tables_and_drops_the_warning(app, tmp_path) -> None:
    client = app.test_client()
    grating_id = _grating_id(client, tmp_path)
    assert client.post(f"/gratings/{grating_id}/runs", data=RUN).status_code == 302
    (manifest_path,) = (tmp_path / "runs").glob("*/manifest.json")
    manifest = _wait_for_completion(manifest_path, app)
    del manifest["optical_tables"]  # As saved by an older version.
    write_json_atomically(manifest_path, manifest)
    page = f"/runs/{manifest['id']}"
    assert "Calculate it again" in client.get(page).get_data(as_text=True)

    assert client.post(f"{page}/restart").status_code == 302
    restarted = _wait_for_completion(manifest_path)
    assert restarted["status"] == "completed", restarted.get("error_text")
    assert {record["table_id"] for record in restarted["optical_tables"]} == {
        "al-rakic-1995",
        "si-franta-2017",
    }
    assert "Calculate it again" not in client.get(page).get_data(as_text=True)


def test_pgm_run_refuses_energies_without_data(tmp_path) -> None:
    parameters = PGM_PRESETS[DEFAULT_PGM_PRESET]["parameters"]
    values = {
        **parse_pgm_form({key: str(value) for key, value in parameters.items()}),
        "energy_min_eV": 0.001,
    }
    spec = {**_spec_from_form(GRATING, require_name=False), "name": "g", "id": None}
    with pytest.raises(ValueError, match="eV"):
        create_pgm_run(
            tmp_path,
            grating=spec,
            mirror=mirror_from_form(MultiDict(MIRROR)),
            values=values,
            display_name="x",
        )
    assert not pgm_store(tmp_path).list()


def test_multilayer_study_checks_survey_and_scan_energies_together(app, tmp_path) -> None:
    client = app.test_client()
    form = {"display_name": "VUV", "target_energy_ev": "0.001"}
    answer = _check(client, "multilayer_design", "", form)
    assert answer["ok"] is False
    assert "target_energy_ev" in answer["invalid_fields"]
    assert client.post("/multilayer-design", data=form).status_code == 400
    assert not list((tmp_path / "multilayer_designs").glob("*/manifest.json"))


def test_own_table_can_be_uploaded_chosen_and_deleted(app, tmp_path) -> None:
    client = app.test_client()
    upload = {
        "material": "Al",
        "title": "My aluminium",
        "table_file": (io.BytesIO(b"energy_eV,n,k\n5,0.2,2.0\n20,0.7,0.1\n"), "al.csv"),
    }
    assert client.post("/materials", data=upload).status_code == 302
    page = client.get("/materials").get_data(as_text=True)
    assert "My aluminium" in page and "al-rakic-1995" in page
    (stored,) = (tmp_path / "materials").glob("user-al-*.csv")

    grating_id = _grating_id(client, tmp_path)
    answer = _check(client, "grating_run", grating_id, {**RUN, "optical_table__Al": stored.stem})
    assert {table["material"]: table["table_id"] for table in answer["tables"]}["Al"] == stored.stem

    assert client.post(f"/materials/{stored.stem}/delete").status_code == 302
    assert not stored.exists()
    assert client.post("/materials/no-such-table/delete").status_code == 404


def test_unreadable_upload_is_refused(app, tmp_path) -> None:
    upload = {"material": "Al", "table_file": (io.BytesIO(b"1 2 3\n"), "al.txt")}
    assert app.test_client().post("/materials", data=upload).status_code == 422
    assert not list((tmp_path / "materials").glob("*"))


def test_old_results_with_clamped_data_are_flagged(app, tmp_path) -> None:
    client = app.test_client()
    grating_id = _grating_id(client, tmp_path)
    spec = GratingStore(tmp_path / "saved_gratings").load(grating_id)
    manifest = {
        "id": "old-run",
        "status": "completed",
        "workflow": "energy_sweep",
        "grating_id": grating_id,
        "grating_name": "NIM",
        "grating_spec": spec,
        "created_at": "2026-01-01T00:00:00",
        "cases": [{"energy_ev": 10.0, "grazing_angle_deg": 80.0, "selected_efficiency": 0.1, "status": "ok"}],
    }
    path = tmp_path / "runs" / "old-run" / "manifest.json"
    path.parent.mkdir(parents=True)
    write_json_atomically(path, manifest)
    assert "Calculate it again" in client.get("/runs/old-run").get_data(as_text=True)

    manifest["cases"][0]["energy_ev"] = 100.0
    write_json_atomically(path, manifest)
    assert "Calculate it again" not in client.get("/runs/old-run").get_data(as_text=True)


def test_palik_tables_are_downloaded_from_the_page(app, tmp_path, monkeypatch) -> None:
    def fake_urlopen(url, timeout):
        if not url.endswith("/Al.nk"):
            raise HTTPError(url, 404, "Not Found", None, None)
        return io.BytesIO(
            b";L Energy[eV] Wavelength[cm-1] Wavelength[um] n k\n 20. 1 0.06 0.8 0.4\n 10. 1 0.12 0.7 0.5\n"
        )

    monkeypatch.setattr(grax.palik, "urlopen", fake_urlopen)
    client = app.test_client()
    response = client.post("/materials/palik", data={"names": ["Al", "Nope"]}, follow_redirects=True)
    page = response.get_data(as_text=True)
    assert "Downloaded 1 Palik tables for Al." in page
    assert "no Palik file named" in page
    assert list((tmp_path / "materials").glob("palik-al-*.csv"))
    assert "(downloaded)" in page and "https://doi.org/10.1016/C2009-0-20920-2" in page

    grating_id = _grating_id(client, tmp_path)
    answer = _check(client, "grating_run", grating_id, RUN)
    options = {table["material"]: [option["id"] for option in table["options"]] for table in answer["tables"]}
    assert any(table_id.startswith("palik-al-") for table_id in options["Al"])


def test_included_table_can_be_deleted_and_restored(app, tmp_path) -> None:
    client = app.test_client()
    grating_id = _grating_id(client, tmp_path)
    assert client.post("/materials/si-franta-2017/delete").status_code == 302
    page = client.get("/materials").get_data(as_text=True)
    assert "Deleted included tables" in page and "Automatic:" in page
    answer = _check(client, "grating_run", grating_id, RUN)
    silicon = next(table for table in answer["tables"] if table["material"] == "Si")
    assert answer["ok"] is False
    assert "si-franta-2017" not in [option["id"] for option in silicon["options"]]

    assert client.post("/materials/si-franta-2017/restore").status_code == 302
    assert _check(client, "grating_run", grating_id, RUN)["ok"] is True
    assert client.post("/materials/si-franta-2017/restore").status_code == 404


def test_a_table_gives_n_and_k_for_its_plot(app, tmp_path) -> None:
    client = app.test_client()
    upload = {"material": "Al", "table_file": (io.BytesIO(b"energy_eV,n,k\n5,0.2,2\n20,0.7,0.1\n"), "a.csv")}
    answer = client.post("/materials", data=upload, headers={"Accept": "application/json"}).get_json()
    values = client.get(f"/materials/{answer['id']}/data").get_json()
    assert values["energy_ev"] == [5.0, 20.0]
    assert values["n"] == pytest.approx([0.2, 0.7]) and values["k"] == [2.0, 0.1]
    assert client.get("/materials/no-such-table/data").status_code == 404
    assert "data-plot-table" in client.get("/materials").get_data(as_text=True)
