// Shows which optical table each material uses and flags energies without data.
// grax decides both; this only sends the form and displays the answer.

const OPTICAL_PREFIX = "optical_table__";
const OPTICAL_UPLOAD = "__upload__"; // menu entry, never sent as a choice

function opticalFormData(panel, form) {
  const data = new FormData(form);
  data.set("optical_context", panel.dataset.opticalContext);
  data.set("optical_object_id", panel.dataset.opticalObjectId);
  for (const other of document.querySelectorAll("form[data-optical-prefix]")) {
    for (const [name, value] of new FormData(other)) data.append(other.dataset.opticalPrefix + name, value);
  }
  return data;
}

function formatEnergy(value) {
  return String(parseFloat(Number(value).toPrecision(4)));
}

function formatEnergyRange(range) {
  return range ? `${formatEnergy(range[0])} to ${formatEnergy(range[1])} eV` : "range unknown";
}

function markEnergyFields(form, answer) {
  form.querySelectorAll("[data-optical-invalid]").forEach((field) => {
    field.classList.remove("is-invalid");
    field.removeAttribute("aria-invalid");
    field.removeAttribute("data-optical-invalid");
  });
  if (answer.ok !== false) return;
  const fields = answer.invalid_fields.flatMap((name) => [...form.querySelectorAll(`[name="${name}"]`)]);
  if (answer.energies_outside_ev.length) {
    // Energy values typed into parameter variations have no field name.
    form.querySelectorAll("select.custom-grid-parameter").forEach((select) => {
      if (select.value !== "energy_ev") return;
      const axis = select.closest(".custom-grid-card");
      axis?.querySelectorAll("input:not([type=hidden]), textarea").forEach((field) => {
        if (field.offsetParent) fields.push(field); // not the hidden range inputs
      });
    });
  }
  fields.forEach((field) => {
    field.classList.add("is-invalid");
    field.setAttribute("aria-invalid", "true");
    field.dataset.opticalInvalid = "true";
  });
}

function renderOpticalTables(panel, answer, uploads) {
  const list = panel.querySelector("[data-optical-list]");
  const error = panel.querySelector("[data-optical-error]");
  panel.hidden = false;
  error.hidden = answer.ok !== false;
  error.textContent = answer.ok === false ? answer.message : "";
  const focused = document.activeElement;
  list.replaceChildren(...answer.tables.map((table) => {
    const row = document.createElement("div");
    row.className = "optical-table-row";
    const label = document.createElement("label");
    label.textContent = table.material;
    const select = document.createElement("select");
    select.name = `${OPTICAL_PREFIX}${table.material}`;
    let automatic = "Automatic";
    if (!table.choice && table.ok) automatic += table.combined ? ": combined tables" : `: ${table.title}`;
    select.append(new Option(automatic, ""));
    table.options.forEach((option) => {
      const text = `${option.title}, ${formatEnergyRange(option.energy_range_ev)}${option.covers ? "" : " (does not cover)"}`;
      select.append(new Option(text, option.id));
    });
    select.append(new Option("Upload your own table…", OPTICAL_UPLOAD));
    select.value = table.choice;
    select.addEventListener("change", (event) => {
      if (select.value !== OPTICAL_UPLOAD) {
        uploads.close(table.material);
        return;
      }
      // Keep the current choice while the file is picked.
      event.stopPropagation();
      select.value = table.choice;
      uploads.open(table.material, row);
    });
    select.classList.toggle("is-invalid", !table.ok);
    label.append(select);
    const note = document.createElement("p");
    note.className = "subtle optical-table-note";
    // A table that does not fit is not used; the message above says why.
    const parts = [];
    if (table.ok && table.combined) {
      const pieces = table.segments.map((part) => `${part.title} from ${formatEnergyRange(part.energy_range_ev)}`);
      parts.push(`Combining tables, because none covers the whole run: ${pieces.join("; ")}.`);
      parts.push("Results may step where the tables change.");
      if (table.density_used) parts.push("The density applies to the Henke part only.");
      note.classList.add("is-combined");
    } else if (table.ok) {
      parts.push(`Using ${table.title}, ${formatEnergyRange(table.energy_range_ev)}.`);
    }
    if (table.ok && table.source) parts.push(table.source + ".");
    if (table.ok && !table.density_used) parts.push("The density is not used with this table.");
    note.textContent = parts.join(" ");
    row.append(label, note);
    uploads.keep(table.material, row);
    return row;
  }));
  // Rebuilding the rows drops the focus.
  if (focused?.name?.startsWith(OPTICAL_PREFIX)) list.querySelector(`[name="${focused.name}"]`)?.focus();
  else if (focused?.closest("[data-optical-upload]")) focused.focus();
}

// The upload fields under a material. They outlive the rows, which are rebuilt
// after every check, so a picked file is not lost.
function opticalUploads(panel, check) {
  const template = panel.querySelector("[data-optical-upload-template]");
  const open = new Map();

  const close = (material) => {
    open.get(material)?.remove();
    open.delete(material);
  };

  const send = async (material, box) => {
    const field = (name) => box.querySelector(`[data-upload="${name}"]`);
    const status = box.querySelector("[data-upload-status]");
    const button = box.querySelector("[data-upload-add]");
    const data = new FormData();
    data.set("material", material);
    data.set("title", field("title").value);
    data.set("source", field("source").value);
    if (field("table_file").files[0]) data.set("table_file", field("table_file").files[0]);
    button.disabled = true;
    status.textContent = "Adding…";
    status.classList.remove("is-error");
    try {
      const response = await fetch(template.dataset.uploadUrl, {
        method: "POST", body: data, headers: { Accept: "application/json" },
      });
      const answer = await response.json();
      if (!response.ok) throw new Error(answer.error);
      close(material);
      await check(); // lists the new table
      const select = panel.querySelector(`[name="${OPTICAL_PREFIX}${material}"]`);
      if (!select) return;
      select.value = answer.id;
      await check(); // says whether it covers the run
    } catch (error) {
      status.textContent = error.message || "The table could not be added.";
      status.classList.add("is-error");
      button.disabled = false;
    }
  };

  return {
    close,
    keep(material, row) {
      if (open.has(material)) row.append(open.get(material));
    },
    open(material, row) {
      if (!open.has(material)) {
        const box = template.content.firstElementChild.cloneNode(true);
        box.querySelector("[data-upload-add]").addEventListener("click", () => send(material, box));
        box.querySelector("[data-upload-cancel]").addEventListener("click", () => close(material));
        // Enter in these fields must not start the calculation.
        box.addEventListener("keydown", (event) => {
          if (event.key !== "Enter" || !event.target.matches("input")) return;
          event.preventDefault();
          send(material, box);
        });
        open.set(material, box);
      }
      row.append(open.get(material));
      open.get(material).querySelector('[data-upload="table_file"]').focus();
    },
  };
}

function initOpticalTables(panel) {
  const form = panel.closest("form");
  if (!form) return;
  let timer = null;
  let latest = 0;
  let checked = { key: null, ok: null };
  const uploads = opticalUploads(panel, () => check());

  const stateKey = () => new URLSearchParams(opticalFormData(panel, form)).toString();

  const check = async () => {
    const request = ++latest;
    const key = stateKey();
    let answer;
    try {
      const response = await fetch(panel.dataset.checkUrl, { method: "POST", body: opticalFormData(panel, form) });
      answer = await response.json();
    } catch (_error) {
      answer = { ok: null };
    }
    if (request !== latest) return null;
    if (answer.ok !== null) renderOpticalTables(panel, answer, uploads);
    else panel.querySelector("[data-optical-error]").hidden = true;
    markEnergyFields(form, answer);
    // Rendering the selectors can change the form's serialisation.
    checked = { key: stateKey(), ok: answer.ok, started: key };
    return answer;
  };

  const schedule = () => {
    window.clearTimeout(timer);
    timer = window.setTimeout(check, 350);
  };
  for (const source of [form, ...document.querySelectorAll("form[data-optical-prefix]")]) {
    const changed = (event) => {
      if (!event.target.closest("[data-optical-upload]")) schedule();
    };
    source.addEventListener("input", changed);
    source.addEventListener("change", changed);
  }
  form.addEventListener("click", (event) => {
    if (event.target.closest("[data-optical-upload]")) return;
    if (event.target.closest("button[type=button]")) schedule();
  });

  form.addEventListener("submit", async (event) => {
    // Buttons that skip validation (saving a preset) do not start a calculation.
    if (event.defaultPrevented || event.submitter?.formNoValidate) return;
    if (checked.key === stateKey() && checked.ok !== false) return;
    // The server refuses these inputs anyway; checking here keeps what was typed.
    event.preventDefault();
    const submitter = event.submitter;
    window.clearTimeout(timer);
    const answer = checked.key === stateKey() ? { ok: checked.ok } : await check();
    if (!answer) return;
    if (answer.ok === false) {
      panel.scrollIntoView({ block: "nearest" });
      return;
    }
    form.requestSubmit(submitter);
  });

  check();
}

// n and k of one table, each with its own log switches, under its row.
async function toggleTablePlot(button) {
  const row = button.closest("tr");
  const open = row.nextElementSibling?.matches("[data-plot-row]");
  button.setAttribute("aria-expanded", String(!open));
  if (open) {
    row.nextElementSibling.remove();
    return;
  }
  const template = document.querySelector("[data-plot-template]");
  const plotRow = template.content.firstElementChild.cloneNode(true);
  row.after(plotRow);
  const status = plotRow.querySelector("[data-plot-status]");
  let data;
  try {
    const response = await fetch(button.dataset.plotTable);
    if (!response.ok) throw new Error();
    data = await response.json();
  } catch (_error) {
    status.textContent = "The table could not be read.";
    return;
  }
  status.hidden = true;
  plotRow.querySelectorAll("[data-plot]").forEach((figure) => {
    const quantity = figure.dataset.plot;
    const area = figure.querySelector("[data-plot-area]");
    const axis = (name, title) => ({
      title: { text: title },
      type: figure.querySelector(`[data-log="${name}"]`).checked ? "log" : "linear",
      exponentformat: "power",
    });
    const draw = () => Plotly.react(area, [{
      x: data.energy_ev,
      y: data[quantity],
      mode: data.energy_ev.length < 60 ? "lines+markers" : "lines",
    }], {
      height: 320,
      margin: { l: 70, r: 20, t: 10, b: 50 },
      xaxis: axis("x", "Photon energy (eV)"),
      yaxis: axis("y", quantity),
    }, { responsive: true, displaylogo: false });
    figure.addEventListener("change", draw);
    draw();
  });
}

// After the other startup code, so parameter variations are already in the form.
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("[data-optical-tables]").forEach(initOpticalTables);
  document.querySelectorAll("[data-plot-table]").forEach((button) => {
    button.addEventListener("click", () => toggleTablePlot(button));
  });
  document.querySelectorAll("[data-filter-list]").forEach((search) => {
    const items = document.getElementById(search.dataset.filterList).querySelectorAll("label");
    search.addEventListener("input", () => {
      const wanted = search.value.trim().toLowerCase();
      items.forEach((item) => {
        item.hidden = !item.textContent.trim().toLowerCase().startsWith(wanted);
      });
    });
    search.addEventListener("keydown", (event) => {
      if (event.key === "Enter") event.preventDefault();
    });
  });
  document.querySelectorAll("form[data-busy-label]").forEach((form) => {
    form.addEventListener("submit", () => {
      const button = form.querySelector("button[type=submit]");
      button.disabled = true;
      button.textContent = form.dataset.busyLabel;
    });
  });
});
