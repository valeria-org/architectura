// Concrete Reference Execution Debugger UI — flat tabular aesthetic (zero pill clutter).

import { esc } from "./graph-svg.js";

export function renderInitEditor(container, state, callbacks) {
  const { registers, memory, choicePolicy, statePresets, activeStatePresetIdx } = state;
  const regEntries = Object.entries(registers || {});

  const presetLinks = (statePresets || [])
    .map(
      (sp, idx) =>
        `<button type="button" class="scenario-link ${idx === activeStatePresetIdx ? "active" : ""}" data-sp-idx="${idx}">${esc(sp.label)}</button>`
    )
    .join("");

  container.innerHTML = `
    ${
      presetLinks
        ? `<div class="init-subblock">
            <div class="state-preset-row">${presetLinks}</div>
          </div>`
        : ""
    }

    <div class="init-subblock">
      <div class="init-subhead">
        <span>Registers &amp; flags</span>
        <button type="button" class="btn-link-add" id="add-reg-btn">+ Add</button>
      </div>
      <div class="init-rows" id="init-reg-rows">
        ${
          regEntries.length
            ? regEntries
                .map(
                  ([name, val], i) => `
          <div class="init-row" data-reg-row="${i}">
            <input type="text" class="init-reg-name" value="${esc(name)}" placeholder="RAX" spellcheck="false" />
            <input type="text" class="init-reg-val" value="${esc(val)}" placeholder="0x0" spellcheck="false" />
            <button type="button" class="btn-icon-del" data-del-reg="${i}" title="Remove">×</button>
          </div>`
                )
                .join("")
            : `<div class="hint">All registers default to 0.</div>`
        }
      </div>
    </div>

    <div class="init-subblock">
      <div class="init-subhead">
        <span>Memory</span>
        <button type="button" class="btn-link-add" id="add-mem-btn">+ Add</button>
      </div>
      <div class="init-rows" id="init-mem-rows">
        ${
          (memory || []).length
            ? memory
                .map(
                  (m, i) => `
          <div class="init-row init-row-mem" data-mem-row="${i}">
            <input type="text" class="init-mem-addr" value="${esc(m.address)}" placeholder="0x7fff0020" spellcheck="false" />
            <input type="text" class="init-mem-hex" value="${esc(m.hex)}" placeholder="2a 00 00 00" spellcheck="false" />
            <button type="button" class="btn-icon-del" data-del-mem="${i}" title="Remove">×</button>
          </div>`
                )
                .join("")
            : `<div class="hint">Unmapped addresses read as 0.</div>`
        }
      </div>
    </div>

    <div class="init-footer">
      <label class="init-choice-label">
        <span>Choice</span>
        <select id="choice-policy-select">
          <option value="zero" ${choicePolicy !== "one" ? "selected" : ""}>Min (0)</option>
          <option value="one" ${choicePolicy === "one" ? "selected" : ""}>Prefer 1</option>
        </select>
      </label>
      <button type="button" class="btn-solid btn-xs" id="apply-sandbox-btn">Apply</button>
    </div>
  `;

  container.querySelectorAll("[data-sp-idx]").forEach((btn) => {
    btn.addEventListener("click", () => callbacks.onApplyStatePreset(Number(btn.dataset.spIdx)));
  });

  function collectState() {
    const nextRegs = {};
    container.querySelectorAll("[data-reg-row]").forEach((row) => {
      const k = row.querySelector(".init-reg-name").value.trim();
      const v = row.querySelector(".init-reg-val").value.trim();
      if (k) nextRegs[k] = v || "0";
    });
    const nextMem = [];
    container.querySelectorAll("[data-mem-row]").forEach((row) => {
      const a = row.querySelector(".init-mem-addr").value.trim();
      const h = row.querySelector(".init-mem-hex").value.trim();
      if (a && h) nextMem.push({ address: a, hex: h });
    });
    const policy = container.querySelector("#choice-policy-select")?.value || "zero";
    return { registers: nextRegs, memory: nextMem, choicePolicy: policy };
  }

  container.querySelector("#add-reg-btn")?.addEventListener("click", () => {
    const s = collectState();
    s.registers[""] = "0";
    callbacks.onEditState(s, false);
  });

  container.querySelector("#add-mem-btn")?.addEventListener("click", () => {
    const s = collectState();
    s.memory.push({ address: "0x7fff0000", hex: "00 00 00 00" });
    callbacks.onEditState(s, false);
  });

  container.querySelectorAll("[data-del-reg]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.delReg);
      const entries = Object.entries(collectState().registers);
      entries.splice(idx, 1);
      const s = collectState();
      s.registers = Object.fromEntries(entries);
      callbacks.onEditState(s, true);
    });
  });

  container.querySelectorAll("[data-del-mem]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.delMem);
      const s = collectState();
      s.memory.splice(idx, 1);
      callbacks.onEditState(s, true);
    });
  });

  container.querySelector("#choice-policy-select")?.addEventListener("change", () => {
    callbacks.onEditState(collectState(), true);
  });

  container.querySelector("#apply-sandbox-btn")?.addEventListener("click", () => {
    callbacks.onEditState(collectState(), true);
  });

  container.querySelectorAll("input").forEach((inp) => {
    inp.addEventListener("input", () => callbacks.onDraft(collectState()));
    inp.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        callbacks.onEditState(collectState(), true);
      }
    });
  });
}

export function renderStepperPanel(container, execution, stepIndex, opts, callbacks) {
  if (!execution || !execution.steps || !execution.steps.length) {
    container.replaceChildren();
    container.classList.add("hidden");
    return;
  }
  container.classList.remove("hidden");

  const { statePresets = [], activeStatePresetIdx = -1, collapsed = false } = opts || {};
  container.classList.toggle("collapsed", collapsed);

  const maxIdx = execution.steps.length - 1;
  const clamped = Math.max(0, Math.min(stepIndex, maxIdx));
  const step = execution.steps[clamped];

  const outcomeColor =
    step.outcome === "Fault" || step.outcome === "Boundary"
      ? "var(--arch-red)"
      : step.outcome === "BranchTaken" ||
        step.outcome === "Return" ||
        step.outcome === "ExitSequence" ||
        step.outcome === "Stop"
      ? "var(--arch-green)"
      : step.outcome === "BranchNotTaken"
      ? "var(--arch-amber)"
      : "var(--arch-accent)";

  const scenarioLinks = statePresets
    .map(
      (sp, idx) =>
        `<button type="button" class="scenario-link ${idx === activeStatePresetIdx ? "active" : ""}" data-dock-sp="${idx}">${esc(sp.label)}</button>`
    )
    .join("");

  const hasDeltas = step.reg_deltas.length || step.mem_deltas.length || step.choices.length;
  const deltasHtml = hasDeltas
    ? `<div class="dock-deltas">
        <span class="muted">Δ</span>
        ${step.reg_deltas
          .map(
            (d) =>
              `<span class="delta-item ${d.is_flag ? "is-flag" : ""}">${esc(d.name)} <span class="muted">${esc(d.old_hex)}</span> → ${esc(d.new_hex)}</span>`
          )
          .join("")}
        ${step.mem_deltas
          .map(
            (m) =>
              `<span class="delta-item is-mem">${esc(m.space || "mem")}[${esc(m.address)}] <span class="muted">${esc(m.old_hex)}</span> → ${esc(m.new_hex)}</span>`
          )
          .join("")}
        ${step.choices
          .map(
            (c) =>
              `<span class="delta-item is-flag">choice(${esc(c.kind)}) = ${esc(c.chosen_hex)}</span>`
          )
          .join("")}
      </div>`
    : "";

  const warningsHtml = (execution.init_warnings || []).length
    ? `<div class="notice notice-error" style="padding:4px 0;border:none;background:transparent">${execution.init_warnings.map(esc).join(" · ")}</div>`
    : "";

  container.innerHTML = `
    <div class="dock-bar">
      <div class="dock-left">
        <div class="transport">
          <button type="button" class="btn-ghost btn-xs btn-icon" id="step-reset" ${clamped === 0 ? "disabled" : ""} title="Reset">⏮</button>
          <button type="button" class="btn-ghost btn-xs btn-icon" id="step-back" ${clamped === 0 ? "disabled" : ""} title="Step back (←)">◀</button>
          <button type="button" class="btn-solid btn-xs" id="step-fwd" ${clamped >= maxIdx ? "disabled" : ""} title="Step forward (→)">Step ▶</button>
          <button type="button" class="btn-ghost btn-xs btn-icon" id="step-end" ${clamped >= maxIdx ? "disabled" : ""} title="Run to end">⏭</button>
          <span class="step-counter mono">${clamped}/${maxIdx}</span>
        </div>

        <div class="dock-step-info">
          <span class="mono" style="color:var(--text-primary);font-weight:500">${esc(step.disassembly)}</span>
          ${opts.showBytesLink && step.memory_events?.length
            ? '<button type="button" class="byte-link" id="dock-bytes">Inspect bytes →</button>'
            : ""}
          <span class="mono" style="color:${outcomeColor};font-size:11.5px">${esc(step.outcome)}</span>
          <span class="muted" style="font-size:11.5px">${esc(step.outcome_detail)}</span>
        </div>
      </div>

      <div class="dock-right">
        ${scenarioLinks}
        ${scenarioLinks ? `<span class="hairline-v" aria-hidden="true"></span>` : ""}
        <button type="button" class="btn-ghost btn-xs" id="dock-edit-state">Edit state</button>
        <button type="button" class="btn-ghost btn-xs" id="dock-toggle">${collapsed ? "Show ▴" : "Hide ▾"}</button>
      </div>
    </div>

    <div class="dock-body">
      ${warningsHtml}
      ${deltasHtml}

      <div class="dock-state-row">
        <div class="dock-group">
          ${
            step.registers.length
              ? step.registers
                  .map(
                    (r) => `
              <span class="reg-pair ${r.changed ? "changed" : ""}" title="${r.dec ? `dec: ${esc(r.dec)}` : ""}">
                <span class="reg-pair-name">${esc(r.name)}</span>
                <span class="reg-pair-val">${esc(r.hex)}</span>
              </span>`
                  )
                  .join("")
              : `<span class="muted">no registers</span>`
          }
        </div>

        ${
          step.flags.length
            ? `<span class="hairline-v" style="height:12px" aria-hidden="true"></span>
               <div class="dock-group">
                ${step.flags
                  .map((fl) => {
                    const isOne = fl.hex === "0x1" || fl.hex === "1";
                    return `<span class="flag-pair ${isOne ? "set" : ""} ${fl.changed ? "changed" : ""}">${esc(fl.name)} ${isOne ? "1" : "0"}</span>`;
                  })
                  .join("")}
              </div>`
            : ""
        }

        ${
          step.memory.length
            ? `<span class="hairline-v" style="height:12px" aria-hidden="true"></span>
               <div class="dock-group">
                ${step.memory
                  .map(
                    (m) =>
                      `<span class="mem-pair ${m.changed ? "changed" : ""}"><span class="muted">[${esc(m.address)}]</span> ${esc(m.hex)}</span>`
                  )
                  .join("")}
              </div>`
            : ""
        }
      </div>
    </div>
  `;

  container.querySelector("#step-reset")?.addEventListener("click", () => callbacks.onSetStep(0));
  container.querySelector("#step-back")?.addEventListener("click", () => callbacks.onSetStep(clamped - 1));
  container.querySelector("#step-fwd")?.addEventListener("click", () => callbacks.onSetStep(clamped + 1));
  container.querySelector("#step-end")?.addEventListener("click", () => callbacks.onSetStep(maxIdx));
  container.querySelector("#dock-edit-state")?.addEventListener("click", () => callbacks.onOpenInitEditor?.());
  container.querySelector("#dock-bytes")?.addEventListener("click", () => callbacks.onAccess(clamped));
  container.querySelector("#dock-toggle")?.addEventListener("click", () => callbacks.onToggleCollapse?.());

  container.querySelectorAll("[data-dock-sp]").forEach((btn) => {
    btn.addEventListener("click", () => callbacks.onApplyStatePreset?.(Number(btn.dataset.dockSp)));
  });
}
