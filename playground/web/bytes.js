// Memory provenance belongs to one concrete execution. Stage graphs only
// describe static rewrites and can omit instructions that supplied bytes.
import { esc } from "./graph-svg.js";

function accesses(report) {
  return (report.execution?.steps || []).flatMap((step) =>
    (step.memory_events || []).map((event, index) => ({ step, event, index }))
  );
}

export function firstAccess(report, insnIndex) {
  const events = accesses(report);
  const selected = events.filter(({ step }) => step.insn_index === insnIndex);
  const list = selected.length ? selected : events;
  return list.find(({ event }) => event.kind === "load") || list[0];
}

function accessLink(step, event, lane, text, cls = "") {
  return `<button type="button" class="byte-link ${cls}" data-byte-step="${step}" data-event="${event}" data-lane="${lane}">${esc(text)}</button>`;
}

function inspectLink(idx, label) {
  return `<button type="button" class="byte-link" data-inspect="${idx}">${esc(label)} →</button>`;
}

function sourceLabel(source, steps) {
  if (!source) return "Unavailable";
  const { insn_index: idx, step_index: step, event_index: event, offset } = source;
  switch (source.kind) {
    case "mapped":
      return idx == null ? `Image +${offset}` : `Image · I${idx} +${offset}`;
    case "manual":
      return `Initial memory · row ${source.init_index + 1} +${offset}`;
    case "zero":
      return "Implicit zero";
    case "store": {
      const suffix = steps[step]?.memory_events?.length > 1 ? `.${event + 1}` : "";
      return `Store · step ${step}${suffix}${idx == null ? "" : ` · I${idx}`} +${offset}`;
    }
    default:
      return "Unavailable";
  }
}

function byteRun(bytes, selected) {
  return `<span class="byte-run mono">${bytes.map((hex, i) =>
    i === selected ? `<mark>${esc(hex)}</mark>` : `<span>${esc(hex)}</span>`
  ).join("")}</span>`;
}

function laneSource(event, byte) {
  return event.kind === "store" ? byte.old_source : byte.source;
}

function originDetail(ctx, event, byte) {
  const source = laneSource(event, byte);
  const steps = ctx.report.execution.steps;
  const title = event.kind === "store" ? "Previous byte" : "Byte origin";
  const header = `<h3 class="ed-title">${title} <span class="muted mono">${esc(byte.address)}</span></h3>`;
  if (!source) return header;
  const idx = source.insn_index;
  const insn = ctx.report.instructions.find((i) => i.index === idx);
  if (source.kind === "mapped" && insn) {
    const graph = ctx.stage?.instructions.find((g) => g.insn_index === idx);
    const removed = (graph?.outputs || []).filter((o) => o.status === "eliminated" && o.category === "register");
    return `${header}
      <div class="byte-line"><span>Mapped code</span>${inspectLink(idx, `I${idx} · ${insn.disassembly}`)}</div>
      <div class="byte-line mono"><span>${esc(insn.address)}</span>
        ${byteRun(insn.raw_hex.split(" "), source.offset)}
        <span>offset +${source.offset}</span>
      </div>
      <p>${removed.length
        ? `<span class="metric-red">${esc(removed.map((o) => o.name).join(", "))} write removed.</span> `
        : ""}The byte comes from the instruction encoding, independent of its register writes.</p>`;
  }
  if (source.kind === "store") {
    const writer = steps[source.step_index];
    const write = writer?.memory_events?.[source.event_index];
    return `${header}
      <div class="byte-line">${write
        ? accessLink(source.step_index, source.event_index, source.offset, `${sourceLabel(source, steps)} →`)
        : esc(sourceLabel(source, steps))}
        ${insn ? inspectLink(idx, insn.disassembly) : ""}
      </div>
      ${write ? byteRun(write.bytes.map((b) => b.hex), source.offset) : ""}`;
  }
  if (source.kind === "manual") {
    return `${header}<p>Explicit initial memory takes precedence over mapped bytes.</p>
      <button type="button" class="byte-link" data-initial="${source.init_index}">${esc(sourceLabel(source, steps))} →</button>`;
  }
  if (source.kind === "zero") {
    return `${header}<p>Implicit zero. No initial byte or earlier store supplied this address.</p>`;
  }
  return `${header}<p>${esc(sourceLabel(source, steps))}</p>`;
}

function consumers(events, access, lane) {
  const links = [];
  for (const { step, event, index } of events) {
    if (event.kind !== "load") continue;
    const pos = event.bytes.findIndex(({ source }) => source?.kind === "store"
      && source.step_index === access.step.step_index && source.event_index === access.index
      && source.offset === lane);
    if (pos >= 0) {
      const insn = step.insn_index == null ? "" : ` · I${step.insn_index}`;
      links.push(accessLink(step.step_index, index, pos, `Step ${step.step_index}${insn} +${pos} →`));
    }
  }
  return links.length ? `<div class="byte-line"><span>Read by</span>${links.join("")}</div>` : "";
}

function stageDetail(ctx, step) {
  const { stage, report, forwardMemory } = ctx;
  if (!stage || step.insn_index == null) return "";
  const afterForward = ["forward_sccp", "flag_fusion_dce"].includes(stage.stage_id);
  const folds = (report.sequence.forwarded_loads || []).filter((load) => load.insn_index === step.insn_index);
  let status = "Load forwarding is off.";
  if (afterForward && folds.length) {
    status = folds.map((load) => {
      const location = load.stack_offset != null
        ? `stack offset ${load.stack_offset}` : `image address ${load.address}`;
      return `Forwarded ${load.bits}-bit load from ${esc(location)} to <strong class="mono metric-green">${esc(load.value)}</strong>.`;
    }).join(" ");
  } else if (forwardMemory) {
    status = afterForward
      ? esc(report.sequence.forwarding_note || "No load forwarded for this instruction.")
      : "Load forwarding starts at Forward.";
  }
  return `<div class="byte-section byte-static">
    <div class="byte-line"><h3 class="ed-title">Static stage · ${esc(stage.label)}</h3>
      ${inspectLink(step.insn_index, `Inspect I${step.insn_index}`)}
    </div>
    <p>${status} The sandbox executes the raw lift.</p>
  </div>`;
}

function laneTable(event, steps, selected) {
  const store = event.kind === "store";
  return `<table class="byte-table mono" aria-label="Memory lanes in address order">
    <thead><tr><th>Offset</th><th>Address</th><th>${store ? "Old → new" : "Byte"}</th>
      <th>${store ? "Previous source" : "Source"}</th></tr></thead>
    <tbody>${event.bytes.map((byte, i) => {
      const source = laneSource(event, byte);
      const label = sourceLabel(source, steps);
      const value = store ? `${byte.old_hex} → ${byte.hex}` : byte.hex;
      const writer = source?.kind === "store" && steps[source.step_index]?.memory_events?.[source.event_index];
      let link = esc(label);
      if (writer) link = accessLink(source.step_index, source.event_index, source.offset, label + " →");
      if (source?.kind === "mapped" && source.insn_index != null) link = inspectLink(source.insn_index, label);
      return `<tr class="${i === selected ? "chosen" : ""}">
        <td>+${i}</td><td>${esc(byte.address)}</td>
        <td><button type="button" class="byte-cell" data-offset="${i}" aria-pressed="${i === selected}"
          aria-label="Inspect byte +${i}, ${esc(value)}, ${esc(label)}">${store ? `<span>${esc(byte.old_hex)} → </span>` : ""}${esc(byte.hex)}</button></td>
        <td class="byte-origin" data-source="${esc(source?.kind)}">${link}</td>
      </tr>`;
    }).join("")}</tbody>
  </table>`;
}

function eventList(events, current) {
  return events.map(({ step, event, index }) => {
    const multiple = step.memory_events.length > 1;
    const insn = step.insn_index == null ? "" : ` · I${step.insn_index}`;
    const selected = current?.step === step && current.index === index;
    return `<button type="button" class="byte-event" data-byte-step="${step.step_index}" data-event="${index}" data-lane="0"
      aria-current="${selected}" title="${esc(step.disassembly)}">
      <span class="byte-line"><span>Step ${step.step_index}${multiple ? `.${index + 1}` : ""}${insn}</span>
        <span class="${event.kind === "store" ? "metric-amber" : "metric-green"}">${event.kind === "store" ? "Store" : "Load"} ${event.bits}b</span>
      </span>
      <span class="mono">${esc(event.address)}</span>
      ${event.committed === false ? '<span class="metric-red">Uncommitted</span>' : ""}
    </button>`;
  }).join("");
}

export function renderBytesView(container, ctx) {
  const { report, activeStep, eventIndex } = ctx;
  const steps = report.execution?.steps || [];
  const events = accesses(report);
  const stopped = report.execution?.completed === false ? report.execution.halted_reason : null;
  const truncated = steps.some((s) => s.memory_events_truncated);
  const current = events.find(({ step, index }) => step === activeStep && index === eventIndex);
  const event = current?.event;
  const lane = event?.bytes[ctx.lane] ? ctx.lane : 0;
  let empty = "Select a load or store to inspect its bytes.";
  if (!events.length) empty = "No memory accesses recorded in this execution.";
  if (!steps.length) empty = "Concrete execution is unavailable for this input.";

  container.innerHTML = `
    <div class="byte-grid">
      <section class="byte-log" aria-label="Memory access history">
        <div class="ed-section-head"><h2 class="ed-title">Raw execution</h2>
          <span class="mono muted">${events.length} access${events.length === 1 ? "" : "es"}</span>
        </div>
        ${truncated ? '<p class="notice notice-error">Memory trace truncated. Some accesses are unavailable.</p>' : ""}
        <div class="byte-events">${eventList(events, current)}</div>
      </section>
      <section class="byte-detail" aria-label="Byte inspector">
        <div class="ed-section-head">
          <h2 class="ed-title" tabindex="-1" aria-live="polite">${activeStep ? `Step ${activeStep.step_index} · ` : ""}
            ${event ? `${event.bits}-bit ${esc(event.kind)} · ${esc(event.space)}` : "Byte origins"}</h2>
          <span class="mono muted">${esc(activeStep?.disassembly)}</span>
        </div>
        ${stopped ? `<p class="notice notice-error">Incomplete execution. ${esc(stopped)}</p>` : ""}
        ${event ? `
          ${event.committed === false ? '<p class="notice notice-error">Uncommitted access. The step did not commit its effects.</p>' : ""}
          <div class="byte-lanes">${laneTable(event, steps, lane)}</div>
          <div class="byte-section byte-context" aria-live="polite"></div>
          ${stageDetail(ctx, activeStep)}` :
          `<p class="byte-section">${empty}</p>`}
      </section>
    </div>`;

  const list = container.querySelector(".byte-events");
  const selected = list.querySelector('[aria-current="true"]');
  if (selected) list.scrollTop = selected.offsetTop - (list.clientHeight - selected.offsetHeight) / 2;

  function selectLane(i) {
    const byte = event.bytes[i];
    const origin = container.querySelector(".byte-context");
    origin.innerHTML = originDetail(ctx, event, byte)
      + (event.kind === "store" ? consumers(events, current, i) : "");
    container.querySelectorAll(".byte-cell").forEach((btn, j) => {
      btn.setAttribute("aria-pressed", String(j === i));
      btn.closest("tr").classList.toggle("chosen", j === i);
    });
  }
  if (event?.bytes.length) selectLane(lane);
  const lanes = container.querySelector(".byte-lanes");
  const row = lanes?.querySelector(".chosen");
  if (row) lanes.scrollTop = row.offsetTop - (lanes.clientHeight - row.offsetHeight) / 2;
  // Bind to this render's root, so a change of view discards all handlers.
  container.querySelector(".byte-grid").addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (btn?.dataset.byteStep != null) {
      ctx.onAccess(Number(btn.dataset.byteStep), Number(btn.dataset.event), Number(btn.dataset.lane));
    } else if (btn?.dataset.inspect != null) {
      ctx.onInspect(Number(btn.dataset.inspect));
    } else if (btn?.dataset.initial != null) {
      ctx.onInitial(Number(btn.dataset.initial));
    } else {
      const cell = e.target.closest("tr")?.querySelector(".byte-cell");
      if (!cell) return;
      const i = Number(cell.dataset.offset);
      ctx.onLane(i);
      selectLane(i);
    }
  });
}
