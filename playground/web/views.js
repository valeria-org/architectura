// Flat editorial views matching valeria.re — edge-to-edge hairlines, sentence-case headings, zero card clutter.

import {
  esc,
  toneColorForName,
  renderSingleFlowGraph,
  renderSequenceFlowGraph,
  renderRtlDagSvg,
  renderSequenceRtlDagSvg,
} from "./graph-svg.js";

function formatTerminator(raw) {
  if (!raw) return "—";
  if (raw.startsWith("Stop")) {
    const m = raw.match(/reason:\s*([A-Za-z0-9_]+)/);
    return m ? `Stop (${m[1]})` : "Stop";
  }
  if (raw.startsWith("Return")) return "Return";
  if (raw.startsWith("Unreachable")) return "Unreachable";
  if (raw.startsWith("Trap")) {
    const m = raw.match(/name:\s*"([^"]+)"/);
    return m ? `Trap (${m[1]})` : "Trap";
  }
  if (raw.startsWith("ConditionalTrap")) {
    const m = raw.match(/name:\s*"([^"]+)"/);
    return m ? `CondTrap (${m[1]})` : "CondTrap";
  }
  if (raw.startsWith("Jump")) {
    const b = raw.match(/BlockId\((\d+)\)/);
    if (b) return `Jump → BB#${b[1]}`;
    const v = raw.match(/va:\s*(\d+)/);
    if (v) return `Jump → 0x${Number(v[1]).toString(16)}`;
    return "Jump (indirect)";
  }
  if (raw.startsWith("Branch")) {
    const blocks = [...raw.matchAll(/BlockId\((\d+)\)/g)].map((m) => `BB#${m[1]}`);
    if (blocks.length >= 2) return `Branch → ${blocks[0]} / ${blocks[1]}`;
    if (blocks.length === 1) return `Branch → ${blocks[0]} / ext`;
    return "Branch";
  }
  if (raw.startsWith("Switch")) {
    const blocks = [...raw.matchAll(/BlockId\((\d+)\)/g)].map((m) => `BB#${m[1]}`);
    return blocks.length ? `Switch → ${blocks.join(", ")}` : "Switch";
  }
  if (raw.startsWith("Call")) {
    const v = raw.match(/va:\s*(\d+)/);
    return v ? `Call 0x${Number(v[1]).toString(16)}` : "Call";
  }
  return raw.length > 48 ? raw.slice(0, 48) + "…" : raw;
}

function renderBitPattern(pattern, mode = "known") {
  if (!pattern) return "";
  const len = pattern.length;
  const maxShow = 128;
  const shown = len > maxShow ? pattern.slice(0, 64) + "…" + pattern.slice(-64) : pattern;
  const groups = [];
  let buf = "";
  for (let i = 0; i < shown.length; i++) {
    const ch = shown[i];
    if (ch === "…") {
      if (buf) {
        groups.push(wrapGroup(buf, mode));
        buf = "";
      }
      groups.push(`<span class="muted">…(${len - 128}b)…</span>`);
      continue;
    }
    buf += ch;
    if (buf.length === 8) {
      groups.push(wrapGroup(buf, mode));
      buf = "";
    }
  }
  if (buf) groups.push(wrapGroup(buf, mode));
  return `<div class="bit-viz" title="${esc(pattern)}">${groups.join("")}</div>`;
}

function wrapGroup(chars, mode) {
  let inner = "";
  for (const ch of chars) {
    if (mode === "known") {
      const cls = ch === "1" ? "bit-1" : ch === "0" ? "bit-0" : "bit-q";
      inner += `<span class="${cls}">${ch}</span>`;
    } else {
      const cls = ch === "1" ? "bit-d" : "bit-dot";
      inner += `<span class="${cls}">${ch}</span>`;
    }
  }
  return `<span class="bit-group">${inner}</span>`;
}

function renderDepTokens(deps, insnInputs) {
  if (!deps || !deps.length) {
    return `<span class="hint">constant</span>`;
  }
  const flagSet = new Set((insnInputs || []).filter((i) => i.is_flag).map((i) => i.name));
  return deps
    .map((d) => {
      const col = toneColorForName(d, flagSet.has(d));
      return `<span class="trace-pill" data-parent="${esc(d)}"><i class="port-dot" style="background:${col}"></i>${esc(d)}</span>`;
    })
    .join("");
}

// ── 1. STORYBOARD ────────────────────────────────────────────────────────

export function renderStoryboardView(container, ctx) {
  const { scope, stage, selectedInsnGraph, selectedInsnIdx, showRemoved, activeStep, onSelectInsn } = ctx;

  if (scope === "sequence" && stage) {
    renderSequenceStoryboard(container, stage, selectedInsnIdx, showRemoved, activeStep, onSelectInsn, ctx.report.execution);
  } else if (selectedInsnGraph) {
    renderSingleStoryboard(container, selectedInsnGraph, showRemoved, activeStep);
  } else {
    container.innerHTML = `<div class="empty-state"><p class="empty-sub">No lifted semantics available for this selection.</p></div>`;
  }
  container.querySelectorAll("[data-memory-step]").forEach((btn) => {
    btn.addEventListener("click", () => ctx.onAccess(Number(btn.dataset.memoryStep)));
  });
}

function memoryLink(step) {
  return step?.memory_events?.length
    ? `<button type="button" class="byte-link" data-memory-step="${step.step_index}">Bytes · step ${step.step_index}</button>`
    : "";
}

function renderSequenceStoryboard(container, stage, selectedInsnIdx, showRemoved, activeStep, onSelectInsn, execution) {
  const insns = stage.instructions || [];
  const edges = stage.edges || [];
  const cfgEdges = stage.cfg_edges || [];
  const seqReads = stage.sequence_reads || [];
  const seqMods = stage.sequence_modifies || [];

  const incomingByInsn = new Map();
  const killedByOut = new Map();
  for (const e of edges) {
    if (e.kind === "killed") {
      killedByOut.set(`${e.from_insn}:${e.from_output}`, e.to_insn);
    } else {
      if (!incomingByInsn.has(e.to_insn)) incomingByInsn.set(e.to_insn, []);
      incomingByInsn.get(e.to_insn).push(e);
    }
  }

  const multiBlock = new Set(insns.map((i) => i.block_id)).size > 1;
  const cfgInByBlock = new Map();
  const cfgOutByBlock = new Map();
  for (const ce of cfgEdges) {
    if (!cfgOutByBlock.has(ce.from_block)) cfgOutByBlock.set(ce.from_block, []);
    cfgOutByBlock.get(ce.from_block).push(ce.label);
    if (ce.to_block !== null && ce.to_block !== undefined) {
      if (!cfgInByBlock.has(ce.to_block)) cfgInByBlock.set(ce.to_block, []);
      cfgInByBlock.get(ce.to_block).push(`BB#${ce.from_block} (${ce.kind})`);
    }
  }

  const activeInsnIdx = activeStep?.insn_index ?? null;
  const stepDeltas = new Map();
  if (activeStep?.reg_deltas) {
    for (const d of activeStep.reg_deltas) stepDeltas.set(d.parent, d);
  }

  let pinnedParent = null;
  let lastBlockId = null;

  container.innerHTML = `
    <div class="sb-grid">
      <div class="sb-col sb-col-left">
        <div class="live-in-strip">
          <span class="muted">Live-in</span>
          ${
            seqReads.length
              ? seqReads
                  .map((r) => {
                    const col = toneColorForName(r.parent, r.is_flag);
                    return `<button type="button" class="port-token sb-trace-parent" data-parent="${esc(r.parent)}">
                      <i class="port-dot" style="background:${col}"></i>
                      <span class="mono">${esc(r.name)}</span>
                      <span class="token-bits mono">${r.bits}b</span>
                    </button>`;
                  })
                  .join("")
              : `<span class="hint">none (self-contained)</span>`
          }
        </div>

        <div class="ed-rows">
          ${insns
            .map((insn) => {
              const idx = insn.insn_index;
              const liveSteps = insn.steps.filter((s) => s.status !== "eliminated");
              const liveOuts = insn.outputs.filter((o) => o.status !== "eliminated");
              const deadOuts = insn.outputs.filter((o) => o.status === "eliminated");
              const incoming = incomingByInsn.get(idx) || [];
              const isPc = activeInsnIdx === idx;
              const isSel = selectedInsnIdx === idx;
              const step = isPc ? activeStep : execution?.steps.find((s) => s.insn_index === idx && s.memory_events?.length);

              let blockDivider = "";
              if (multiBlock && insn.block_id !== lastBlockId) {
                lastBlockId = insn.block_id;
                const fromList = cfgInByBlock.get(insn.block_id) || [];
                const toList = cfgOutByBlock.get(insn.block_id) || [];
                const entryTag = fromList.length ? `from ${fromList.join(", ")}` : "entry";
                blockDivider = `
                  <div class="bb-divider mono">
                    <span><span class="bb-divider-tag">BB#${insn.block_id}</span> · ${esc(entryTag)}</span>
                    ${toList.length ? `<span>${esc(toList.join(" · "))}</span>` : ""}
                  </div>`;
              }

              const parentsTouched = new Set([
                ...insn.inputs.map((i) => i.parent),
                ...insn.outputs.map((o) => o.parent),
              ]);

              return `${blockDivider}
            <article class="ed-insn-row ${isPc ? "is-pc" : ""} ${isSel && !isPc ? "is-selected" : ""} ${insn.fully_eliminated ? "is-eliminated" : ""}" data-parents="${esc([...parentsTouched].join(","))}">
              <div class="ed-insn-top">
                <div class="ed-insn-id">
                  <span class="ed-idx mono">I${idx}</span>
                  <span class="ed-disasm mono" data-drill="${idx}">${esc(insn.disassembly)}</span>
                  <span class="ed-addr mono">${esc(insn.address)}</span>
                  ${isPc ? `<span class="tag tag-green">PC</span>` : ""}
                </div>
                <div class="ed-insn-actions">
                  ${memoryLink(step)}
                  <span class="mono hint">${insn.raw_node_count} ops</span>
                  <button type="button" class="ed-drill-btn" data-drill="${idx}">Inspect →</button>
                </div>
              </div>

              ${
                incoming.length
                  ? `<div class="ed-meta-line">
                      <span class="ed-meta-key">from</span>
                      ${incoming
                        .map((e) => {
                          const col = toneColorForName(e.label, e.kind === "flag");
                          return `<span class="trace-pill sb-trace-parent" data-parent="${esc(e.label)}"><i class="port-dot" style="background:${col}"></i>${esc(e.label)} ← I${e.from_insn}</span>`;
                        })
                        .join("")}
                    </div>`
                  : ""
              }

              ${
                liveSteps.length
                  ? `<div class="ed-op-list">
                      ${liveSteps
                        .map(
                          (st) => `
                        <div class="ed-op-line">
                          <div class="ed-op-main">
                            <span class="ed-op-kind k-${esc(st.kind)} mono">${esc(st.kind)}</span>
                            <code class="ed-op-expr mono">${esc(st.expr)}</code>
                          </div>
                          ${st.status_reason ? `<span class="ed-op-note">${esc(st.status_reason)}</span>` : ""}
                        </div>`
                        )
                        .join("")}
                    </div>`
                  : `<div class="ed-meta-line"><span class="hint">folded / eliminated in this stage</span></div>`
              }

              ${
                liveOuts.length
                  ? `<div class="ed-meta-line">
                      <span class="ed-meta-key">writes</span>
                      ${liveOuts
                        .map((out) => {
                          const col = toneColorForName(out.parent, out.is_flag);
                          const killer = killedByOut.get(`${idx}:${out.name}`);
                          const liveD = isPc ? stepDeltas.get(out.parent) : null;
                          return `<span class="trace-pill sb-trace-parent" data-parent="${esc(out.parent)}" title="${esc(`${out.name} ← ${out.formula}`)}">
                            <i class="port-dot" style="background:${col}"></i>${esc(out.name)}${
                              liveD ? ` <span class="live-inline">${esc(liveD.old_hex)}→${esc(liveD.new_hex)}</span>` : ""
                            }${killer !== undefined ? ` <span class="muted">→ overwritten@I${killer}</span>` : ""}
                          </span>`;
                        })
                        .join("")}
                    </div>`
                  : ""
              }

              ${
                showRemoved && deadOuts.length
                  ? `<div class="ed-dead-summary">
                      <span class="ed-meta-key" style="color:var(--arch-red);opacity:0.8">dead</span>
                      ${deadOuts
                        .map(
                          (o) =>
                            `<span class="dead-name" title="${esc(`${o.name} ← ${o.formula} (${o.status_reason || "dead"})`)}">${esc(o.name)}</span>`
                        )
                        .join("")}
                      <span class="hint">(${esc(deadOuts[0].status_reason || "eliminated")})</span>
                    </div>`
                  : ""
              }
            </article>`;
            })
            .join("")}
        </div>
      </div>

      <div class="sb-col">
        <div class="ed-section-head">
          <span class="ed-title">Net sequence effects</span>
          <span class="mono hint">${seqMods.length}</span>
        </div>
        <div class="ed-rows">
          ${
            seqMods.length
              ? seqMods
                  .map((m) => {
                    const col = toneColorForName(m.parent, m.is_flag);
                    const srcMeta = multiBlock
                      ? `I${m.source_insn} · BB#${m.source_block ?? 0}`
                      : `I${m.source_insn}`;
                    return `
              <div class="effect-row sb-trace-parent" data-parent="${esc(m.parent)}" style="--node-accent:${col}">
                <div class="effect-head">
                  <span class="effect-name mono">${esc(m.name)}</span>
                  <span class="mono hint">${esc(srcMeta)}</span>
                </div>
                <div class="effect-formula mono">${esc(m.formula)}</div>
                <div class="ed-meta-line" style="padding-left:0">
                  <span class="ed-meta-key">uses</span>
                  ${renderDepTokens(m.deps, seqReads)}
                </div>
              </div>`;
                  })
                  .join("")
              : `<div class="flow-empty" style="margin:16px">No surviving architectural writes.</div>`
          }
        </div>
      </div>
    </div>
  `;

  function highlightParent(p) {
    container.querySelectorAll(".ed-insn-row").forEach((card) => {
      const list = (card.dataset.parents || "").split(",");
      card.classList.toggle("dimmed", Boolean(p && !list.includes(p)));
    });
    container.querySelectorAll(".sb-trace-parent").forEach((el) => {
      el.classList.toggle("lit", Boolean(p && el.dataset.parent === p));
    });
  }

  container.querySelectorAll(".sb-trace-parent").forEach((el) => {
    const p = el.dataset.parent;
    el.addEventListener("mouseenter", () => highlightParent(p));
    el.addEventListener("mouseleave", () => highlightParent(pinnedParent));
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      pinnedParent = pinnedParent === p ? null : p;
      highlightParent(pinnedParent);
    });
  });

  container.querySelectorAll("[data-drill]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      onSelectInsn?.(Number(btn.dataset.drill));
    });
  });
}

function renderSingleStoryboard(container, insn, showRemoved, activeStep) {
  const visSteps = showRemoved
    ? insn.steps
    : insn.steps.filter((s) => s.status !== "eliminated");
  const visOuts = showRemoved
    ? insn.outputs
    : insn.outputs.filter((o) => o.status !== "eliminated");

  const deltaMap = new Map();
  if (activeStep && activeStep.insn_index === insn.insn_index && activeStep.reg_deltas) {
    for (const d of activeStep.reg_deltas) deltaMap.set(d.parent, d);
  }

  let pinned = null;

  container.innerHTML = `
    <div class="sb-grid">
      <div class="sb-col sb-col-left">
        <div class="live-in-strip">
          <span class="muted">Reads</span>
          ${
            insn.inputs.length
              ? insn.inputs
                  .map((inp) => {
                    const col = toneColorForName(inp.parent, inp.is_flag);
                    return `<button type="button" class="port-token sb-single-trace" data-tk="in:${esc(inp.name)}">
                      <i class="port-dot" style="background:${col}"></i>
                      <span class="mono">${esc(inp.name)}</span>
                      <span class="token-bits mono">${inp.bits}b</span>
                    </button>`;
                  })
                  .join("")
              : `<span class="hint">constants only</span>`
          }
        </div>

        <div class="ed-section-head">
          <span class="ed-title mono">I${insn.insn_index}: ${esc(insn.disassembly)}</span>
          ${activeStep?.insn_index === insn.insn_index ? memoryLink(activeStep) : ""}
          <span class="mono hint">${esc(insn.control_summary)}</span>
        </div>

        <div class="ed-rows">
          ${
            visSteps.length
              ? visSteps
                  .map((st) => {
                    const isElim = st.status === "eliminated";
                    return `
              <div class="ed-insn-row sb-single-trace ${isElim ? "is-eliminated is-eliminated-item" : ""}" data-tk="st:${esc(st.id)}">
                <div class="ed-insn-top">
                  <div class="ed-insn-id">
                    <span class="ed-idx mono">${st.num}.</span>
                    <span style="font-size:12.5px;font-weight:500">${esc(st.title)}</span>
                  </div>
                  <div class="ed-insn-actions">
                    <span class="ed-op-kind k-${esc(st.kind)} mono" style="min-width:auto">${esc(st.kind)}</span>
                    ${st.bits ? `<span class="mono hint">${st.bits}b</span>` : ""}
                  </div>
                </div>
                <div class="effect-formula mono" style="padding-left:20px">${esc(st.expr)}</div>
                <div class="ed-meta-line">
                  <span class="ed-meta-key">uses</span>
                  ${renderDepTokens(st.deps, insn.inputs)}
                  ${st.status_reason || st.note ? `<span class="hint" style="margin-left:auto">${esc(st.status_reason || st.note)}</span>` : ""}
                </div>
              </div>`;
                  })
                  .join("")
              : `<div class="flow-empty" style="margin:16px">No remaining operations (${esc(insn.control_summary)})</div>`
          }
        </div>
      </div>

      <div class="sb-col">
        <div class="ed-section-head">
          <span class="ed-title">Modifies</span>
          <span class="mono hint">${visOuts.length}</span>
        </div>
        <div class="ed-rows">
          ${
            visOuts.length
              ? visOuts
                  .map((out) => {
                    const isElim = out.status === "eliminated";
                    const col = isElim ? "#ec736b" : toneColorForName(out.parent, out.is_flag);
                    const liveD = deltaMap.get(out.parent);
                    return `
              <div class="effect-row sb-single-trace ${isElim ? "is-eliminated-item" : ""}" data-tk="out:${esc(out.id)}" style="--node-accent:${col}">
                <div class="effect-head">
                  <span class="effect-name mono">${esc(out.name)}</span>
                  <span class="tag ${isElim ? "tag-red" : out.is_flag ? "tag-amber" : ""}">${esc(isElim ? "dead" : out.action)}</span>
                </div>
                <div class="effect-formula mono">${esc(out.formula)}</div>
                ${out.previous_formula ? `<div class="effect-prev mono">was: ${esc(out.previous_formula)}</div>` : ""}
                ${liveD ? `<div class="live-inline">live: ${esc(liveD.old_hex)} → ${esc(liveD.new_hex)}</div>` : ""}
                ${out.status_reason ? `<div class="hint" style="color:${isElim ? "var(--arch-red)" : "var(--arch-accent)"}">${esc(out.status_reason)}</div>` : ""}
                <div class="ed-meta-line" style="padding-left:0">
                  <span class="ed-meta-key">uses</span>
                  ${renderDepTokens(out.deps, insn.inputs)}
                </div>
              </div>`;
                  })
                  .join("")
              : `<div class="flow-empty" style="margin:16px">No architectural modifications</div>`
          }
        </div>
      </div>
    </div>
  `;

  function relatedFor(tk) {
    if (!tk) return null;
    const rel = new Set([tk]);
    const idx = tk.indexOf(":");
    const kind = tk.slice(0, idx);
    const key = tk.slice(idx + 1);
    if (kind === "in") {
      visSteps.forEach((s) => {
        if (s.deps.includes(key)) rel.add(`st:${s.id}`);
      });
      visOuts.forEach((o) => {
        if (o.deps.includes(key)) {
          rel.add(`out:${o.id}`);
          o.step_ids.forEach((sid) => rel.add(`st:${sid}`));
        }
      });
    } else if (kind === "out") {
      const o = visOuts.find((x) => x.id === key);
      if (o) {
        o.deps.forEach((d) => rel.add(`in:${d}`));
        o.step_ids.forEach((sid) => rel.add(`st:${sid}`));
      }
    } else if (kind === "st") {
      const s = visSteps.find((x) => x.id === key);
      if (s) {
        s.deps.forEach((d) => rel.add(`in:${d}`));
        s.modifies.forEach((oid) => rel.add(`out:${oid}`));
      }
    }
    return rel;
  }

  function apply(tk) {
    const rel = relatedFor(tk);
    container.querySelectorAll(".sb-single-trace").forEach((el) => {
      const k = el.dataset.tk;
      el.classList.toggle("dimmed", Boolean(rel && !rel.has(k)));
      el.classList.toggle("lit", Boolean(tk && k === tk));
    });
  }

  container.querySelectorAll(".sb-single-trace").forEach((el) => {
    const k = el.dataset.tk;
    el.addEventListener("mouseenter", () => apply(k));
    el.addEventListener("mouseleave", () => apply(pinned));
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      pinned = pinned === k ? null : k;
      apply(pinned);
    });
  });
}

// ── 2. FLOW GRAPH ────────────────────────────────────────────────────────

export function renderFlowGraphView(container, ctx) {
  const { scope, stage, selectedInsnGraph, showRemoved, activeStep, onSelectInsn } = ctx;
  if (scope === "sequence" && stage) {
    return renderSequenceFlowGraph(container, stage, {
      showRemoved,
      activeStepInsnIdx: activeStep?.insn_index ?? null,
      activeStepDeltas: activeStep?.reg_deltas ?? null,
      onSelectInsn,
    });
  }
  if (selectedInsnGraph) {
    let pinned = null;
    let hovered = null;
    return renderSingleFlowGraph(container, selectedInsnGraph, {
      showRemoved,
      activeFocus: () => hovered || pinned,
      onHover: (k) => {
        hovered = k;
      },
      onPin: (k) => {
        pinned = pinned === k ? null : k;
      },
      liveDeltas:
        activeStep && activeStep.insn_index === selectedInsnGraph.insn_index
          ? activeStep.reg_deltas
          : null,
    });
  }
  container.innerHTML = `<div class="empty-state"><p class="empty-sub">No flow graph available.</p></div>`;
  return () => {};
}

// ── 3. SPEC & DEPENDENCY MATRIX ──────────────────────────────────────────

export function renderSpecMatrixView(container, ctx) {
  const { scope, stage, selectedInsnGraph, showRemoved } = ctx;

  if (scope === "sequence" && stage) {
    const reads = stage.sequence_reads || [];
    const mods = stage.sequence_modifies || [];
    const insns = stage.instructions || [];

    const specLines = [];
    insns.forEach((insn) => {
      specLines.push({
        header: true,
        text: `// I${insn.insn_index} · ${insn.address} · ${insn.disassembly}`,
        focus: [],
      });
      const outs = showRemoved
        ? insn.outputs
        : insn.outputs.filter((o) => o.status !== "eliminated");
      for (const out of outs) {
        specLines.push({
          text: `${out.name.padEnd(8)} ← ${out.formula}`,
          note: out.status === "eliminated" ? `dead (${out.status_reason || "unused"})` : out.action,
          eliminated: out.status === "eliminated",
          focus: [out.parent, ...out.deps],
        });
      }
    });

    renderMatrixShell(
      container,
      specLines,
      reads,
      mods.map((m) => ({
        name: m.name,
        parent: m.parent,
        action: `I${m.source_insn}`,
        deps: m.deps,
        roles: Object.fromEntries(m.deps.map((d) => [d, "uses"])),
        eliminated: false,
      }))
    );
  } else if (selectedInsnGraph) {
    const insn = selectedInsnGraph;
    const reads = insn.inputs || [];
    const outs = showRemoved
      ? insn.outputs
      : insn.outputs.filter((o) => o.status !== "eliminated");

    const specLines = [];
    const steps = showRemoved
      ? insn.steps
      : insn.steps.filter((s) => s.status !== "eliminated");
    for (const st of steps) {
      if (st.kind === "compute" || st.kind === "memory" || st.kind === "guard" || st.kind === "commit") {
        specLines.push({
          text: st.expr,
          note: st.note,
          eliminated: st.status === "eliminated",
          focus: st.deps,
        });
      }
    }
    for (const out of outs) {
      specLines.push({
        text: `${out.name.padEnd(8)} ← ${out.formula}`,
        note: out.status_reason || out.action,
        eliminated: out.status === "eliminated",
        focus: [out.name, ...out.deps],
      });
    }
    specLines.push({
      text: `end      ${insn.control_summary}`,
      note: "control",
      focus: [],
    });

    renderMatrixShell(
      container,
      specLines,
      reads,
      outs.map((o) => ({
        name: o.name,
        parent: o.name,
        action: o.status === "eliminated" ? "dead" : o.action,
        deps: o.deps,
        roles: o.roles || {},
        eliminated: o.status === "eliminated",
      }))
    );
  } else {
    container.innerHTML = `<div class="empty-state"><p class="empty-sub">No semantics available.</p></div>`;
  }
}

function renderMatrixShell(container, specLines, reads, rows) {
  let pinned = null;
  container.innerHTML = `
    <div class="matrix-layout">
      <div class="sb-col matrix-pane-left">
        <div class="ed-section-head">
          <span class="ed-title">Specification</span>
          <span class="hint">Hover a row or column to sync</span>
        </div>
        <div>
          ${specLines
            .map(
              (l) => `
            <div class="spec-row ${l.header ? "spec-row-hdr" : ""} ${l.eliminated ? "is-eliminated" : ""}" data-fl="${esc((l.focus || []).join(","))}">
              <span class="spec-code mono">${esc(l.text)}</span>
              ${l.note ? `<span class="spec-note">${esc(l.note)}</span>` : ""}
            </div>`
            )
            .join("")}
        </div>
      </div>

      <div class="sb-col">
        <div class="ed-section-head">
          <span class="ed-title">Dependency matrix</span>
          <span class="hint">Modifies × Reads</span>
        </div>
        <div class="table-wrap" style="border-top:none">
          <table>
            <thead>
              <tr>
                <th>Modifies</th>
                <th>Source</th>
                ${reads
                  .map((r) => {
                    const col = toneColorForName(r.parent, r.is_flag);
                    return `<th style="text-align:center"><button type="button" class="mx-col-btn mx-col" data-mk="${esc(r.name)}"><i class="port-dot" style="background:${col}"></i>${esc(r.name)}</button></th>`;
                  })
                  .join("")}
              </tr>
            </thead>
            <tbody>
              ${
                rows.length
                  ? rows
                      .map(
                        (row) => `
                  <tr class="mx-row ${row.eliminated ? "is-eliminated-item" : ""}" data-mk="${esc(row.parent)}" data-deps="${esc(row.deps.join(","))}">
                    <td class="mono" style="font-weight:500">${esc(row.name)}</td>
                    <td class="mono muted">${esc(row.action)}</td>
                    ${reads
                      .map((r) => {
                        const has = row.deps.includes(r.name) || row.deps.includes(r.parent);
                        if (!has) return `<td style="text-align:center;color:var(--arch-ink4);opacity:0.25">·</td>`;
                        const role = row.roles[r.name] || row.roles[r.parent] || "uses";
                        const col = toneColorForName(r.parent, r.is_flag);
                        return `<td style="text-align:center"><span class="mx-cell-mark"><i class="port-dot" style="background:${col}"></i>${esc(role)}</span></td>`;
                      })
                      .join("")}
                  </tr>`
                      )
                      .join("")
                  : `<tr><td colspan="${reads.length + 2}" class="muted">No modifications</td></tr>`
              }
            </tbody>
          </table>
        </div>
      </div>
    </div>
  `;

  function applyFocus(key) {
    container.querySelectorAll(".mx-row").forEach((tr) => {
      const mk = tr.dataset.mk;
      const deps = (tr.dataset.deps || "").split(",");
      const hit = !key || mk === key || deps.includes(key);
      tr.classList.toggle("dimmed", !hit);
      tr.classList.toggle("lit-row", Boolean(key && mk === key));
    });
    container.querySelectorAll(".spec-row:not(.spec-row-hdr)").forEach((el) => {
      const fl = (el.dataset.fl || "").split(",");
      const hit = !key || fl.includes(key);
      el.classList.toggle("dimmed", !hit);
      el.classList.toggle("lit-row", Boolean(key && fl.includes(key)));
    });
  }

  container.querySelectorAll(".mx-row, .mx-col").forEach((el) => {
    const k = el.dataset.mk;
    el.addEventListener("mouseenter", () => applyFocus(k));
    el.addEventListener("mouseleave", () => applyFocus(pinned));
    el.addEventListener("click", () => {
      pinned = pinned === k ? null : k;
      applyFocus(pinned);
    });
  });
}

// ── 4. BIT-LEVEL RTL (Unified Sequence Schematic + Per-Insn Details) ─────

export function renderMicroarchView(container, ctx) {
  const {
    scope,
    report,
    insnReport,
    selectedInsnIdx,
    selectedInsnGraph,
    stage,
    activeStep,
    onPickMicroInsn,
    onSelectInsn,
    onSyncSelectedInsn,
  } = ctx;

  if (!insnReport && !(scope === "sequence" && stage?.instructions?.length)) {
    container.innerHTML = `<div class="empty-state"><p class="empty-sub">Select an instruction to inspect bit-level RTL.</p></div>`;
    return () => {};
  }

  const showUnifiedSequence =
    scope === "sequence" && stage && (stage.instructions || []).length > 1;
  const allInsns = report?.instructions || [];

  const singleSwitcherHtml =
    !showUnifiedSequence && allInsns.length > 1
      ? `<div class="canvas-strip" style="border-bottom:1px solid var(--border-subtle)">
          <div class="canvas-strip-left">
            ${allInsns
              .map(
                (ins) => `
              <button type="button" class="focus-link ${ins.index === insnReport?.index ? "active" : ""}" data-micro-idx="${ins.index}">
                <span class="muted">I${ins.index}</span> ${esc(ins.disassembly)}
              </button>`
              )
              .join("")}
          </div>
        </div>`
      : "";

  container.innerHTML = `
    <div class="micro-stack">
      ${singleSwitcherHtml}
      <div id="micro-rtl-dag"></div>
      <div id="micro-insn-details" class="micro-details-body"></div>
    </div>
  `;

  const detailsHost = container.querySelector("#micro-insn-details");
  function renderDetailsFor(idx) {
    const targetReport = allInsns[idx] || allInsns[0] || insnReport;
    const targetGraph = stage?.instructions?.find((g) => g.insn_index === targetReport?.index);
    renderMicroarchDetails(detailsHost, report, targetReport, targetGraph, stage);
  }

  renderDetailsFor(selectedInsnIdx ?? insnReport?.index ?? 0);
  wireSwitcher(container, onPickMicroInsn);

  const dagHost = container.querySelector("#micro-rtl-dag");
  if (showUnifiedSequence) {
    return renderSequenceRtlDagSvg(dagHost, stage, {
      selectedInsnIdx: selectedInsnIdx ?? 0,
      activeStepInsnIdx: activeStep?.insn_index ?? null,
      onFocusInsn: (idx) => {
        renderDetailsFor(idx);
        onSyncSelectedInsn?.(idx);
      },
      onDrillSingle: (idx) => {
        onSelectInsn?.(idx);
      },
    });
  }
  return renderRtlDagSvg(dagHost, selectedInsnGraph?.rtl_nodes || []);
}

function renderMicroarchDetails(container, report, insnReport, selectedInsnGraph, stage) {
  if (!container || !insnReport) return;

  const a = insnReport.analysis;
  if (!a) {
    container.innerHTML = `
      <div class="notice notice-error">I${insnReport.index} (${esc(insnReport.disassembly)}) was not lifted: ${esc(insnReport.lift_error || insnReport.lift_status)}</div>
      ${
        insnReport.sem_program
          ? `<details class="disclosure" open><summary>SemProgram (.asem)</summary><pre class="code-lines">${esc(insnReport.sem_program)}</pre></details>`
          : ""
      }
    `;
    return;
  }

  const s = a.simplifier;
  const f = a.fidelity;
  const fx = a.effects;

  const ruleTags = s.fired_rules.length
    ? s.fired_rules
        .map(
          (r) =>
            `<span class="tag tag-green mono">${esc(r.rule)} ×${r.applied}${r.choice_sensitive ? " (choice)" : ""}</span>`
        )
        .join(" ")
    : `<span class="hint">no local rules fired</span>`;

  const stageRules = stage?.stats?.fired_rules?.length
    ? stage.stats.fired_rules
        .map((r) => `<span class="tag tag-accent mono">${esc(r.rule)} ×${r.applied}</span>`)
        .join(" ")
    : "";

  const stageLinesArr = selectedInsnGraph?.rtl_lines || a.simplified_rtl;
  const stageCtrl = selectedInsnGraph?.rtl_control || a.simplified_control;
  const stageNodeCount = selectedInsnGraph ? selectedInsnGraph.raw_node_count : s.simplified_nodes;
  const stageHeading = stage ? `Stage RTL (${stage.label})` : "Simplified RTL";
  const stagePct =
    s.raw_nodes > 0 ? Math.round(((s.raw_nodes - stageNodeCount) / s.raw_nodes) * 100) : 0;

  const simpLines = stageLinesArr.length
    ? stageLinesArr.map((l, i) => `${String(i).padStart(2, "0")}: ${l}`).join("\n")
    : "; (all nodes folded or eliminated in this stage)";
  const rawLines = a.raw_rtl.length
    ? a.raw_rtl.map((l, i) => `${String(i).padStart(2, "0")}: ${l}`).join("\n")
    : "; (control transfer only)";

  const kbRows = a.known_bits
    .map(
      (e) => `
    <tr>
      <td class="mono"><strong>${esc(e.value)}</strong> <span class="muted">i${e.bits}</span></td>
      <td>${renderBitPattern(e.pattern, "known")}</td>
      <td class="mono">${e.known_const_hex ? `<span class="tag tag-green">${esc(e.known_const_hex)}</span>` : "—"}</td>
      <td class="mono muted">${e.unsigned_range ? `[${esc(e.unsigned_range.min_hex)}, ${esc(e.unsigned_range.max_hex)}]` : "full"}</td>
      <td>${e.choice_dependent ? `<span class="tag tag-amber">choice</span>` : "—"}</td>
    </tr>`
    )
    .join("");

  const regWriteRows = a.register_writes
    .map(
      (w) => `
    <tr>
      <td class="mono" style="font-weight:500">${esc(w.register)}</td>
      <td class="mono muted">${esc(w.parent_register)} (i${w.parent_bits})</td>
      <td><span class="tag tag-accent">${esc(w.write_kind)}</span></td>
      <td class="mono">${esc(w.written_mask_hex)}</td>
      <td class="mono muted">${esc(w.preserved_mask_hex)}</td>
      <td class="mono muted">${esc(w.known_zero_mask_hex)}</td>
      <td class="mono">${w.known_const_hex ? `<span class="tag tag-green">${esc(w.known_const_hex)}</span>` : "—"}</td>
    </tr>`
    )
    .join("");

  const memRows = fx.memory_effects.length
    ? fx.memory_effects
        .map(
          (m) => `
      <tr>
        <td class="mono">${esc(m.kind)}${m.atomic_op ? ` (${esc(m.atomic_op)})` : ""}</td>
        <td class="mono muted">${esc(m.space)}</td>
        <td class="mono">i${m.addr_width_bits} / i${m.data_width_bits}</td>
        <td class="mono muted">${esc(m.endian)} · ${esc(m.ordering)}</td>
        <td class="mono muted">${esc(m.atomicity)}</td>
        <td class="mono muted">${esc(m.fault_policy)}</td>
      </tr>`
        )
        .join("")
    : `<tr><td colspan="6" class="muted">No guest memory accesses</td></tr>`;

  const choiceRows = fx.choices.length
    ? fx.choices
        .map(
          (c) => `
      <tr>
        <td class="mono">${esc(c.value)} (i${c.bits})</td>
        <td><span class="tag tag-amber">${esc(c.kind)}</span></td>
        <td class="mono muted">${esc(c.scope)}</td>
        <td class="mono muted">${esc(c.domain)}</td>
      </tr>`
        )
        .join("")
    : `<tr><td colspan="4" class="muted">Deterministic (no architectural choices)</td></tr>`;

  const cfgHtml =
    report?.cfg_blocks && report.cfg_blocks.length > 0
      ? `<div class="micro-band">
          <div class="ed-section-head">
            <span class="ed-title">Recovered CFG</span>
            <span class="mono hint">${report.cfg_blocks.length} blocks</span>
          </div>
          <div class="cfg-strip-row mono">
            ${report.cfg_blocks
              .map(
                (b) =>
                  `<span><strong style="color:var(--arch-accent)">BB#${b.block_id}</strong> <span class="muted">${esc(b.start_address)} · ${esc(formatTerminator(b.terminator))}</span></span>`
              )
              .join("")}
          </div>
        </div>`
      : "";

  container.innerHTML = `
    <div class="micro-band">
      <div class="ed-section-head">
        <span class="ed-title">RTL comparison — <span class="mono">I${insnReport.index}: ${esc(insnReport.disassembly)}</span></span>
        <span class="mono hint">${s.raw_nodes} → ${stageNodeCount} ops (${stagePct >= 0 ? `-${stagePct}%` : `+${Math.abs(stagePct)}%`}) · ${ruleTags} ${stageRules}</span>
      </div>
      <div class="ir-grid">
        <div class="code-box">
          <div class="code-box-header"><span>${esc(stageHeading)}</span><span class="mono muted">${stageNodeCount} ops</span></div>
          <pre class="code-lines">${esc(simpLines)}</pre>
          <div class="control-footer">control: ${esc(stageCtrl)}</div>
        </div>
        <div class="code-box">
          <div class="code-box-header"><span>Raw lifted RTL</span><span class="mono muted">${s.raw_nodes} ops</span></div>
          <pre class="code-lines">${esc(rawLines)}</pre>
          <div class="control-footer">control: ${esc(a.raw_control)}</div>
        </div>
      </div>
    </div>

    <div class="meta-strip">
      <span class="meta-kv"><span class="meta-k">Form</span><span class="meta-v">${esc(insnReport.decoder_form)}</span></span>
      <span class="meta-kv"><span class="meta-k">Width</span><span class="meta-v">${insnReport.operand_width}b</span></span>
      <span class="meta-kv"><span class="meta-k">Coverage</span><span class="meta-v">${esc(f.coverage)}</span></span>
      <span class="meta-kv"><span class="meta-k">Determinism</span><span class="meta-v">${esc(f.determinism)}</span></span>
      <span class="meta-kv"><span class="meta-k">Approximation</span><span class="meta-v">${esc(f.approximation)}</span></span>
    </div>

    <div class="micro-band">
      <div class="ed-section-head">
        <span class="ed-title">Register write masks</span>
        <span class="hint">Parent coordinates (ZeroExtend vs. Merge)</span>
      </div>
      <div class="table-wrap" style="border-top:none;border-bottom:none">
        <table>
          <thead>
            <tr><th>Register</th><th>Parent</th><th>Policy</th><th>Written</th><th>Preserved</th><th>Known zeros</th><th>Const</th></tr>
          </thead>
          <tbody>${regWriteRows || `<tr><td colspan="7" class="muted">No register writes</td></tr>`}</tbody>
        </table>
      </div>
    </div>

    <details class="disclosure" open>
      <summary>Known bits &amp; unsigned ranges (${a.known_bits.length} SSA values)</summary>
      <div class="table-wrap" style="border:none">
        <table>
          <thead>
            <tr><th>Value</th><th>Known bits (MSB → LSB)</th><th>Const</th><th>Range</th><th>Choice</th></tr>
          </thead>
          <tbody>${kbRows || `<tr><td colspan="5" class="muted">No SSA values</td></tr>`}</tbody>
        </table>
      </div>
    </details>

    ${cfgHtml}

    <div class="ir-grid" style="border-bottom:1px solid var(--border-subtle)">
      <div class="code-box">
        <div class="code-box-header"><span>Memory contracts</span></div>
        <div class="table-wrap" style="border:none">
          <table>
            <thead><tr><th>Kind</th><th>Space</th><th>Width</th><th>Order</th><th>Atomicity</th><th>Fault</th></tr></thead>
            <tbody>${memRows}</tbody>
          </table>
        </div>
      </div>
      <div class="code-box">
        <div class="code-box-header"><span>Architectural choices</span></div>
        <div class="table-wrap" style="border:none">
          <table>
            <thead><tr><th>Value</th><th>Kind</th><th>Scope</th><th>Domain</th></tr></thead>
            <tbody>${choiceRows}</tbody>
          </table>
        </div>
      </div>
    </div>

    ${
      insnReport.sem_program
        ? `<details class="disclosure">
             <summary>SemProgram (.asem verified micro-ops)</summary>
             <pre class="code-lines">${esc(insnReport.sem_program)}</pre>
           </details>`
        : ""
    }
    ${
      a.recorded_json
        ? `<details class="disclosure">
             <summary>ActionRecorder JSON</summary>
             <pre class="mono">${esc(JSON.stringify(a.recorded_json, null, 2))}</pre>
           </details>`
        : ""
    }
  `;
}

function wireSwitcher(container, onPickMicroInsn) {
  container.querySelectorAll("[data-micro-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      onPickMicroInsn?.(Number(btn.dataset.microIdx));
    });
  });
}
