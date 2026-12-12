// Architectural SVG Bezier schematic renderers with dynamic Pan & Zoom:
// 1. Single-Instruction 3-Column Dependency Flow
// 2. Multi-Instruction Sequence Interaction Flow
// 3. Single-Instruction 1:1 RTL Dataflow DAG
// 4. Unified Whole-Sequence 1:1 RTL Dataflow DAG (CFG-level grouped + cross-insn handoffs)

export function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

const PALETTE = [
  "#a66ee8", // violet
  "#7aa2f7", // slate blue
  "#5fc495", // sage
  "#67b7d1", // teal
  "#c68fd9", // orchid
  "#9cc582", // moss
];

export function toneColorForName(name, isFlag = false) {
  if (isFlag) return "#e0af68";
  if (name === "MEMORY" || name === "mem") return "#a66ee8";
  if (name === "PC" || name === "Control (PC)") return "#5fc495";
  if (name === "FAULT") return "#ec736b";
  let h = 0;
  for (let i = 0; i < name.length; i++) {
    h = (h * 31 + name.charCodeAt(i)) >>> 0;
  }
  return PALETTE[h % PALETTE.length];
}

// Show known-bits preview on a node ONLY when at least one bit is actually proven (0 or 1).
function formatUsefulKnownBits(pattern, maxChars = 14) {
  if (!pattern || !/[01]/.test(pattern)) return "";
  if (pattern.length <= maxChars) return pattern;
  const half = Math.floor(maxChars / 2);
  return `${pattern.slice(0, half)}…${pattern.slice(-half)}`;
}

// ── Interactive Pan & Zoom Controller ────────────────────────────────────

function zoomControlsHtml(prefix, includeExpand = false) {
  return `
    <div class="zoom-controls" aria-label="Zoom">
      <button type="button" class="zoom-btn" id="${prefix}-zoom-out" title="Zoom out">−</button>
      <button type="button" class="zoom-btn zoom-pct" id="${prefix}-zoom-reset" title="Reset 100%">100%</button>
      <button type="button" class="zoom-btn" id="${prefix}-zoom-in" title="Zoom in">+</button>
      <button type="button" class="zoom-btn" id="${prefix}-zoom-fit" title="Fit entire graph">Fit</button>
      ${includeExpand ? `<button type="button" class="zoom-btn" id="${prefix}-zoom-expand" title="Expand height">⤢</button>` : ""}
    </div>`;
}

function attachPanZoom(viewport, stage, controls, opts = {}) {
  if (!viewport || !stage) return { fit: () => {}, focusElement: () => {}, destroy: () => {} };

  const minScale = opts.minScale ?? 0.08;
  const maxScale = opts.maxScale ?? 2.6;
  const autoFit = opts.autoFit ?? true;

  let scale = 1;
  let tx = 0;
  let ty = 0;
  let dragging = false;
  let moved = false;
  let startX = 0;
  let startY = 0;
  let startTx = 0;
  let startTy = 0;
  let destroyed = false;

  function applyTransform() {
    stage.style.transform = `translate3d(${tx.toFixed(1)}px, ${ty.toFixed(1)}px, 0) scale(${scale.toFixed(4)})`;
    if (controls?.pctEl) {
      controls.pctEl.textContent = `${Math.round(scale * 100)}%`;
    }
  }

  function zoomAt(clientX, clientY, nextScale) {
    const clamped = Math.max(minScale, Math.min(maxScale, nextScale));
    const vRect = viewport.getBoundingClientRect();
    const px = clientX - vRect.left;
    const py = clientY - vRect.top;
    const ratio = clamped / scale;
    tx = px - (px - tx) * ratio;
    ty = py - (py - ty) * ratio;
    scale = clamped;
    applyTransform();
  }

  function zoomCenter(factor) {
    const vRect = viewport.getBoundingClientRect();
    zoomAt(vRect.left + vRect.width / 2, vRect.top + vRect.height / 2, scale * factor);
  }

  function measureContent() {
    const child = stage.firstElementChild;
    const sw = Math.max(
      1,
      stage.offsetWidth,
      stage.scrollWidth,
      child ? child.offsetWidth : 0,
      child ? child.scrollWidth : 0
    );
    const sh = Math.max(
      1,
      stage.offsetHeight,
      stage.scrollHeight,
      child ? child.offsetHeight : 0,
      child ? child.scrollHeight : 0
    );
    return { sw, sh };
  }

  function fit() {
    if (destroyed) return;
    const vw = viewport.clientWidth;
    const vh = viewport.clientHeight;
    if (vw <= 10 || vh <= 10) return;
    const { sw, sh } = measureContent();

    const pad = 20;
    const sx = (vw - pad * 2) / sw;
    const sy = (vh - pad * 2) / sh;
    scale = Math.max(minScale, Math.min(1.0, sx, sy));
    tx = (vw - sw * scale) / 2;
    ty = (vh - sh * scale) / 2;
    applyTransform();
  }

  function reset() {
    scale = 1;
    tx = 16;
    ty = 16;
    applyTransform();
  }

  function focusElement(el) {
    if (!el || destroyed) return;
    const vw = viewport.clientWidth;
    const vh = viewport.clientHeight;
    if (vw <= 10 || vh <= 10) return;

    const sRect = stage.getBoundingClientRect();
    const eRect = el.getBoundingClientRect();
    const { sw, sh } = measureContent();
    const curScaleX = sRect.width > 0 ? sRect.width / sw : scale;
    const curScaleY = sRect.height > 0 ? sRect.height / sh : scale;
    const localX = (eRect.left - sRect.left) / curScaleX;
    const localY = (eRect.top - sRect.top) / curScaleY;
    const localW = eRect.width / curScaleX;
    const localH = eRect.height / curScaleY;

    const pad = 32;
    scale = Math.max(
      minScale,
      Math.min(1.0, (vw - pad * 2) / Math.max(1, localW), (vh - pad * 2) / Math.max(1, localH))
    );
    tx = vw / 2 - (localX + localW / 2) * scale;
    ty = vh / 2 - (localY + localH / 2) * scale;
    applyTransform();
  }

  const onWheel = (e) => {
    e.preventDefault();
    const factor = Math.exp(-e.deltaY * 0.0015);
    zoomAt(e.clientX, e.clientY, scale * factor);
  };

  const onPointerDown = (e) => {
    if (e.button !== 0) return;
    dragging = true;
    moved = false;
    startX = e.clientX;
    startY = e.clientY;
    startTx = tx;
    startTy = ty;
    viewport.classList.add("dragging");
  };

  const onPointerMove = (e) => {
    if (!dragging) return;
    const dx = e.clientX - startX;
    const dy = e.clientY - startY;
    if (Math.abs(dx) > 4 || Math.abs(dy) > 4) moved = true;
    if (moved) {
      tx = startTx + dx;
      ty = startTy + dy;
      applyTransform();
    }
  };

  const onPointerUp = () => {
    if (!dragging) return;
    dragging = false;
    viewport.classList.remove("dragging");
  };

  const onClickCapture = (e) => {
    if (moved) {
      e.stopPropagation();
      e.preventDefault();
      moved = false;
    }
  };

  const onDblClick = (e) => {
    if (e.target === viewport || e.target === stage || e.target.classList.contains("srtl-canvas")) {
      fit();
    }
  };

  viewport.addEventListener("wheel", onWheel, { passive: false });
  viewport.addEventListener("pointerdown", onPointerDown);
  window.addEventListener("pointermove", onPointerMove);
  window.addEventListener("pointerup", onPointerUp);
  viewport.addEventListener("click", onClickCapture, true);
  viewport.addEventListener("dblclick", onDblClick);

  controls?.inBtn?.addEventListener("click", () => zoomCenter(1.22));
  controls?.outBtn?.addEventListener("click", () => zoomCenter(1 / 1.22));
  controls?.pctEl?.addEventListener("click", reset);
  controls?.fitBtn?.addEventListener("click", fit);
  controls?.expandBtn?.addEventListener("click", () => {
    const expanded = viewport.classList.toggle("pz-viewport-expanded");
    controls.expandBtn.textContent = expanded ? "⤡" : "⤢";
    requestAnimationFrame(fit);
  });

  if (autoFit) {
    requestAnimationFrame(() => requestAnimationFrame(fit));
    // Re-fit once web fonts settle so monospace widths never cause right-edge clipping
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(() => {
        if (!destroyed) requestAnimationFrame(fit);
      });
    }
  } else {
    applyTransform();
  }

  return {
    fit,
    reset,
    focusElement,
    destroy: () => {
      destroyed = true;
      viewport.removeEventListener("wheel", onWheel);
      viewport.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      viewport.removeEventListener("click", onClickCapture, true);
      viewport.removeEventListener("dblclick", onDblClick);
    },
  };
}

// ── 1. Single-Instruction 3-Column Bezier Flow Graph ─────────────────────

export function renderSingleFlowGraph(container, insn, opts) {
  const { showRemoved, activeFocus, onHover, onPin, liveDeltas } = opts;

  const visibleSteps = showRemoved
    ? insn.steps
    : insn.steps.filter((s) => s.status !== "eliminated");
  const visibleOutputs = showRemoved
    ? insn.outputs
    : insn.outputs.filter((o) => o.status !== "eliminated");

  const deltaByName = new Map();
  if (liveDeltas) {
    for (const d of liveDeltas) deltaByName.set(d.parent, d);
  }

  container.innerHTML = `
    <div class="flow-shell">
      <div class="canvas-strip">
        <span id="single-flow-status" class="muted">Hover or click any input, operation, or output to trace dependencies.</span>
        <div class="canvas-strip-right">
          <div class="flow-legend">
            <span><i class="leg-line leg-data"></i>Data</span>
            <span><i class="leg-line leg-flag"></i>Flag</span>
            <span><i class="leg-line leg-elim"></i>Dead</span>
          </div>
          ${zoomControlsHtml("sf", true)}
        </div>
      </div>
      <div class="pz-viewport" id="sf-viewport">
        <div class="pz-stage" id="sf-stage">
          <div class="flow-grid-3" id="single-flow-canvas">
            <svg class="flow-svg" id="single-flow-svg" aria-hidden="true"></svg>

            <div class="flow-col">
              <div class="flow-col-title">Reads</div>
              ${
                insn.inputs.length
                  ? insn.inputs
                      .map((inp) => {
                        const col = toneColorForName(inp.parent, inp.is_flag);
                        return `
                  <div class="flow-card trace-node" id="sf-in-${cssId(inp.name)}" data-trace-type="in" data-trace-key="${esc(inp.name)}" style="--node-accent:${col}">
                    <div class="flow-card-head">
                      <strong class="mono">${esc(inp.name)}</strong>
                      <span class="mono muted" style="font-size:10.5px">${inp.bits}b</span>
                    </div>
                    <div class="flow-card-sub">${esc(inp.kind)}${inp.parent !== inp.name ? ` · ${esc(inp.parent)}` : ""}</div>
                  </div>`;
                      })
                      .join("")
                  : `<div class="flow-empty">Constants only</div>`
              }
            </div>

            <div class="flow-col">
              <div class="flow-col-title">Operations</div>
              ${
                visibleSteps.length
                  ? visibleSteps
                      .map((st) => {
                        const isElim = st.status === "eliminated";
                        return `
                  <div class="flow-card trace-node ${isElim ? "is-eliminated is-eliminated-item" : ""}" id="sf-st-${cssId(st.id)}" data-trace-type="st" data-trace-key="${esc(st.id)}">
                    <div class="flow-card-head">
                      <span style="font-size:12px;font-weight:500">${st.num}. ${esc(st.title)}</span>
                      <span class="ed-op-kind k-${esc(st.kind)} mono" style="min-width:auto">${esc(st.kind)}</span>
                    </div>
                    <div class="flow-expr mono">${esc(st.expr)}</div>
                    ${st.status_reason ? `<div class="flow-card-sub" style="color:${isElim ? "var(--arch-red)" : "var(--arch-accent)"}">${esc(st.status_reason)}</div>` : ""}
                  </div>`;
                      })
                      .join("")
                  : `<div class="flow-empty">All operations eliminated</div>`
              }
            </div>

            <div class="flow-col">
              <div class="flow-col-title">Modifies</div>
              ${
                visibleOutputs.length
                  ? visibleOutputs
                      .map((out) => {
                        const isElim = out.status === "eliminated";
                        const col = isElim ? "#ec736b" : toneColorForName(out.parent, out.is_flag);
                        const delta = deltaByName.get(out.parent);
                        return `
                  <div class="flow-card trace-node ${isElim ? "is-eliminated is-eliminated-item" : ""}" id="sf-out-${cssId(out.id)}" data-trace-type="out" data-trace-key="${esc(out.id)}" style="--node-accent:${col}">
                    <div class="flow-card-head">
                      <strong class="mono">${esc(out.name)}</strong>
                      <span class="tag ${isElim ? "tag-red" : out.is_flag ? "tag-amber" : ""}">${esc(isElim ? "dead" : out.action)}</span>
                    </div>
                    <div class="flow-expr mono">${esc(out.formula)}</div>
                    ${out.previous_formula ? `<div class="effect-prev mono">was: ${esc(out.previous_formula)}</div>` : ""}
                    ${delta ? `<div class="live-inline">${esc(delta.old_hex)} → ${esc(delta.new_hex)}</div>` : ""}
                    ${out.status_reason ? `<div class="flow-card-sub" style="color:${isElim ? "var(--arch-red)" : "var(--arch-accent)"}">${esc(out.status_reason)}</div>` : ""}
                  </div>`;
                      })
                      .join("")
                  : `<div class="flow-empty">No architectural writes</div>`
              }
            </div>
          </div>
        </div>
        <div class="pz-hint mono">Wheel zoom · Drag pan · Dbl-click fit</div>
      </div>
    </div>
  `;

  const canvas = container.querySelector("#single-flow-canvas");
  const svg = container.querySelector("#single-flow-svg");
  const statusEl = container.querySelector("#single-flow-status");

  const pz = attachPanZoom(
    container.querySelector("#sf-viewport"),
    container.querySelector("#sf-stage"),
    {
      inBtn: container.querySelector("#sf-zoom-in"),
      outBtn: container.querySelector("#sf-zoom-out"),
      pctEl: container.querySelector("#sf-zoom-reset"),
      fitBtn: container.querySelector("#sf-zoom-fit"),
      expandBtn: container.querySelector("#sf-zoom-expand"),
    },
    { autoFit: true }
  );

  const edges = [];
  for (const st of visibleSteps) {
    for (const dep of st.deps) {
      const inp = insn.inputs.find((i) => i.name === dep);
      if (inp) {
        edges.push({
          from: `in:${inp.name}`,
          fromElId: `sf-in-${cssId(inp.name)}`,
          to: `st:${st.id}`,
          toElId: `sf-st-${cssId(st.id)}`,
          color: st.status === "eliminated" ? "#ec736b" : toneColorForName(inp.parent, inp.is_flag),
          dashed: inp.is_flag || st.kind === "guard" || st.status === "eliminated",
          eliminated: st.status === "eliminated",
        });
      }
    }
  }
  for (const out of visibleOutputs) {
    const stepId = out.step_ids[out.step_ids.length - 1];
    const st = visibleSteps.find((s) => s.id === stepId);
    if (st) {
      edges.push({
        from: `st:${st.id}`,
        fromElId: `sf-st-${cssId(st.id)}`,
        to: `out:${out.id}`,
        toElId: `sf-out-${cssId(out.id)}`,
        color: out.status === "eliminated" ? "#ec736b" : toneColorForName(out.parent, out.is_flag),
        dashed: out.status === "eliminated" || out.category === "fault",
        eliminated: out.status === "eliminated",
      });
    } else {
      for (const dep of out.deps) {
        const inp = insn.inputs.find((i) => i.name === dep);
        if (inp) {
          edges.push({
            from: `in:${inp.name}`,
            fromElId: `sf-in-${cssId(inp.name)}`,
            to: `out:${out.id}`,
            toElId: `sf-out-${cssId(out.id)}`,
            color: out.status === "eliminated" ? "#ec736b" : toneColorForName(inp.parent, inp.is_flag),
            dashed: out.status === "eliminated",
            eliminated: out.status === "eliminated",
          });
        }
      }
    }
  }

  function relatedFor(focusKey) {
    if (!focusKey) return null;
    const rel = new Set([focusKey]);
    const [kind, key] = splitKey(focusKey);
    if (kind === "in") {
      for (const st of visibleSteps) {
        if (st.deps.includes(key)) rel.add(`st:${st.id}`);
      }
      for (const out of visibleOutputs) {
        if (out.deps.includes(key)) {
          rel.add(`out:${out.id}`);
          out.step_ids.forEach((sid) => rel.add(`st:${sid}`));
        }
      }
    } else if (kind === "out") {
      const out = visibleOutputs.find((o) => o.id === key);
      if (out) {
        out.deps.forEach((d) => rel.add(`in:${d}`));
        out.step_ids.forEach((sid) => rel.add(`st:${sid}`));
      }
    } else if (kind === "st") {
      const st = visibleSteps.find((s) => s.id === key);
      if (st) {
        st.deps.forEach((d) => rel.add(`in:${d}`));
        st.modifies.forEach((oid) => rel.add(`out:${oid}`));
      }
    }
    return rel;
  }

  function draw(focusKey) {
    const rel = relatedFor(focusKey);
    container.querySelectorAll(".trace-node").forEach((el) => {
      const k = `${el.dataset.traceType}:${el.dataset.traceKey}`;
      el.classList.toggle("dimmed", Boolean(rel && !rel.has(k)));
      el.classList.toggle("lit", Boolean(focusKey && k === focusKey));
    });
    drawBezierEdges(canvas, svg, edges, rel);
    if (statusEl) {
      if (!focusKey) {
        statusEl.innerHTML = `<span class="muted">Hover or click any input, operation, or output to trace dependencies.</span>`;
      } else {
        const [kind, key] = splitKey(focusKey);
        if (kind === "in") {
          const outs = visibleOutputs.filter((o) => o.deps.includes(key)).map((o) => o.name);
          statusEl.innerHTML = `<strong class="mono">${esc(key)}</strong> feeds <span class="mono">${outs.length ? esc(outs.join(", ")) : "nothing"}</span>`;
        } else if (kind === "st") {
          const st = visibleSteps.find((s) => s.id === key);
          if (st) statusEl.innerHTML = `<strong>Step ${st.num}: ${esc(st.title)}</strong> — <code class="mono">${esc(st.expr)}</code>`;
        } else if (kind === "out") {
          const out = visibleOutputs.find((o) => o.id === key);
          if (out) statusEl.innerHTML = `<strong class="mono">${esc(out.name)}</strong> ← <code class="mono">${esc(out.formula)}</code>`;
        }
      }
    }
  }

  container.querySelectorAll(".trace-node").forEach((el) => {
    const k = `${el.dataset.traceType}:${el.dataset.traceKey}`;
    el.addEventListener("mouseenter", () => {
      onHover?.(k);
      draw(k);
    });
    el.addEventListener("mouseleave", () => {
      onHover?.(null);
      draw(activeFocus());
    });
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      onPin?.(k);
      draw(activeFocus());
    });
  });

  const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => draw(activeFocus())) : null;
  if (ro && canvas) ro.observe(canvas);
  requestAnimationFrame(() => draw(activeFocus()));
  return () => {
    ro?.disconnect();
    pz.destroy();
  };
}

// ── 2. Multi-Instruction Sequence Interaction Flow Graph ─────────────────

export function renderSequenceFlowGraph(container, stage, opts) {
  const { showRemoved, activeStepInsnIdx, activeStepDeltas, onSelectInsn } = opts;

  const insns = stage.instructions || [];
  const edges = stage.edges || [];
  const insnByIdx = new Map(insns.map((ins) => [ins.insn_index, ins]));

  const deltaMap = new Map();
  if (activeStepDeltas) {
    for (const d of activeStepDeltas) deltaMap.set(d.parent, d);
  }

  let pinnedKey = null;

  container.innerHTML = `
    <div class="flow-shell">
      <div class="canvas-strip">
        <span id="seq-flow-status" class="muted">Hover or click any port to trace cross-instruction flow. Click a header for single-instruction scope.</span>
        <div class="canvas-strip-right">
          <div class="flow-legend">
            <span><i class="leg-line leg-data"></i>Register</span>
            <span><i class="leg-line leg-flag"></i>Flag</span>
            <span><i class="leg-line leg-elim"></i>Overwritten</span>
          </div>
          ${zoomControlsHtml("sq", true)}
        </div>
      </div>
      <div class="pz-viewport" id="sq-viewport">
        <div class="pz-stage" id="sq-stage">
          <div class="seq-flow-track" id="seq-flow-canvas">
            <svg class="flow-svg" id="seq-flow-svg" aria-hidden="true"></svg>
            ${insns
              .map((insn) => {
                const idx = insn.insn_index;
                const liveOuts = insn.outputs.filter((o) => o.status !== "eliminated");
                const deadOuts = insn.outputs.filter((o) => o.status === "eliminated");
                const isActivePC = activeStepInsnIdx === idx;
                return `
              <div class="seq-col ${isActivePC ? "seq-col-active-pc" : ""} ${insn.fully_eliminated ? "seq-col-elim" : ""}" data-seq-idx="${idx}">
                <div class="seq-col-header" data-drill-idx="${idx}" title="Inspect I${idx} alone">
                  <div class="seq-col-top mono">
                    <span>I${idx} · BB#${insn.block_id} · ${esc(insn.address)}</span>
                    <span>${isActivePC ? `<span style="color:var(--arch-green)">● PC</span>` : `${insn.raw_node_count} ops`}</span>
                  </div>
                  <div class="seq-col-disasm mono">${esc(insn.disassembly)}</div>
                </div>

                <div class="seq-ports-group">
                  <div class="seq-port-heading">Reads</div>
                  ${
                    insn.inputs.length
                      ? insn.inputs
                          .map((inp) => {
                            const col = toneColorForName(inp.parent, inp.is_flag);
                            return `
                      <div class="seq-port seq-trace" id="sq-in-${idx}-${cssId(inp.parent)}" data-sk="in:${idx}:${esc(inp.parent)}" style="--node-accent:${col}">
                        <span class="port-dot" style="background:${col}"></span>
                        <span class="mono port-name">${esc(inp.name)}</span>
                        <span class="port-meta mono">${inp.bits}b</span>
                      </div>`;
                          })
                          .join("")
                      : `<div class="seq-port-none">constants</div>`
                  }
                </div>

                <div class="seq-ports-group">
                  <div class="seq-port-heading">Modifies</div>
                  ${
                    liveOuts.length
                      ? liveOuts
                          .map((out) => {
                            const col = toneColorForName(out.parent, out.is_flag);
                            const liveD = isActivePC ? deltaMap.get(out.parent) : null;
                            return `
                      <div class="seq-port seq-port-out seq-trace" id="sq-out-${idx}-${cssId(out.parent)}" data-sk="out:${idx}:${esc(out.parent)}" style="--node-accent:${col}" title="${esc(out.status_reason || out.formula)}">
                        <div class="seq-port-row">
                          <span class="port-dot" style="background:${col}"></span>
                          <span class="mono port-name">${esc(out.name)}</span>
                          <span class="port-meta">${esc(out.action)}</span>
                        </div>
                        <div class="seq-port-formula mono">${esc(out.formula)}</div>
                        ${liveD ? `<div class="live-inline">${esc(liveD.old_hex)} → ${esc(liveD.new_hex)}</div>` : ""}
                      </div>`;
                          })
                          .join("")
                      : `<div class="seq-port-none">none</div>`
                  }
                  ${
                    showRemoved && deadOuts.length
                      ? `<div class="seq-dead-group" title="Eliminated dead writes">
                          ${deadOuts
                            .map(
                              (o) =>
                                `<span class="seq-dead-chip" id="sq-out-${idx}-${cssId(o.parent)}" title="${esc(o.status_reason || "eliminated")}">${esc(o.name)}</span>`
                            )
                            .join("")}
                        </div>`
                      : ""
                  }
                </div>
              </div>`;
              })
              .join("")}
          </div>
        </div>
        <div class="pz-hint mono">Wheel zoom · Drag pan · Dbl-click fit</div>
      </div>
    </div>
  `;

  const canvas = container.querySelector("#seq-flow-canvas");
  const svg = container.querySelector("#seq-flow-svg");
  const statusEl = container.querySelector("#seq-flow-status");

  const pz = attachPanZoom(
    container.querySelector("#sq-viewport"),
    container.querySelector("#sq-stage"),
    {
      inBtn: container.querySelector("#sq-zoom-in"),
      outBtn: container.querySelector("#sq-zoom-out"),
      pctEl: container.querySelector("#sq-zoom-reset"),
      fitBtn: container.querySelector("#sq-zoom-fit"),
      expandBtn: container.querySelector("#sq-zoom-expand"),
    },
    { autoFit: true }
  );

  const svgEdges = [];
  for (const e of edges) {
    if (e.kind === "killed" && !showRemoved) continue;
    const fromInsn = insnByIdx.get(e.from_insn);
    const toInsn = insnByIdx.get(e.to_insn);
    if (!fromInsn || !toInsn) continue;

    const fromOutObj = fromInsn.outputs.find((o) => o.name === e.from_output);
    const toInObj = toInsn.inputs.find((i) => i.name === e.to_input);
    const fromParent = fromOutObj ? fromOutObj.parent : e.label.split(" ")[0];
    const toParent =
      e.kind === "killed"
        ? fromParent
        : toInObj
        ? toInObj.parent
        : e.label;

    const fromElId = `sq-out-${e.from_insn}-${cssId(fromParent)}`;
    const toElId =
      e.kind === "killed"
        ? `sq-out-${e.to_insn}-${cssId(toParent)}`
        : `sq-in-${e.to_insn}-${cssId(toParent)}`;

    const color =
      e.kind === "killed"
        ? "#ec736b"
        : e.kind === "flag"
        ? "#e0af68"
        : e.kind === "memory"
        ? "#a66ee8"
        : toneColorForName(fromParent, false);

    svgEdges.push({
      from: `out:${e.from_insn}:${fromParent}`,
      to: `${e.kind === "killed" ? "out" : "in"}:${e.to_insn}:${toParent}`,
      fromElId,
      toElId,
      color,
      dashed: e.kind === "flag" || e.kind === "killed",
      eliminated: e.kind === "killed",
      cross: e.kind !== "killed",
      wireLabel: e.kind !== "killed" ? e.label : "",
      fromInsnIdx: e.from_insn,
      toInsnIdx: e.to_insn,
      kind: e.kind,
    });
  }

  function computeRelated(focusKey) {
    if (!focusKey) return null;
    const rel = new Set([focusKey]);
    let changed = true;
    while (changed) {
      changed = false;
      for (const e of svgEdges) {
        if (rel.has(e.from) && !rel.has(e.to)) {
          rel.add(e.to);
          changed = true;
        }
        if (rel.has(e.to) && !rel.has(e.from)) {
          rel.add(e.from);
          changed = true;
        }
      }
      for (const insn of insns) {
        const i = insn.insn_index;
        for (const out of insn.outputs) {
          const outK = `out:${i}:${out.parent}`;
          const inKeys = insn.inputs
            .filter((inp) => out.deps.includes(inp.name))
            .map((inp) => `in:${i}:${inp.parent}`);
          if (rel.has(outK)) {
            for (const ik of inKeys) {
              if (!rel.has(ik)) {
                rel.add(ik);
                changed = true;
              }
            }
          }
          if (inKeys.some((ik) => rel.has(ik)) && !rel.has(outK)) {
            rel.add(outK);
            changed = true;
          }
        }
      }
    }
    return rel;
  }

  function draw(focusKey) {
    const rel = computeRelated(focusKey);
    container.querySelectorAll(".seq-trace").forEach((el) => {
      const k = el.dataset.sk;
      el.classList.toggle("dimmed", Boolean(rel && !rel.has(k)));
      el.classList.toggle("lit", Boolean(focusKey && k === focusKey));
    });
    drawBezierEdges(canvas, svg, svgEdges, rel, true);
    if (statusEl) {
      if (!focusKey) {
        statusEl.innerHTML = `<span class="muted">Hover or click any port to trace cross-instruction flow. Click a header for single-instruction scope.</span>`;
      } else {
        const parts = focusKey.split(":");
        const dir = parts[0] === "out" ? "Modified by" : "Read by";
        const idx = Number(parts[1]);
        const parent = parts.slice(2).join(":");
        const insn = insnByIdx.get(idx);
        const relEdges = svgEdges.filter((e) => e.from === focusKey || e.to === focusKey);
        const summary = relEdges.length
          ? relEdges
              .map((e) =>
                e.kind === "killed"
                  ? `I${e.fromInsnIdx} overwritten by I${e.toInsnIdx}`
                  : `I${e.fromInsnIdx} → I${e.toInsnIdx} (${e.label})`
              )
              .join(" · ")
          : "External input or sequence exit";
        statusEl.innerHTML = `<strong class="mono">${esc(parent)}</strong> (${dir} I${idx} <code class="mono">${esc(insn?.disassembly || "")}</code>) — ${esc(summary)}`;
      }
    }
  }

  container.querySelectorAll(".seq-trace").forEach((el) => {
    const k = el.dataset.sk;
    el.addEventListener("mouseenter", () => draw(k));
    el.addEventListener("mouseleave", () => draw(pinnedKey));
    el.addEventListener("click", (ev) => {
      ev.stopPropagation();
      pinnedKey = pinnedKey === k ? null : k;
      draw(pinnedKey);
    });
  });

  container.querySelectorAll(".seq-col-header").forEach((hdr) => {
    hdr.addEventListener("click", () => {
      onSelectInsn?.(Number(hdr.dataset.drillIdx));
    });
  });

  const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => draw(pinnedKey)) : null;
  if (ro && canvas) ro.observe(canvas);
  requestAnimationFrame(() => draw(pinnedKey));
  return () => {
    ro?.disconnect();
    pz.destroy();
  };
}

// ── 3. Single-Instruction 1:1 RTL DAG Renderer ───────────────────────────

export function renderRtlDagSvg(container, rtlNodes) {
  const activeNodes = (rtlNodes || []).filter((n) => n.status !== "unused");
  if (!activeNodes.length) {
    container.innerHTML = `<div class="flow-empty">No remaining RTL nodes in this stage.</div>`;
    return () => {};
  }

  const defLayer = new Map();
  const cols = [];

  for (const n of activeNodes) {
    let layer = 0;
    for (const s of n.srcs || []) {
      const srcL = defLayer.get(s);
      if (srcL !== undefined) layer = Math.max(layer, srcL + 1);
    }
    if (n.kind === "control") {
      layer = Math.max(layer, cols.length);
    }
    if (n.dst) defLayer.set(n.dst, layer);
    while (cols.length <= layer) cols.push([]);
    cols[layer].push(n);
  }

  const kindColor = {
    source: "#7aa2f7",
    const: "#6e7787",
    alu: "#67b7d1",
    cmp: "#a66ee8",
    select: "#a66ee8",
    mem: "#c68fd9",
    write_reg: "#5fc495",
    write_flag: "#e0af68",
    guard: "#ec736b",
    choice: "#e0af68",
    opaque: "#ec736b",
    commit: "#ec736b",
    control: "#5fc495",
  };

  const nodeById = new Map(activeNodes.map((n) => [String(n.id), n]));
  const opCount = activeNodes.filter((n) => n.kind !== "control").length;

  container.innerHTML = `
    <div class="flow-shell">
      <div class="canvas-strip">
        <span class="muted">${opCount} RTL ops across ${cols.length} layer${cols.length === 1 ? "" : "s"}</span>
        <div class="canvas-strip-right">
          ${zoomControlsHtml("rtl", true)}
        </div>
      </div>

      <div class="pz-viewport pz-viewport-rtl" id="rtl-viewport">
        <div class="pz-stage" id="rtl-stage">
          <div class="rtl-dag-canvas" id="rtl-dag-canvas">
            <svg class="flow-svg" id="rtl-dag-svg" aria-hidden="true"></svg>
            ${cols
              .map(
                (colNodes, ci) => `
              <div class="rtl-dag-col">
                <div class="rtl-dag-col-hdr">L${ci}</div>
                ${colNodes
                  .map((n) => {
                    const col = kindColor[n.kind] || "#7aa2f7";
                    const kbShort = formatUsefulKnownBits(n.known_pattern, 16);
                    return `
                  <div class="rtl-dag-node" id="rtl-n-${n.id}" data-rtl-id="${n.id}" style="--node-accent:${col}" title="${esc(n.rtl_line)}">
                    <div class="rtl-dag-head">
                      <span class="mono" style="font-weight:600">${esc(n.dst || n.kind)}</span>
                      ${n.bits ? `<span class="rtl-bits">i${n.bits}</span>` : ""}
                    </div>
                    <div class="rtl-dag-label mono">${esc(n.label)}</div>
                    ${kbShort ? `<div class="rtl-dag-kb mono" title="Known bits: ${esc(n.known_pattern)}">${esc(kbShort)}</div>` : ""}
                  </div>`;
                  })
                  .join("")}
              </div>`
              )
              .join("")}
          </div>
        </div>
        <div class="pz-hint mono">Wheel zoom · Drag pan · Dbl-click fit</div>
      </div>

      <div class="rtl-inspector-bar" id="rtl-node-inspector">
        <span class="muted">Hover or click any RTL node to inspect its IR line, known bits, and demanded bits.</span>
      </div>
    </div>
  `;

  const canvas = container.querySelector("#rtl-dag-canvas");
  const svg = container.querySelector("#rtl-dag-svg");
  const insp = container.querySelector("#rtl-node-inspector");

  const pz = attachPanZoom(
    container.querySelector("#rtl-viewport"),
    container.querySelector("#rtl-stage"),
    {
      inBtn: container.querySelector("#rtl-zoom-in"),
      outBtn: container.querySelector("#rtl-zoom-out"),
      pctEl: container.querySelector("#rtl-zoom-reset"),
      fitBtn: container.querySelector("#rtl-zoom-fit"),
      expandBtn: container.querySelector("#rtl-zoom-expand"),
    },
    { autoFit: true }
  );

  const defNodeId = new Map();
  for (const n of activeNodes) {
    if (n.dst) defNodeId.set(n.dst, n.id);
  }
  const edges = [];
  for (const n of activeNodes) {
    for (const s of n.srcs || []) {
      const fromId = defNodeId.get(s);
      if (fromId !== undefined) {
        edges.push({
          from: String(fromId),
          to: String(n.id),
          fromElId: `rtl-n-${fromId}`,
          toElId: `rtl-n-${n.id}`,
          color: kindColor[n.kind] || "#7aa2f7",
          dashed: n.kind === "guard" || n.kind === "write_flag",
          eliminated: false,
        });
      }
    }
  }

  let focusId = null;
  function updateInspector(fid) {
    if (!insp) return;
    if (!fid) {
      insp.innerHTML = `<span class="muted">Hover or click any RTL node to inspect its IR line, known bits, and demanded bits.</span>`;
      return;
    }
    const n = nodeById.get(fid);
    if (!n) return;
    insp.innerHTML = `
      <span class="mono" style="color:var(--text-primary)">${esc(n.rtl_line || n.label)}</span>
      <span class="mono muted">
        ${n.bits ? `i${n.bits}` : "effect"}
        ${n.known_pattern ? ` · known <span style="color:var(--arch-teal)">${esc(n.known_pattern)}</span>` : ""}
        ${n.demanded_pattern ? ` · demanded <span style="color:var(--arch-amber)">${esc(n.demanded_pattern)}</span>` : ""}
      </span>
    `;
  }

  function draw(fid) {
    let rel = null;
    if (fid !== null) {
      rel = new Set([fid]);
      for (const e of edges) {
        if (e.from === fid) rel.add(e.to);
        if (e.to === fid) rel.add(e.from);
      }
    }
    container.querySelectorAll(".rtl-dag-node").forEach((el) => {
      const id = el.dataset.rtlId;
      el.classList.toggle("dimmed", Boolean(rel && !rel.has(id)));
      el.classList.toggle("lit", Boolean(fid && id === fid));
    });
    drawBezierEdges(canvas, svg, edges, rel, false);
    updateInspector(fid);
  }

  container.querySelectorAll(".rtl-dag-node").forEach((el) => {
    const id = el.dataset.rtlId;
    el.addEventListener("mouseenter", () => draw(id));
    el.addEventListener("mouseleave", () => draw(focusId));
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      focusId = focusId === id ? null : id;
      draw(focusId);
    });
  });

  const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => draw(focusId)) : null;
  if (ro && canvas) ro.observe(canvas);
  requestAnimationFrame(() => draw(focusId));
  return () => {
    ro?.disconnect();
    pz.destroy();
  };
}

// ── 4. Unified Whole-Sequence 1:1 RTL Dataflow DAG (Multi-Insn + CFG) ────

export function renderSequenceRtlDagSvg(container, stage, opts = {}) {
  const { selectedInsnIdx = 0, activeStepInsnIdx = null, onFocusInsn, onDrillSingle } = opts;
  const insns = stage?.instructions || [];
  const seqEdges = stage?.edges || [];
  const cfgEdges = stage?.cfg_edges || [];

  if (!insns.length) {
    container.innerHTML = `<div class="flow-empty">No lifted instructions in this stage.</div>`;
    return () => {};
  }

  const kindColor = {
    source: "#7aa2f7",
    const: "#6e7787",
    alu: "#67b7d1",
    cmp: "#a66ee8",
    select: "#a66ee8",
    mem: "#c68fd9",
    write_reg: "#5fc495",
    write_flag: "#e0af68",
    guard: "#ec736b",
    choice: "#e0af68",
    opaque: "#ec736b",
    commit: "#ec736b",
    control: "#5fc495",
  };

  // Group instructions by basic block and compute CFG levels
  const blockInsns = new Map();
  for (const ins of insns) {
    if (!blockInsns.has(ins.block_id)) blockInsns.set(ins.block_id, []);
    blockInsns.get(ins.block_id).push(ins);
  }
  const blockIds = [...blockInsns.keys()];
  const multiBlock = blockIds.length > 1;

  const succs = new Map();
  const preds = new Map();
  for (const ce of cfgEdges) {
    if (ce.to_block === null || ce.to_block === undefined) continue;
    if (!blockInsns.has(ce.from_block) || !blockInsns.has(ce.to_block)) continue;
    if (ce.from_block === ce.to_block) continue;
    if (!succs.has(ce.from_block)) succs.set(ce.from_block, []);
    if (!succs.get(ce.from_block).includes(ce.to_block)) succs.get(ce.from_block).push(ce.to_block);
    if (!preds.has(ce.to_block)) preds.set(ce.to_block, []);
    if (!preds.get(ce.to_block).includes(ce.from_block)) preds.get(ce.to_block).push(ce.from_block);
  }

  const blockLevel = new Map();
  const roots = blockIds
    .filter((b) => !(preds.get(b) || []).length)
    .sort((a, b) => blockInsns.get(a)[0].insn_index - blockInsns.get(b)[0].insn_index);
  const queue = roots.length ? [...roots] : [blockIds[0]];
  queue.forEach((b) => blockLevel.set(b, 0));
  while (queue.length) {
    const cur = queue.shift();
    const lv = blockLevel.get(cur) || 0;
    const nexts = (succs.get(cur) || []).slice().sort(
      (a, b) => blockInsns.get(a)[0].insn_index - blockInsns.get(b)[0].insn_index
    );
    for (const nb of nexts) {
      if (!blockLevel.has(nb)) {
        blockLevel.set(nb, lv + 1);
        queue.push(nb);
      }
    }
  }
  for (const b of blockIds) {
    if (!blockLevel.has(b)) blockLevel.set(b, 0);
  }

  const levels = [];
  for (const b of blockIds) {
    const lv = blockLevel.get(b) || 0;
    while (levels.length <= lv) levels.push([]);
    levels[lv].push(b);
  }
  levels.forEach((arr) =>
    arr.sort((a, b) => blockInsns.get(a)[0].insn_index - blockInsns.get(b)[0].insn_index)
  );

  // Build per-instruction topological RTL layers (omitting redundant fall-through & dead unused pure nodes)
  const visibleNodesByInsn = new Map();
  const globalNodeInfo = new Map();

  for (const ins of insns) {
    const rawNodes = ins.rtl_nodes || [];
    const vis = ins.fully_eliminated
      ? []
      : rawNodes.filter(
          (n) =>
            n.status !== "unused" &&
            !(n.kind === "control" && n.label === "fall-through" && (n.srcs || []).length === 0)
        );
    const defLayer = new Map();
    const cols = [];
    for (const n of vis) {
      let layer = 0;
      for (const s of n.srcs || []) {
        const sl = defLayer.get(s);
        if (sl !== undefined) layer = Math.max(layer, sl + 1);
      }
      if (n.kind === "control") layer = Math.max(layer, cols.length);
      if (n.dst) defLayer.set(n.dst, layer);
      while (cols.length <= layer) cols.push([]);
      cols[layer].push(n);
      const gid = `i${ins.insn_index}_n${n.id}`;
      globalNodeInfo.set(gid, { insn: ins, node: n });
    }
    visibleNodesByInsn.set(ins.insn_index, { nodes: vis, cols });
  }

  const jumpBtns = insns
    .map(
      (ins) => `
    <button type="button" class="focus-link ${ins.insn_index === selectedInsnIdx ? "active" : ""}" data-srtl-focus="${ins.insn_index}" title="Focus camera on I${ins.insn_index}">
      <span class="muted">I${ins.insn_index}</span> ${esc(ins.disassembly)}
    </button>`
    )
    .join("");

  container.innerHTML = `
    <div class="flow-shell">
      <div class="canvas-strip">
        <div class="canvas-strip-left" aria-label="Jump camera to instruction">
          <button type="button" class="focus-link" id="srtl-fit-chip">All</button>
          ${jumpBtns}
        </div>
        <div class="canvas-strip-right">
          <div class="flow-legend">
            <span><i class="leg-line leg-data"></i>SSA / Reg</span>
            <span><i class="leg-line leg-flag"></i>Flag</span>
            ${multiBlock ? `<span><i class="leg-line leg-cfg"></i>CFG</span>` : ""}
          </div>
          ${zoomControlsHtml("srtl", true)}
        </div>
      </div>

      <div class="pz-viewport pz-viewport-rtl" id="srtl-viewport">
        <div class="pz-stage" id="srtl-stage">
          <div class="srtl-canvas" id="srtl-canvas">
            <svg class="flow-svg" id="srtl-svg" aria-hidden="true"></svg>
            ${levels
              .map(
                (lvBlocks) => `
              <div class="srtl-level">
                ${lvBlocks
                  .map((bid) => {
                    const bInsns = blockInsns.get(bid);
                    const startAddr = bInsns[0]?.address || "";
                    return `
                  <div class="srtl-block ${multiBlock ? "" : "srtl-block-single"}" id="srtl-bb-${bid}">
                    ${
                      multiBlock
                        ? `<div class="srtl-block-head mono">
                            <span><strong style="color:var(--arch-accent)">BB#${bid}</strong> · ${esc(startAddr)}</span>
                            <span>${bInsns.length} insn${bInsns.length === 1 ? "" : "s"}</span>
                          </div>`
                        : ""
                    }
                    <div class="srtl-block-row">
                      ${bInsns
                        .map((ins) => {
                          const idx = ins.insn_index;
                          const { nodes, cols } = visibleNodesByInsn.get(idx);
                          const isPc = activeStepInsnIdx === idx;
                          const isSel = selectedInsnIdx === idx;
                          return `
                        <div class="srtl-insn-frame ${isPc ? "is-pc" : ""} ${isSel && !isPc ? "is-selected" : ""} ${ins.fully_eliminated ? "is-eliminated" : ""}" id="srtl-frame-${idx}" data-frame-idx="${idx}">
                          <div class="srtl-insn-head" data-frame-focus="${idx}" title="Click to focus camera · Double-click for single-instruction view">
                            <span class="srtl-insn-disasm mono"><span class="muted">I${idx}</span> ${esc(ins.disassembly)}</span>
                            <span class="srtl-insn-meta mono">
                              ${isPc ? `<span style="color:var(--arch-green)">●</span>` : ""}
                              <span>${ins.fully_eliminated ? "dead" : `${ins.raw_node_count} ops`}</span>
                            </span>
                          </div>
                          ${
                            ins.fully_eliminated
                              ? `<div class="srtl-elim-note mono">folded / dead</div>`
                              : nodes.length === 0
                              ? `<div class="srtl-elim-note mono" style="color:var(--arch-ink4)">fall-through</div>`
                              : `<div class="srtl-layers">
                                  ${cols
                                    .map(
                                      (colNodes) => `
                                    <div class="rtl-dag-col">
                                      ${colNodes
                                        .map((n) => {
                                          const gid = `i${idx}_n${n.id}`;
                                          const col = kindColor[n.kind] || "#7aa2f7";
                                          const kbShort = formatUsefulKnownBits(n.known_pattern, 14);
                                          return `
                                        <div class="rtl-dag-node srtl-node" id="srtl-nd-${gid}" data-gid="${gid}" style="--node-accent:${col}" title="${esc(`I${idx} (${ins.disassembly}): ${n.rtl_line}`)}">
                                          <div class="rtl-dag-head">
                                            <span class="mono" style="font-weight:600">${esc(n.dst || n.kind)}</span>
                                            ${n.bits ? `<span class="rtl-bits">i${n.bits}</span>` : ""}
                                          </div>
                                          <div class="rtl-dag-label mono">${esc(n.label)}</div>
                                          ${kbShort ? `<div class="rtl-dag-kb mono">${esc(kbShort)}</div>` : ""}
                                        </div>`;
                                        })
                                        .join("")}
                                    </div>`
                                    )
                                    .join("")}
                                </div>`
                          }
                        </div>`;
                        })
                        .join("")}
                    </div>
                  </div>`;
                  })
                  .join("")}
              </div>`
              )
              .join("")}
          </div>
        </div>
        <div class="pz-hint mono">Wheel zoom · Drag pan · Click node to pin trace</div>
      </div>

      <div class="rtl-inspector-bar" id="srtl-node-inspector">
        <span class="muted">Hover or click any RTL node to trace its upstream and downstream causal cone across instructions.</span>
      </div>
    </div>
  `;

  const canvas = container.querySelector("#srtl-canvas");
  const svg = container.querySelector("#srtl-svg");
  const insp = container.querySelector("#srtl-node-inspector");

  const pz = attachPanZoom(
    container.querySelector("#srtl-viewport"),
    container.querySelector("#srtl-stage"),
    {
      inBtn: container.querySelector("#srtl-zoom-in"),
      outBtn: container.querySelector("#srtl-zoom-out"),
      pctEl: container.querySelector("#srtl-zoom-reset"),
      fitBtn: container.querySelector("#srtl-zoom-fit"),
      expandBtn: container.querySelector("#srtl-zoom-expand"),
    },
    { autoFit: true, minScale: 0.08 }
  );

  // 1) Intra-instruction SSA edges
  const edges = [];
  for (const ins of insns) {
    const idx = ins.insn_index;
    const { nodes } = visibleNodesByInsn.get(idx);
    const defNodeId = new Map();
    for (const n of nodes) {
      if (n.dst) defNodeId.set(n.dst, n.id);
    }
    for (const n of nodes) {
      const toGid = `i${idx}_n${n.id}`;
      for (const s of n.srcs || []) {
        const fromId = defNodeId.get(s);
        if (fromId !== undefined) {
          const fromGid = `i${idx}_n${fromId}`;
          edges.push({
            from: fromGid,
            to: toGid,
            fromElId: `srtl-nd-${fromGid}`,
            toElId: `srtl-nd-${toGid}`,
            color: kindColor[n.kind] || "#7aa2f7",
            dashed: n.kind === "guard" || n.kind === "write_flag",
            eliminated: false,
            cross: false,
          });
        }
      }
    }
  }

  // 2) Cross-instruction architectural handoff edges
  for (const e of seqEdges) {
    if (e.kind === "killed") continue;
    const fromPack = visibleNodesByInsn.get(e.from_insn);
    const toPack = visibleNodesByInsn.get(e.to_insn);
    if (!fromPack || !toPack) continue;

    const targetParent = e.kind === "memory" ? "MEMORY" : e.label;
    const fromNodes = fromPack.nodes.filter(
      (n) => n.arch_parent === targetParent && (n.arch_access === "write" || n.arch_access === "rw")
    );
    const toNodes = toPack.nodes.filter(
      (n) => n.arch_parent === targetParent && (n.arch_access === "read" || n.arch_access === "rw")
    );
    const writer = fromNodes[fromNodes.length - 1];
    if (!writer || !toNodes.length) continue;

    const color =
      e.kind === "flag"
        ? "#e0af68"
        : e.kind === "memory"
        ? "#a66ee8"
        : toneColorForName(targetParent, false);
    const fromGid = `i${e.from_insn}_n${writer.id}`;
    for (const reader of toNodes) {
      const toGid = `i${e.to_insn}_n${reader.id}`;
      edges.push({
        from: fromGid,
        to: toGid,
        fromElId: `srtl-nd-${fromGid}`,
        toElId: `srtl-nd-${toGid}`,
        color,
        dashed: e.kind === "flag",
        eliminated: false,
        cross: true,
        wireLabel: e.label,
      });
    }
  }

  // 3) CFG control-flow edges between Basic Blocks
  const cfgDrawEdges = [];
  if (multiBlock) {
    for (const ce of cfgEdges) {
      if (ce.to_block === null || ce.to_block === undefined) continue;
      if (!blockInsns.has(ce.from_block) || !blockInsns.has(ce.to_block)) continue;
      const fromList = blockInsns.get(ce.from_block);
      const lastInsn = fromList[fromList.length - 1];
      const lastPack = visibleNodesByInsn.get(lastInsn.insn_index);
      const ctrlNode = lastPack?.nodes.find((n) => n.kind === "control");
      const fromElId = ctrlNode
        ? `srtl-nd-i${lastInsn.insn_index}_n${ctrlNode.id}`
        : `srtl-frame-${lastInsn.insn_index}`;
      const fromGid = ctrlNode ? `i${lastInsn.insn_index}_n${ctrlNode.id}` : `bb:${ce.from_block}`;
      cfgDrawEdges.push({
        from: fromGid,
        to: `bb:${ce.to_block}`,
        fromElId,
        toElId: `srtl-bb-${ce.to_block}`,
        color: ce.kind === "taken" || ce.kind === "jump" ? "#5fc495" : "#7aa2f7",
        dashed: true,
        cfg: true,
        wireLabel: ce.kind,
      });
    }
  }

  function computeCausalCone(startGid) {
    if (!startGid) return null;
    const rel = new Set([startGid]);
    const upQ = [startGid];
    while (upQ.length) {
      const cur = upQ.shift();
      for (const e of edges) {
        if (e.to === cur && !rel.has(e.from)) {
          rel.add(e.from);
          upQ.push(e.from);
        }
      }
    }
    const downQ = [startGid];
    while (downQ.length) {
      const cur = downQ.shift();
      for (const e of edges) {
        if (e.from === cur && !rel.has(e.to)) {
          rel.add(e.to);
          downQ.push(e.to);
        }
      }
    }
    return rel;
  }

  let focusGid = null;
  function updateInspector(gid) {
    if (!insp) return;
    if (!gid) {
      insp.innerHTML = `<span class="muted">Hover or click any RTL node to trace its upstream and downstream causal cone across instructions.</span>`;
      return;
    }
    const info = globalNodeInfo.get(gid);
    if (!info) return;
    const { insn, node } = info;
    insp.innerHTML = `
      <span class="mono">
        <span style="color:var(--arch-accent)">I${insn.insn_index} ${esc(insn.disassembly)}</span>
        <span class="muted"> · </span>
        <span style="color:var(--text-primary)">${esc(node.rtl_line || node.label)}</span>
      </span>
      <span class="mono muted">
        ${node.bits ? `i${node.bits}` : "effect"}
        ${node.known_pattern ? ` · known <span style="color:var(--arch-teal)">${esc(node.known_pattern)}</span>` : ""}
        ${node.demanded_pattern ? ` · demanded <span style="color:var(--arch-amber)">${esc(node.demanded_pattern)}</span>` : ""}
      </span>
    `;
  }

  function draw(gid) {
    const rel = computeCausalCone(gid);
    container.querySelectorAll(".srtl-node").forEach((el) => {
      const id = el.dataset.gid;
      el.classList.toggle("dimmed", Boolean(rel && !rel.has(id)));
      el.classList.toggle("lit", Boolean(gid && id === gid));
    });
    drawBezierEdges(canvas, svg, [...edges, ...cfgDrawEdges], rel, false);
    updateInspector(gid);
  }

  container.querySelectorAll(".srtl-node").forEach((el) => {
    const gid = el.dataset.gid;
    el.addEventListener("mouseenter", () => draw(gid));
    el.addEventListener("mouseleave", () => draw(focusGid));
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      focusGid = focusGid === gid ? null : gid;
      draw(focusGid);
    });
  });

  container.querySelector("#srtl-fit-chip")?.addEventListener("click", () => pz.fit());

  const focusFrame = (idx) => {
    const frameEl = container.querySelector(`#srtl-frame-${idx}`);
    if (frameEl) pz.focusElement(frameEl);
    container.querySelectorAll("[data-srtl-focus]").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.srtlFocus) === idx);
    });
    container.querySelectorAll(".srtl-insn-frame").forEach((f) => {
      f.classList.toggle(
        "is-selected",
        Number(f.dataset.frameIdx) === idx && !f.classList.contains("is-pc")
      );
    });
    onFocusInsn?.(idx);
  };

  container.querySelectorAll("[data-srtl-focus]").forEach((btn) => {
    btn.addEventListener("click", () => focusFrame(Number(btn.dataset.srtlFocus)));
  });

  container.querySelectorAll("[data-frame-focus]").forEach((hdr) => {
    const idx = Number(hdr.dataset.frameFocus);
    hdr.addEventListener("click", () => focusFrame(idx));
    hdr.addEventListener("dblclick", () => onDrillSingle?.(idx));
  });

  const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => draw(focusGid)) : null;
  if (ro && canvas) ro.observe(canvas);
  requestAnimationFrame(() => draw(focusGid));
  return () => {
    ro?.disconnect();
    pz.destroy();
  };
}

// ── Shared Scale-Invariant High-Contrast SVG Bezier Helper ───────────────

function drawBezierEdges(canvas, svg, edges, relatedSet, arcSkip = false) {
  if (!canvas || !svg) return;
  const cRect = canvas.getBoundingClientRect();
  const w = Math.max(1, canvas.offsetWidth, canvas.scrollWidth);
  const h = Math.max(1, canvas.offsetHeight, canvas.scrollHeight);
  const scaleX = cRect.width > 0 ? cRect.width / canvas.offsetWidth : 1;
  const scaleY = cRect.height > 0 ? cRect.height / canvas.offsetHeight : 1;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);

  const parts = [];
  for (const e of edges) {
    const fromEl = document.getElementById(e.fromElId);
    const toEl = document.getElementById(e.toElId);
    if (!fromEl || !toEl) continue;

    const r1 = fromEl.getBoundingClientRect();
    const r2 = toEl.getBoundingClientRect();
    const x1 = (r1.right - cRect.left) / scaleX;
    const y1 = (r1.top + r1.height / 2 - cRect.top) / scaleY;
    const x2 = (r2.left - cRect.left) / scaleX;
    const y2 = e.cfg
      ? (r2.top + 16 * scaleY - cRect.top) / scaleY
      : (r2.top + r2.height / 2 - cRect.top) / scaleY;

    const isActive = relatedSet
      ? e.cfg
        ? relatedSet.has(e.from)
        : relatedSet.has(e.from) && relatedSet.has(e.to)
      : false;
    const baseOpacity = e.cross ? 0.85 : e.cfg ? 0.72 : e.eliminated ? 0.42 : 0.56;
    const opacity = relatedSet ? (isActive ? 1.0 : 0.07) : baseOpacity;
    const baseSw = e.cross ? 2.1 : e.cfg ? 1.7 : 1.45;
    const sw = isActive ? baseSw + 0.8 : baseSw;
    const dash = e.cfg
      ? 'stroke-dasharray="3 4"'
      : e.dashed
      ? 'stroke-dasharray="4 4"'
      : "";

    let d;
    let midX = (x1 + x2) / 2;
    let midY = (y1 + y2) / 2;
    if ((arcSkip || e.cross) && Math.abs(x2 - x1) > 260) {
      const bow = e.eliminated ? -28 : e.cross ? -24 : 24;
      const ctrlY = Math.min(y1, y2) + bow;
      d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${midX.toFixed(1)} ${ctrlY.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;
      midY = 0.25 * y1 + 0.5 * ctrlY + 0.25 * y2;
    } else {
      const dx = Math.max(26, Math.abs(x2 - x1) * 0.46);
      d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1 + dx).toFixed(1)} ${y1.toFixed(1)}, ${(x2 - dx).toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;
    }

    parts.push(
      `<path d="${d}" fill="none" stroke="${e.color}" stroke-width="${sw}" stroke-opacity="${opacity}" ${dash} />`
    );
    parts.push(
      `<circle cx="${x2.toFixed(1)}" cy="${y2.toFixed(1)}" r="${isActive ? 3.2 : e.cross ? 2.8 : 2.2}" fill="${e.color}" fill-opacity="${opacity}" />`
    );
    if (e.wireLabel && ((e.cross && (!relatedSet || isActive)) || (e.cfg && (!relatedSet || isActive)))) {
      parts.push(
        `<text x="${midX.toFixed(1)}" y="${(midY - 5).toFixed(1)}" text-anchor="middle" fill="${e.color}" fill-opacity="${Math.min(1, opacity + 0.15)}" class="srtl-wire-label">${esc(e.wireLabel)}</text>`
      );
    }
  }
  svg.innerHTML = parts.join("");
}

function cssId(raw) {
  return String(raw).replace(/[^a-zA-Z0-9_-]/g, "_");
}

function splitKey(k) {
  const idx = k.indexOf(":");
  return idx === -1 ? [k, ""] : [k.slice(0, idx), k.slice(idx + 1)];
}
