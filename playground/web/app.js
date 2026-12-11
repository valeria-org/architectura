import { PRESETS } from "./presets.js";
import { esc } from "./graph-svg.js";
import {
  renderStoryboardView,
  renderFlowGraphView,
  renderSpecMatrixView,
  renderMicroarchView,
} from "./views.js";
import { renderInitEditor, renderStepperPanel } from "./sandbox-ui.js";

const els = {
  wasmStatus: document.getElementById("wasm-status"),
  wasmStatusText: document.querySelector("#wasm-status .wasm-status-text"),
  shareBtn: document.getElementById("share-btn"),
  archSelect: document.getElementById("arch-select"),
  baseInput: document.getElementById("base-input"),
  presetSelect: document.getElementById("preset-select"),
  presetDesc: document.getElementById("preset-desc"),
  hexInput: document.getElementById("hex-input"),
  byteCounter: document.getElementById("byte-counter"),
  stateCountBadge: document.getElementById("state-count-badge"),
  targetModeBadge: document.getElementById("target-mode-badge"),
  analyzeBtn: document.getElementById("analyze-btn"),
  clearBtn: document.getElementById("clear-btn"),
  errorBanner: document.getElementById("error-banner"),
  noteBanner: document.getElementById("note-banner"),
  initEditor: document.getElementById("init-editor"),
  insnCountBadge: document.getElementById("insn-count-badge"),
  instructionList: document.getElementById("instruction-list"),
  stepperPanel: document.getElementById("stepper-panel"),
  pipelineBar: document.getElementById("pipeline-bar"),
  stageButtons: document.getElementById("stage-buttons"),
  stageDescBar: document.getElementById("stage-desc-bar"),
  scopeSeqBtn: document.getElementById("scope-seq-btn"),
  scopeSingleBtn: document.getElementById("scope-single-btn"),
  showRemovedToggle: document.getElementById("show-removed-toggle"),
  exitLivenessSelect: document.getElementById("exit-liveness-select"),
  inspectorEmpty: document.getElementById("inspector-empty"),
  inspectorPanel: document.getElementById("inspector-panel"),
  viewStage: document.getElementById("view-stage"),
  toast: document.getElementById("toast"),
};

// ── State ────────────────────────────────────────────────────────────────
let wasmExports = null;
let currentReport = null;
let selectedInsnIdx = 0;
let activeTab = "storyboard"; // "storyboard" | "flow" | "matrix" | "microarch"
let activeScope = "sequence"; // "sequence" | "single"
let activeStageIdx = 3;
let showRemoved = true;
let activeStepIdx = 0;
let activeStatePresetIdx = 0;
let dockCollapsed = false;
let currentPresetObj = null;
let sandboxState = {
  registers: {},
  memory: [],
  choicePolicy: "zero",
};
let cleanupView = null;
let debounceTimer = null;
let toastTimer = null;

function showToast(msg) {
  if (!els.toast) return;
  els.toast.textContent = msg;
  els.toast.classList.add("visible");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toast.classList.remove("visible"), 1800);
}

function normalizeHex(raw) {
  return String(raw || "")
    .replace(/\/\/.*$/gm, "")
    .replace(/#.*$/gm, "")
    .replace(/;.*$/gm, "")
    .replace(/0x|\\x/gi, "")
    .replace(/[^0-9a-fA-F]/g, "")
    .toLowerCase();
}

// ── Wasm Loader & Bridge ─────────────────────────────────────────────────

async function fetchWasmBytes() {
  const gzResp = await fetch("./architectura_playground.wasm.gz");
  if (gzResp.ok) {
    const rawBuf = await gzResp.arrayBuffer();
    const head = new Uint8Array(rawBuf, 0, Math.min(2, rawBuf.byteLength));
    if (head.length === 2 && head[0] === 0x1f && head[1] === 0x8b) {
      if (typeof DecompressionStream === "undefined") {
        throw new Error("Browser lacks DecompressionStream('gzip') support");
      }
      const stream = new Blob([rawBuf]).stream().pipeThrough(new DecompressionStream("gzip"));
      return await new Response(stream).arrayBuffer();
    }
    return rawBuf;
  }

  const wasmResp = await fetch("./architectura_playground.wasm");
  if (!wasmResp.ok) {
    throw new Error(`HTTP ${wasmResp.status} fetching WebAssembly bundle`);
  }
  return await wasmResp.arrayBuffer();
}

async function initWasm() {
  try {
    setWasmStatus("status-loading", "Loading");
    const buf = await fetchWasmBytes();
    const { instance } = await WebAssembly.instantiate(buf, {});

    wasmExports = instance.exports;
    setWasmStatus("status-ready", "Wasm");
    runAnalysis();
  } catch (err) {
    setWasmStatus("status-error", "Error");
    showError(`Failed to load Architectura Wasm bundle (${err.message}).`);
  }
}

function setWasmStatus(cls, text) {
  els.wasmStatus.className = `wasm-indicator ${cls}`;
  if (els.wasmStatusText) els.wasmStatusText.textContent = text;
}

function callPlaygroundAnalyze(requestObj) {
  const encoder = new TextEncoder();
  const decoder = new TextDecoder();
  const reqBytes = encoder.encode(JSON.stringify(requestObj));
  const { memory, playground_alloc, playground_free, playground_analyze } = wasmExports;

  const reqPtr = playground_alloc(reqBytes.length);
  const outLenPtr = playground_alloc(4);
  try {
    if (reqBytes.length > 0) {
      new Uint8Array(memory.buffer, reqPtr, reqBytes.length).set(reqBytes);
    }
    const outPtr = playground_analyze(reqPtr, reqBytes.length, outLenPtr);
    const outLen = new DataView(memory.buffer).getUint32(outLenPtr, true);
    if (!outPtr) {
      return { ok: false, error: "Wasm returned null output pointer" };
    }
    try {
      const outSlice = new Uint8Array(memory.buffer, outPtr, outLen);
      const jsonText = decoder.decode(outSlice);
      return JSON.parse(jsonText);
    } finally {
      playground_free(outPtr, outLen);
    }
  } finally {
    playground_free(reqPtr, reqBytes.length);
    playground_free(outLenPtr, 4);
  }
}

// ── Tabs ─────────────────────────────────────────────────────────────────

function setRailTab(tabName) {
  document.querySelectorAll(".rail-tab").forEach((btn) => {
    const active = btn.dataset.railTab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  document.getElementById("rail-pane-bytecode")?.classList.toggle("active", tabName === "bytecode");
  document.getElementById("rail-pane-state")?.classList.toggle("active", tabName === "state");
}

function setViewTab(tabName) {
  activeTab = tabName;
  document.querySelectorAll(".view-tab").forEach((t) => {
    const isSelected = t.dataset.tab === activeTab;
    t.classList.toggle("active", isSelected);
    t.setAttribute("aria-selected", String(isSelected));
  });
  updateUrlHash();
  renderInspector();
}

// ── Presets & State Editor ───────────────────────────────────────────────

function populatePresets(arch) {
  const list = PRESETS[arch] || [];
  els.presetSelect.innerHTML = "";
  const customOpt = document.createElement("option");
  customOpt.value = "";
  customOpt.textContent = "Custom bytecode";
  els.presetSelect.appendChild(customOpt);

  list.forEach((preset, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = preset.name;
    els.presetSelect.appendChild(opt);
  });
}

function applyPreset(arch, idx, stateIdx = 0) {
  const list = PRESETS[arch] || [];
  const preset = list[idx];
  if (!preset) return;
  currentPresetObj = preset;
  els.presetSelect.value = String(idx);
  els.baseInput.value = preset.base;
  els.hexInput.value = preset.hex;
  if (preset.defaultExitLiveness) {
    els.exitLivenessSelect.value = preset.defaultExitLiveness;
  }
  if (preset.description) {
    els.presetDesc.textContent = preset.description;
    els.presetDesc.classList.remove("hidden");
  } else {
    els.presetDesc.classList.add("hidden");
  }
  applyStatePreset(stateIdx, false);
  updateByteCounter();
}

function applyStatePreset(spIdx, triggerAnalyze = true) {
  activeStatePresetIdx = spIdx;
  const sp = currentPresetObj?.statePresets?.[spIdx];
  if (sp) {
    sandboxState = {
      registers: { ...(sp.registers || {}) },
      memory: (sp.memory || []).map((m) => ({ ...m })),
      choicePolicy: sandboxState.choicePolicy || "zero",
    };
  } else {
    sandboxState = { registers: {}, memory: [], choicePolicy: "zero" };
  }
  activeStepIdx = 0;
  renderInitStateEditor();
  if (triggerAnalyze) runAnalysis();
}

function renderInitStateEditor() {
  const regCount = Object.keys(sandboxState.registers || {}).filter((k) => k.trim()).length;
  const memCount = (sandboxState.memory || []).length;
  if (els.stateCountBadge) {
    els.stateCountBadge.textContent = String(regCount + memCount);
  }

  renderInitEditor(
    els.initEditor,
    {
      registers: sandboxState.registers,
      memory: sandboxState.memory,
      choicePolicy: sandboxState.choicePolicy,
      statePresets: currentPresetObj?.statePresets || [],
      activeStatePresetIdx,
    },
    {
      onApplyStatePreset: (spIdx) => applyStatePreset(spIdx, true),
      onEditState: (nextState, shouldRun) => {
        activeStatePresetIdx = -1;
        sandboxState = nextState;
        activeStepIdx = 0;
        renderInitStateEditor();
        if (shouldRun) runAnalysis();
      },
    }
  );
}

function updateByteCounter() {
  const stripped = normalizeHex(els.hexInput.value);
  const bytes = Math.floor(stripped.length / 2);
  const rem = stripped.length % 2;
  els.byteCounter.textContent = rem ? `${bytes}B+` : `${bytes} B`;
}

function showError(msg) {
  if (!msg) {
    els.errorBanner.classList.add("hidden");
    els.errorBanner.textContent = "";
    return;
  }
  els.errorBanner.textContent = msg;
  els.errorBanner.classList.remove("hidden");
}

function showNote(msg) {
  if (!msg) {
    els.noteBanner.classList.add("hidden");
    els.noteBanner.textContent = "";
    return;
  }
  els.noteBanner.textContent = msg;
  els.noteBanner.classList.remove("hidden");
}

function updateUrlHash() {
  const params = new URLSearchParams();
  params.set("arch", els.archSelect.value);
  params.set("base", els.baseInput.value.trim());
  params.set("hex", els.hexInput.value.trim());
  params.set("liveness", els.exitLivenessSelect.value);
  params.set("tab", activeTab);
  if (activeStatePresetIdx >= 0) params.set("sp", String(activeStatePresetIdx));
  history.replaceState(null, "", `#${params.toString()}`);
}

function loadFromHash() {
  const rawHash = location.hash.replace(/^#/, "");
  if (!rawHash) return false;
  const params = new URLSearchParams(rawHash);
  const arch = params.get("arch");
  const base = params.get("base");
  const hex = params.get("hex");
  const liveness = params.get("liveness");
  const tab = params.get("tab");
  const spParam = params.get("sp");
  if (!arch || !PRESETS[arch]) return false;

  els.archSelect.value = arch;
  populatePresets(arch);

  // Match back to built-in preset by normalized bytecode so reloads keep scenario presets & initial state!
  const norm = normalizeHex(hex);
  const list = PRESETS[arch] || [];
  const matchedIdx = list.findIndex((p) => normalizeHex(p.hex) === norm);
  if (matchedIdx !== -1) {
    const spIdx = spParam !== null && !Number.isNaN(Number(spParam)) ? Number(spParam) : 0;
    applyPreset(arch, matchedIdx, spIdx);
    if (base !== null) els.baseInput.value = base;
    if (liveness) els.exitLivenessSelect.value = liveness;
  } else {
    currentPresetObj = null;
    els.presetDesc.classList.add("hidden");
    if (base !== null) els.baseInput.value = base;
    if (hex !== null) els.hexInput.value = hex;
    if (liveness) els.exitLivenessSelect.value = liveness;
    renderInitStateEditor();
    updateByteCounter();
  }

  if (tab && ["storyboard", "flow", "matrix", "microarch"].includes(tab)) {
    activeTab = tab;
    document.querySelectorAll(".view-tab").forEach((t) => {
      const isSelected = t.dataset.tab === activeTab;
      t.classList.toggle("active", isSelected);
      t.setAttribute("aria-selected", String(isSelected));
    });
  }
  return true;
}

// ── Main Analysis & Rendering ────────────────────────────────────────────

function runAnalysis() {
  updateByteCounter();
  if (!wasmExports) return;

  const cleanRegs = {};
  for (const [k, v] of Object.entries(sandboxState.registers || {})) {
    if (k.trim()) cleanRegs[k.trim()] = String(v).trim() || "0";
  }

  const livenessRaw = els.exitLivenessSelect.value;
  const assumeFaultUnobserved = livenessRaw === "ignore_flags_no_fault";
  const exitLiveness = assumeFaultUnobserved ? "ignore_flags" : livenessRaw;

  const req = {
    arch: els.archSelect.value,
    base: els.baseInput.value.trim(),
    hex: els.hexInput.value,
    sequence: {
      exit_liveness: exitLiveness,
      assume_fault_unobserved: assumeFaultUnobserved,
    },
    sandbox: {
      registers: cleanRegs,
      memory: sandboxState.memory || [],
      choice_policy: sandboxState.choicePolicy || "zero",
      max_steps: 64,
    },
  };
  updateUrlHash();

  const res = callPlaygroundAnalyze(req);
  if (!res.ok) {
    showError(res.error || "Unknown analysis error");
    showNote(null);
    return;
  }

  showError(null);
  showNote(res.note || null);
  currentReport = res;

  if (selectedInsnIdx >= res.instructions.length) {
    selectedInsnIdx = 0;
  }
  if (res.instructions.length <= 1) {
    activeScope = "single";
  }
  if (res.execution?.steps && activeStepIdx >= res.execution.steps.length) {
    activeStepIdx = 0;
  }

  renderAll();
}

function getActiveStage() {
  const stages = currentReport?.sequence?.stages;
  if (!stages || !stages.length) return null;
  const idx = Math.max(0, Math.min(activeStageIdx, stages.length - 1));
  return stages[idx];
}

function getActiveStep() {
  const steps = currentReport?.execution?.steps;
  if (!steps || !steps.length) return null;
  return steps[Math.max(0, Math.min(activeStepIdx, steps.length - 1))];
}

function formatDisasmSpan(disasm) {
  const s = String(disasm || "").trim();
  const sp = s.search(/\s+/);
  if (sp === -1) return `<span class="disasm-mnem">${esc(s)}</span>`;
  return `<span class="disasm-mnem">${esc(s.slice(0, sp))}</span> <span class="disasm-ops">${esc(s.slice(sp).trim())}</span>`;
}

function shortAddr(addr) {
  return String(addr || "").replace(/^0x/i, "");
}

function renderAll() {
  const r = currentReport;
  if (!r) return;

  const stage = getActiveStage();
  const activeStep = getActiveStep();

  if (els.targetModeBadge) {
    els.targetModeBadge.textContent = `${r.arch} · ${r.mode}`;
  }
  els.insnCountBadge.textContent = String(r.instructions.length);

  els.scopeSeqBtn.classList.toggle("active", activeScope === "sequence");
  els.scopeSingleBtn.classList.toggle("active", activeScope === "single");
  els.scopeSingleBtn.textContent = r.instructions[selectedInsnIdx] ? `I${selectedInsnIdx}` : "Single";
  els.showRemovedToggle.checked = showRemoved;

  renderStepperPanel(
    els.stepperPanel,
    r.execution,
    activeStepIdx,
    {
      statePresets: currentPresetObj?.statePresets || [],
      activeStatePresetIdx,
      collapsed: dockCollapsed,
    },
    {
      onSetStep: (nextStep) => {
        activeStepIdx = nextStep;
        const st = getActiveStep();
        if (st && st.insn_index !== null && st.insn_index !== undefined) {
          selectedInsnIdx = st.insn_index;
        }
        renderAll();
      },
      onApplyStatePreset: (spIdx) => applyStatePreset(spIdx, true),
      onOpenInitEditor: () => setRailTab("state"),
      onToggleCollapse: () => {
        dockCollapsed = !dockCollapsed;
        renderAll();
      },
    }
  );

  renderPipelineBar(r.sequence);

  const pcInsnIdx = activeStep?.insn_index ?? null;
  els.instructionList.innerHTML = r.instructions
    .map((insn, idx) => {
      const isPc = pcInsnIdx === idx;
      const isSelected = idx === selectedInsnIdx;
      const stageGraph = stage?.instructions?.find((g) => g.insn_index === idx);
      const elimCount = stageGraph
        ? stageGraph.outputs.filter((o) => o.status === "eliminated").length
        : 0;
      const isErr = insn.lift_status !== "lifted" && insn.lift_status !== "decoder_branch";
      return `
      <button
        type="button"
        class="disasm-row ${isSelected ? "selected" : ""} ${isPc ? "is-pc" : ""}"
        data-idx="${idx}"
        role="option"
        aria-selected="${isSelected}"
        title="${esc(`${insn.address}: ${insn.disassembly} (${insn.raw_hex || "synthetic"}) — double-click to inspect alone`)}"
      >
        <span class="disasm-idx mono">I${idx}</span>
        <span class="disasm-addr mono">${esc(shortAddr(insn.address))}</span>
        <span class="disasm-text mono">${formatDisasmSpan(insn.disassembly)}</span>
        <span class="disasm-right">
          ${isPc ? `<i class="pc-dot" title="Active execution step"></i>` : ""}
          ${elimCount > 0 ? `<span class="disasm-dead mono" title="${elimCount} dead writes eliminated">-${elimCount}</span>` : ""}
          ${isErr ? `<span class="disasm-err mono">err</span>` : ""}
        </span>
      </button>`;
    })
    .join("");

  els.instructionList.querySelectorAll(".disasm-row").forEach((btn) => {
    btn.addEventListener("click", () => {
      selectedInsnIdx = Number(btn.dataset.idx);
      renderAll();
    });
    btn.addEventListener("dblclick", () => {
      selectedInsnIdx = Number(btn.dataset.idx);
      activeScope = "single";
      renderAll();
    });
  });

  renderInspector();
}

const SHORT_STAGE_LABELS = ["Raw", "Local", "Forward", "DCE"];

function renderPipelineBar(seq) {
  if (!seq || !seq.stages || !seq.stages.length) {
    els.pipelineBar.classList.add("hidden");
    return;
  }
  els.pipelineBar.classList.remove("hidden");

  els.stageButtons.innerHTML = seq.stages
    .map((st, idx) => {
      const active = idx === activeStageIdx;
      const arrow = idx > 0 ? `<span class="pipeline-arrow" aria-hidden="true">›</span>` : "";
      const shortName = SHORT_STAGE_LABELS[idx] || st.label;
      return `${arrow}<button type="button" class="stage-btn ${active ? "active" : ""}" data-stage-idx="${idx}" role="tab" aria-selected="${active}" title="${esc(`${st.label}: ${st.description}`)}">
        <span>${esc(shortName)}</span>
        <span class="stage-stat mono">${st.stats.total_nodes}</span>
      </button>`;
    })
    .join("");

  els.stageButtons.querySelectorAll(".stage-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeStageIdx = Number(btn.dataset.stageIdx);
      renderAll();
    });
  });

  const activeStage = getActiveStage();
  if (activeStage) {
    const st = activeStage.stats;
    const parts = [];
    if (st.reduction_pct > 0) {
      parts.push(`<span class="metric-green">-${st.reduction_pct}%</span>`);
    }
    if (st.flag_writes_eliminated > 0) {
      parts.push(`<span class="metric-red">-${st.flag_writes_eliminated} flags</span>`);
    }
    if (st.register_writes_eliminated > 0) {
      parts.push(`<span class="metric-red">-${st.register_writes_eliminated} regs</span>`);
    }
    if (activeStage.note) {
      parts.push(`<span class="metric-amber" title="${esc(activeStage.note)}">note</span>`);
    }
    els.stageDescBar.innerHTML = parts.join("");
  }
}

function renderInspector() {
  const r = currentReport;
  if (!r || !r.instructions.length) {
    els.inspectorEmpty.classList.remove("hidden");
    els.inspectorPanel.classList.add("hidden");
    return;
  }

  els.inspectorEmpty.classList.add("hidden");
  els.inspectorPanel.classList.remove("hidden");

  const stage = getActiveStage();
  const activeStep = getActiveStep();
  const insnReport = r.instructions[selectedInsnIdx] || r.instructions[0];
  const selectedInsnGraph =
    stage?.instructions?.find((g) => g.insn_index === insnReport.index) ||
    stage?.instructions?.[selectedInsnIdx] ||
    null;

  if (cleanupView) {
    cleanupView();
    cleanupView = null;
  }

  const ctx = {
    report: r,
    scope: activeScope,
    stage,
    insnReport,
    selectedInsnIdx,
    selectedInsnGraph,
    showRemoved,
    activeStep,
    onSelectInsn: (idx) => {
      selectedInsnIdx = idx;
      activeScope = "single";
      renderAll();
    },
    onPickMicroInsn: (idx) => {
      selectedInsnIdx = idx;
      renderAll();
    },
    onSyncSelectedInsn: (idx) => {
      selectedInsnIdx = idx;
      els.scopeSingleBtn.textContent = r.instructions[idx] ? `I${idx}` : "Single";
      els.instructionList.querySelectorAll(".disasm-row").forEach((row) => {
        const match = Number(row.dataset.idx) === idx;
        row.classList.toggle("selected", match);
        row.setAttribute("aria-selected", String(match));
      });
    },
  };

  if (activeTab === "storyboard") {
    renderStoryboardView(els.viewStage, ctx);
  } else if (activeTab === "flow") {
    cleanupView = renderFlowGraphView(els.viewStage, ctx);
  } else if (activeTab === "matrix") {
    renderSpecMatrixView(els.viewStage, ctx);
  } else {
    cleanupView = renderMicroarchView(els.viewStage, ctx);
  }
}

// ── Event Wiring ─────────────────────────────────────────────────────────

els.archSelect.addEventListener("change", () => {
  const arch = els.archSelect.value;
  populatePresets(arch);
  applyPreset(arch, 0);
  selectedInsnIdx = 0;
  activeScope = "sequence";
  runAnalysis();
});

els.presetSelect.addEventListener("change", () => {
  if (els.presetSelect.value === "") {
    currentPresetObj = null;
    els.presetDesc.classList.add("hidden");
    renderInitStateEditor();
    return;
  }
  applyPreset(els.archSelect.value, Number(els.presetSelect.value));
  selectedInsnIdx = 0;
  activeScope = "sequence";
  runAnalysis();
});

els.hexInput.addEventListener("input", () => {
  els.presetSelect.value = "";
  currentPresetObj = null;
  els.presetDesc.classList.add("hidden");
  updateByteCounter();
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(runAnalysis, 220);
});

els.baseInput.addEventListener("input", () => {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(runAnalysis, 220);
});

els.hexInput.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    runAnalysis();
  }
});

els.analyzeBtn.addEventListener("click", runAnalysis);

els.clearBtn.addEventListener("click", () => {
  els.presetSelect.value = "";
  currentPresetObj = null;
  els.presetDesc.classList.add("hidden");
  els.hexInput.value = "";
  updateByteCounter();
  showError(null);
  showNote(null);
});

els.scopeSeqBtn.addEventListener("click", () => {
  activeScope = "sequence";
  renderAll();
});

els.scopeSingleBtn.addEventListener("click", () => {
  activeScope = "single";
  renderAll();
});

els.showRemovedToggle.addEventListener("change", () => {
  showRemoved = els.showRemovedToggle.checked;
  renderAll();
});

els.exitLivenessSelect.addEventListener("change", () => {
  runAnalysis();
});

els.shareBtn.addEventListener("click", async () => {
  updateUrlHash();
  try {
    await navigator.clipboard.writeText(location.href);
    showToast("Permalink copied");
  } catch {
    showToast("URL updated");
  }
});

document.querySelectorAll(".view-tab").forEach((btn) => {
  btn.addEventListener("click", () => setViewTab(btn.dataset.tab));
});

document.querySelectorAll(".rail-tab").forEach((btn) => {
  btn.addEventListener("click", () => setRailTab(btn.dataset.railTab));
});

document.addEventListener("keydown", (e) => {
  const tag = e.target?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || e.metaKey || e.ctrlKey || e.altKey) {
    return;
  }
  const steps = currentReport?.execution?.steps;
  if (e.key === "ArrowRight" && steps && activeStepIdx < steps.length - 1) {
    e.preventDefault();
    activeStepIdx += 1;
    const st = getActiveStep();
    if (st && st.insn_index !== null && st.insn_index !== undefined) selectedInsnIdx = st.insn_index;
    renderAll();
  } else if (e.key === "ArrowLeft" && steps && activeStepIdx > 0) {
    e.preventDefault();
    activeStepIdx -= 1;
    const st = getActiveStep();
    if (st && st.insn_index !== null && st.insn_index !== undefined) selectedInsnIdx = st.insn_index;
    renderAll();
  } else if (e.key === "1") {
    setViewTab("storyboard");
  } else if (e.key === "2") {
    setViewTab("flow");
  } else if (e.key === "3") {
    setViewTab("matrix");
  } else if (e.key === "4") {
    setViewTab("microarch");
  } else if (e.key === "[" && activeStageIdx > 0) {
    activeStageIdx -= 1;
    renderAll();
  } else if (e.key === "]" && currentReport?.sequence?.stages && activeStageIdx < currentReport.sequence.stages.length - 1) {
    activeStageIdx += 1;
    renderAll();
  }
});

// Boot
if (!loadFromHash()) {
  populatePresets(els.archSelect.value);
  applyPreset(els.archSelect.value, 0);
}
initWasm();
