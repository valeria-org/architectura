const PRESETS = {
  x86_64: [
    {
      name: "32->64 Zero-Ext & AddZero Fold (mov eax, ebx; and eax, 0xff; add rax, 0)",
      base: "0x401000",
      hex: "89 d8 25 ff 00 00 00 48 83 c0 00",
    },
    {
      name: "Constant Folding & Branch (xor eax, eax; add rax, 42; jz +4)",
      base: "0x401000",
      hex: "31 c0 48 83 c0 2a 74 04",
    },
    {
      name: "Unspecified Flag Modeling (shl rax, cl)",
      base: "0x401000",
      hex: "48 d3 e0",
    },
  ],
  x86_32: [
    {
      name: "Zero, Increment & Shift (xor eax, eax; inc eax; shl eax, 4)",
      base: "0x401000",
      hex: "31 c0 40 c1 e0 04",
    },
    {
      name: "Stack Load, Add & Return (mov eax, [esp+4]; add eax, 0x10; ret)",
      base: "0x401000",
      hex: "8b 44 24 04 83 c0 10 c3",
    },
  ],
  x86_16: [
    {
      name: "16-bit Partial Register Write (xor ax, ax; mov al, 0x55; add ax, 0x100)",
      base: "0x1000",
      hex: "31 c0 b0 55 05 00 01",
    },
    {
      name: "Real-Mode Frame Epilogue (push bp; mov bp, sp; pop bp; ret)",
      base: "0x1000",
      hex: "55 89 e5 5d c3",
    },
  ],
  aarch64: [
    {
      name: "Bitfield Extract & AddZero (ubfx x0, x1, #4, #8; add x0, x0, #0)",
      base: "0x401000",
      hex: "20 2c 44 d3 00 00 00 91",
    },
    {
      name: "Movz, Adds & Conditional Branch (movz x0, #0x1234; adds x0, x0, #1; b.eq +8)",
      base: "0x401000",
      hex: "80 46 82 d2 00 04 00 b1 40 00 00 54",
    },
    {
      name: "Mask W0 & Logical Shift Left (and w0, w1, #0xff; lsl x0, x0, #3)",
      base: "0x401000",
      hex: "20 1c 00 12 00 f0 7d d3",
    },
  ],
  evm: [
    {
      name: "Push, Add, MSTORE & STOP (PUSH1 5; PUSH1 7; ADD; PUSH1 0; MSTORE; STOP)",
      base: "0x0",
      hex: "60 05 60 07 01 60 00 52 00",
    },
    {
      name: "Conditional JUMPI CFG (CALLDATASIZE; PUSH1 0; EQ; PUSH1 8; JUMPI; STOP; JUMPDEST; PUSH1 0x2a; STOP)",
      base: "0x0",
      hex: "36 60 00 14 60 08 57 00 5b 60 2a 00",
    },
    {
      name: "Storage Write with Callvalue Mask (PUSH1 0xff; CALLVALUE; AND; PUSH1 0; SSTORE; STOP)",
      base: "0x0",
      hex: "60 ff 34 16 60 00 55 00",
    },
  ],
  wasm: [
    {
      name: "Valid .wasm Module: (param i32)->i32 mask 0xff + add 0",
      base: "0x0",
      hex: "00 61 73 6d 01 00 00 00 01 06 01 60 01 7f 01 7f 03 02 01 00 05 03 01 00 01 07 05 01 01 66 00 00 0a 0d 01 0b 00 20 00 41 ff 01 71 41 00 6a 0b",
    },
    {
      name: "Raw Body Auto-Wrap: local.get 0; local.get 1; i32.add; i32.const 0; i32.add",
      base: "0x0",
      hex: "20 00 20 01 6a 41 00 6a 0b",
    },
    {
      name: "Raw Body Auto-Wrap: local.get 0; i32.const 4; i32.shl; i32.const 0xf0; i32.and",
      base: "0x0",
      hex: "20 00 41 04 74 41 f0 01 71",
    },
  ],
};

const els = {
  wasmStatus: document.getElementById("wasm-status"),
  shareBtn: document.getElementById("share-btn"),
  archSelect: document.getElementById("arch-select"),
  baseInput: document.getElementById("base-input"),
  presetSelect: document.getElementById("preset-select"),
  hexInput: document.getElementById("hex-input"),
  byteCounter: document.getElementById("byte-counter"),
  analyzeBtn: document.getElementById("analyze-btn"),
  clearBtn: document.getElementById("clear-btn"),
  errorBanner: document.getElementById("error-banner"),
  noteBanner: document.getElementById("note-banner"),
  insnCountBadge: document.getElementById("insn-count-badge"),
  instructionList: document.getElementById("instruction-list"),
  kpiMode: document.getElementById("kpi-mode"),
  kpiLifted: document.getElementById("kpi-lifted"),
  kpiNodes: document.getElementById("kpi-nodes"),
  kpiRules: document.getElementById("kpi-rules"),
  cfgStrip: document.getElementById("cfg-strip"),
  cfgBlockCount: document.getElementById("cfg-block-count"),
  cfgBlocks: document.getElementById("cfg-blocks"),
  inspectorEmpty: document.getElementById("inspector-empty"),
  inspectorPanel: document.getElementById("inspector-panel"),
  insnBanner: document.getElementById("insn-banner"),
  tabIr: document.getElementById("tab-ir"),
  tabKnown: document.getElementById("tab-known"),
  tabDemand: document.getElementById("tab-demand"),
  tabFidelity: document.getElementById("tab-fidelity"),
};

let wasmExports = null;
let currentReport = null;
let selectedInsnIdx = 0;
let activeTab = "ir";
let debounceTimer = null;

function esc(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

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
    els.wasmStatus.textContent = "Loading Wasm…";
    const buf = await fetchWasmBytes();
    const { instance } = await WebAssembly.instantiate(buf, {});

    wasmExports = instance.exports;
    els.wasmStatus.textContent = "Wasm Ready";
    els.wasmStatus.className = "status-badge status-ready";
    runAnalysis();
  } catch (err) {
    els.wasmStatus.textContent = "Wasm Load Failed";
    els.wasmStatus.className = "status-badge status-error";
    showError(
      `Failed to load Architectura Wasm bundle (${err.message}). ` +
        `If opening locally, serve playground/web/ over HTTP (e.g. python -m http.server).`
    );
  }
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

function populatePresets(arch) {
  const list = PRESETS[arch] || [];
  els.presetSelect.innerHTML = "";
  const customOpt = document.createElement("option");
  customOpt.value = "";
  customOpt.textContent = "— Custom bytecode —";
  els.presetSelect.appendChild(customOpt);

  list.forEach((preset, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = preset.name;
    els.presetSelect.appendChild(opt);
  });
}

function applyPreset(arch, idx) {
  const list = PRESETS[arch] || [];
  const preset = list[idx];
  if (!preset) return;
  els.presetSelect.value = String(idx);
  els.baseInput.value = preset.base;
  els.hexInput.value = preset.hex;
  updateByteCounter();
}

function updateByteCounter() {
  const stripped = els.hexInput.value
    .replace(/\/\/.*$/gm, "")
    .replace(/#.*$/gm, "")
    .replace(/;.*$/gm, "")
    .replace(/0x|\\x/gi, "")
    .replace(/[^0-9a-fA-F]/g, "");
  const bytes = Math.floor(stripped.length / 2);
  const rem = stripped.length % 2;
  els.byteCounter.textContent = rem ? `${bytes} bytes (+1 nibble)` : `${bytes} bytes`;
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
  history.replaceState(null, "", `#${params.toString()}`);
}

function loadFromHash() {
  const rawHash = location.hash.replace(/^#/, "");
  if (!rawHash) return false;
  const params = new URLSearchParams(rawHash);
  const arch = params.get("arch");
  const base = params.get("base");
  const hex = params.get("hex");
  if (!arch || !PRESETS[arch]) return false;

  els.archSelect.value = arch;
  populatePresets(arch);
  if (base !== null) els.baseInput.value = base;
  if (hex !== null) els.hexInput.value = hex;
  updateByteCounter();
  return true;
}

function runAnalysis() {
  updateByteCounter();
  if (!wasmExports) return;

  const req = {
    arch: els.archSelect.value,
    base: els.baseInput.value.trim(),
    hex: els.hexInput.value,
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
  renderReport();
}

function renderReport() {
  const r = currentReport;
  if (!r) return;

  els.kpiMode.textContent = `${r.arch} / ${r.mode}`;
  els.kpiLifted.textContent = `${r.summary.lifted_count} / ${r.summary.instruction_count}`;
  const rawN = r.summary.raw_rtl_nodes;
  const simpN = r.summary.simplified_rtl_nodes;
  const pct = rawN > 0 ? Math.round(((rawN - simpN) / rawN) * 100) : 0;
  els.kpiNodes.textContent = `${rawN} → ${simpN} (-${pct}%)`;
  els.kpiRules.textContent = String(r.summary.rules_fired);
  els.insnCountBadge.textContent = String(r.instructions.length);

  if (r.cfg_blocks && r.cfg_blocks.length > 0) {
    els.cfgStrip.classList.remove("hidden");
    els.cfgBlockCount.textContent = String(r.cfg_blocks.length);
    els.cfgBlocks.innerHTML = r.cfg_blocks
      .map(
        (b) => `
      <div class="cfg-block-chip">
        <div><strong>BB#${b.block_id}</strong> <span class="mono muted">@ ${esc(b.start_address)}</span> <span class="pill">${b.fragment_count} frags</span></div>
        <div class="mono muted" style="font-size:11px">${esc(b.terminator)}</div>
      </div>`
      )
      .join("");
  } else {
    els.cfgStrip.classList.add("hidden");
    els.cfgBlocks.innerHTML = "";
  }

  els.instructionList.innerHTML = r.instructions
    .map((insn, idx) => {
      const statusClass =
        insn.lift_status === "lifted"
          ? "pill-green"
          : insn.lift_status === "decoder_branch"
          ? "pill-accent"
          : "pill-red";
      const nodeDelta = insn.analysis
        ? `${insn.analysis.simplifier.raw_nodes}→${insn.analysis.simplifier.simplified_nodes} nodes`
        : insn.lift_status;
      return `
      <button type="button" class="insn-item ${idx === selectedInsnIdx ? "selected" : ""}" data-idx="${idx}">
        <div class="insn-item-top">
          <span class="mono muted" style="font-size:11px">${esc(insn.address)}${
            insn.block_id !== undefined && insn.block_id !== null ? ` · BB#${insn.block_id}` : ""
          }</span>
          <span class="pill ${statusClass}">${esc(insn.lift_status)}</span>
        </div>
        <div class="insn-disasm">${esc(insn.disassembly)}</div>
        <div class="insn-meta-row">
          <span class="mono">${esc(insn.raw_hex || "(synthetic)")}</span>
          <span>${esc(nodeDelta)}</span>
        </div>
      </button>`;
    })
    .join("");

  els.instructionList.querySelectorAll(".insn-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      selectedInsnIdx = Number(btn.dataset.idx);
      renderReport();
    });
  });

  renderSelectedInstruction();
}

function renderSelectedInstruction() {
  const insn = currentReport?.instructions?.[selectedInsnIdx];
  if (!insn) {
    els.inspectorEmpty.classList.remove("hidden");
    els.inspectorPanel.classList.add("hidden");
    return;
  }

  els.inspectorEmpty.classList.add("hidden");
  els.inspectorPanel.classList.remove("hidden");

  const profilePills = (insn.profiles || [])
    .map((p) => `<span class="pill pill-purple">${esc(p)}</span>`)
    .join("");
  els.insnBanner.innerHTML = `
    <div class="insn-banner-title">
      <h2>${esc(insn.disassembly)}</h2>
      <span class="mono muted">${esc(insn.address)} · ${esc(insn.raw_hex || "(synthetic)")}</span>
    </div>
    <div class="badge-row">
      <span class="pill pill-accent">Mnemonic: ${esc(insn.mnemonic)}</span>
      <span class="pill">Form: ${esc(insn.decoder_form)}</span>
      <span class="pill">Width: ${insn.operand_width}-bit</span>
      <span class="pill">Flow: ${esc(insn.flow_control)}</span>
      ${profilePills}
    </div>
  `;

  if (!insn.analysis) {
    const errMsg = `<div class="banner banner-error">Instruction was not lifted: ${esc(
      insn.lift_error || insn.lift_status
    )}</div>`;
    els.tabIr.innerHTML = errMsg;
    els.tabKnown.innerHTML = errMsg;
    els.tabDemand.innerHTML = errMsg;
    els.tabFidelity.innerHTML = renderFidelityOnly(insn);
    return;
  }

  renderIrTab(insn);
  renderKnownBitsTab(insn);
  renderDemandTab(insn);
  renderFidelityTab(insn);
}

function renderFidelityOnly(insn) {
  if (!insn.sem_program) {
    return `<div class="banner banner-info">No SemProgram available for this instruction.</div>`;
  }
  return `
    <div>
      <h4 class="section-title">Underlying SemProgram (.asem micro-ops)</h4>
      <div class="code-box">
        <pre class="code-lines">${esc(insn.sem_program)}</pre>
      </div>
    </div>`;
}

function renderIrTab(insn) {
  const a = insn.analysis;
  const s = a.simplifier;
  const rulePills = s.fired_rules.length
    ? s.fired_rules
        .map(
          (r) =>
            `<span class="pill pill-green">${esc(r.rule)} ×${r.applied}${
              r.choice_sensitive ? " (choice)" : ""
            }</span>`
        )
        .join("")
    : `<span class="pill">No algebraic rewrites fired (already minimal)</span>`;

  const aliasPills = s.aliases.length
    ? s.aliases
        .map((al) => `<span class="pill pill-accent">${esc(al.from)} → ${esc(al.to)}</span>`)
        .join("")
    : `<span class="muted" style="font-size:12px">None</span>`;

  const simpLines = a.simplified_rtl.length
    ? a.simplified_rtl.map((l, i) => `${String(i).padStart(2, "0")}: ${l}`).join("\n")
    : "; (empty pure/effect body — terminal control only)";
  const rawLines = a.raw_rtl.length
    ? a.raw_rtl.map((l, i) => `${String(i).padStart(2, "0")}: ${l}`).join("\n")
    : "; (empty pure/effect body — terminal control only)";

  els.tabIr.innerHTML = `
    <div class="kv-grid">
      <div class="kv-card"><div class="kv-label">Outcome</div><div class="kv-value">${esc(s.outcome)}</div></div>
      <div class="kv-card"><div class="kv-label">Node Reduction</div><div class="kv-value">${s.raw_nodes} → ${s.simplified_nodes} (${s.reduction_pct}%)</div></div>
      <div class="kv-card"><div class="kv-label">Iterations / Visited</div><div class="kv-value">${s.iterations} iter / ${s.nodes_visited} visits</div></div>
      <div class="kv-card"><div class="kv-label">Aliased / Replaced / Dead</div><div class="kv-value">${s.nodes_aliased} / ${s.nodes_replaced} / ${s.dead_nodes_eliminated}</div></div>
    </div>

    <div>
      <div class="section-title">Fired Rewrite Rules</div>
      <div class="badge-row">${rulePills}</div>
    </div>

    <div>
      <div class="section-title">Value Aliases</div>
      <div class="badge-row">${aliasPills}</div>
    </div>

    <div class="ir-grid">
      <div class="code-box">
        <div class="code-box-header">
          <span>Simplified RTL</span>
          <span class="pill pill-green">${s.simplified_nodes} nodes</span>
        </div>
        <pre class="code-lines">${esc(simpLines)}</pre>
        <div class="control-footer">control: ${esc(a.simplified_control)}</div>
      </div>

      <div class="code-box">
        <div class="code-box-header">
          <span>Raw Lifted RTL</span>
          <span class="pill">${s.raw_nodes} nodes</span>
        </div>
        <pre class="code-lines">${esc(rawLines)}</pre>
        <div class="control-footer">control: ${esc(a.raw_control)}</div>
      </div>
    </div>
  `;
}

function renderBitPattern(pattern, mode = "known") {
  // Group MSB-to-LSB into 8-bit bytes; truncate display gracefully past 128 bits with summary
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

function renderKnownBitsTab(insn) {
  const entries = insn.analysis.known_bits;
  if (!entries.length) {
    els.tabKnown.innerHTML = `<div class="banner banner-info">No SSA values defined in the simplified fragment.</div>`;
    return;
  }

  const rows = entries
    .map((e) => {
      const constStr = e.known_const_hex
        ? `<span class="pill pill-green">${esc(e.known_const_hex)}${
            e.known_const_dec ? ` (${esc(e.known_const_dec)})` : ""
          }</span>`
        : `<span class="muted">—</span>`;
      const rangeStr = e.unsigned_range
        ? `<span class="mono">[${esc(e.unsigned_range.min_hex)}, ${esc(
            e.unsigned_range.max_hex
          )}]</span>${
            e.unsigned_range.min_dec && e.unsigned_range.max_dec
              ? `<div class="muted" style="font-size:11px">[${esc(
                  e.unsigned_range.min_dec
                )}, ${esc(e.unsigned_range.max_dec)}]</div>`
              : ""
          }`
        : `<span class="muted">full range</span>`;
      const flags = [
        e.choice_dependent ? `<span class="pill pill-amber">choice</span>` : "",
        e.may_be_invalid ? `<span class="pill pill-red">may_be_invalid</span>` : "",
      ]
        .filter(Boolean)
        .join(" ");

      return `
      <tr>
        <td class="mono"><strong>${esc(e.value)}</strong><div class="muted">i${e.bits}</div></td>
        <td>${renderBitPattern(e.pattern, "known")}</td>
        <td class="mono">${esc(e.known_zeros_hex)}</td>
        <td class="mono">${esc(e.known_ones_hex)}</td>
        <td>${constStr}</td>
        <td>${rangeStr}</td>
        <td>${flags || `<span class="muted">—</span>`}</td>
      </tr>`;
    })
    .join("");

  els.tabKnown.innerHTML = `
    <p class="muted" style="margin:0;font-size:12px">
      Bit legend (MSB → LSB): <span class="bit-1 mono">1</span> known one ·
      <span class="bit-0 mono">0</span> known zero ·
      <span class="bit-q mono">?</span> unknown
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Value</th>
            <th>Known Bits (MSB → LSB)</th>
            <th>Known Zeros</th>
            <th>Known Ones</th>
            <th>Constant</th>
            <th>Unsigned Range</th>
            <th>Provenance</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
}

function renderDemandTab(insn) {
  const a = insn.analysis;
  if (a.demand_unsupported_reason) {
    els.tabDemand.innerHTML = `<div class="banner banner-info">Backward demand analysis unavailable for this fragment: ${esc(
      a.demand_unsupported_reason
    )}</div>`;
    return;
  }

  const readRows = a.register_reads.length
    ? a.register_reads
        .map(
          (r) => `
      <tr>
        <td class="mono"><strong>${esc(r.register)}</strong></td>
        <td class="mono">${esc(r.parent_register)}</td>
        <td class="mono">+${r.offset}:${r.bits}</td>
        <td class="mono">${r.demanded_bits} / ${r.total_bits}</td>
        <td>${renderBitPattern(r.pattern, "demand")}</td>
        <td class="mono">${esc(r.mask_hex)}</td>
      </tr>`
        )
        .join("")
    : `<tr><td colspan="6" class="muted">No register reads</td></tr>`;

  const writeRows = a.register_writes.length
    ? a.register_writes
        .map((w) => {
          const flags = [
            w.conditional ? `<span class="pill pill-amber">conditional</span>` : "",
            w.choice_dependent ? `<span class="pill pill-amber">choice</span>` : "",
            w.may_be_invalid ? `<span class="pill pill-red">may_be_invalid</span>` : "",
          ]
            .filter(Boolean)
            .join(" ");
          const valInfo = w.known_const_hex
            ? `<span class="pill pill-green">${esc(w.known_const_hex)}</span>`
            : w.unsigned_range
            ? `<span class="mono">[${esc(w.unsigned_range.min_hex)}, ${esc(
                w.unsigned_range.max_hex
              )}]</span>`
            : `<span class="muted">any</span>`;

          return `
        <tr>
          <td class="mono"><strong>${esc(w.register)}</strong></td>
          <td class="mono">${esc(w.parent_register)} (i${w.parent_bits})</td>
          <td><span class="pill pill-accent">${esc(w.write_kind)}</span> <span class="muted mono" style="font-size:11px">${esc(w.policy)}</span></td>
          <td class="mono">${esc(w.written_mask_hex)}</td>
          <td class="mono">${esc(w.preserved_mask_hex)}</td>
          <td class="mono">${esc(w.known_zero_mask_hex)}</td>
          <td class="mono">${esc(w.known_one_mask_hex)}</td>
          <td>${valInfo} ${flags}</td>
        </tr>`;
        })
        .join("")
    : `<tr><td colspan="8" class="muted">No register writes</td></tr>`;

  const valRows = a.demanded_bits.length
    ? a.demanded_bits
        .map(
          (d) => `
      <tr>
        <td class="mono"><strong>${esc(d.value)}</strong> (i${d.width})</td>
        <td class="mono">${d.demanded_bits} / ${d.total_bits}</td>
        <td>${renderBitPattern(d.pattern, "demand")}</td>
        <td class="mono">${esc(d.mask_hex)}</td>
      </tr>`
        )
        .join("")
    : `<tr><td colspan="4" class="muted">No SSA values</td></tr>`;

  els.tabDemand.innerHTML = `
    ${
      a.indexed_register_access
        ? `<div class="banner banner-info">Fragment contains runtime-indexed register bank access.</div>`
        : ""
    }
    <div>
      <h4 class="section-title">Architectural Register Input Read Demands</h4>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Register</th>
              <th>Parent</th>
              <th>Slice</th>
              <th>Demanded</th>
              <th>Demand Pattern (<span class="bit-d">1</span>=demanded)</th>
              <th>Mask Hex</th>
            </tr>
          </thead>
          <tbody>${readRows}</tbody>
        </table>
      </div>
    </div>

    <div>
      <h4 class="section-title">Architectural Register Output Write Facts (Parent Coordinates)</h4>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Register</th>
              <th>Parent</th>
              <th>Write Kind / Policy</th>
              <th>Written Mask</th>
              <th>Preserved Mask</th>
              <th>Known Zeros</th>
              <th>Known Ones</th>
              <th>Value / Flags</th>
            </tr>
          </thead>
          <tbody>${writeRows}</tbody>
        </table>
      </div>
    </div>

    <div>
      <h4 class="section-title">Per-SSA-Value Demanded Bit Masks</h4>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Value</th>
              <th>Demanded</th>
              <th>Demand Pattern</th>
              <th>Mask Hex</th>
            </tr>
          </thead>
          <tbody>${valRows}</tbody>
        </table>
      </div>
    </div>
  `;
}

function renderFidelityTab(insn) {
  const a = insn.analysis;
  const f = a.fidelity;
  const fx = a.effects;

  const choicePills = f.choice_kinds.length
    ? f.choice_kinds.map((c) => `<span class="pill pill-amber">${esc(c)}</span>`).join("")
    : `<span class="pill pill-green">None (deterministic)</span>`;
  const facetPills = f.facets.length
    ? f.facets.map((c) => `<span class="pill">${esc(c)}</span>`).join("")
    : `<span class="muted">None</span>`;
  const reasonPills = f.reasons.length
    ? f.reasons.map((c) => `<span class="pill pill-red">${esc(c)}</span>`).join("")
    : `<span class="muted">None</span>`;
  const evidencePills = f.evidence.length
    ? f.evidence.map((c) => `<span class="pill pill-purple">${esc(c)}</span>`).join("")
    : `<span class="muted">None</span>`;

  const memRows = fx.memory_effects.length
    ? fx.memory_effects
        .map(
          (m) => `
      <tr>
        <td class="mono">${esc(m.kind)}${m.atomic_op ? ` (${esc(m.atomic_op)})` : ""}</td>
        <td class="mono">${esc(m.space)}</td>
        <td class="mono">addr i${m.addr_width_bits} / data i${m.data_width_bits}</td>
        <td class="mono">${esc(m.endian)}</td>
        <td class="mono">${esc(m.ordering)}</td>
        <td class="mono">${esc(m.atomicity)}</td>
        <td class="mono">${esc(m.fault_policy)}${m.fault_reporting ? " (try)" : ""}</td>
      </tr>`
        )
        .join("")
    : `<tr><td colspan="7" class="muted">No guest memory accesses</td></tr>`;

  const choiceRows = fx.choices.length
    ? fx.choices
        .map(
          (c) => `
      <tr>
        <td class="mono">${esc(c.value)} (i${c.bits})</td>
        <td><span class="pill pill-amber">${esc(c.kind)}</span></td>
        <td class="mono">${esc(c.scope)}</td>
        <td class="mono">${esc(c.domain)}</td>
      </tr>`
        )
        .join("")
    : `<tr><td colspan="4" class="muted">No architectural choices</td></tr>`;

  const semProgramHtml = insn.sem_program
    ? `<div class="code-box"><pre class="code-lines">${esc(insn.sem_program)}</pre></div>`
    : `<div class="banner banner-info">No static SemProgram for this route (e.g. decoder-lifted branch or procedural handler).</div>`;

  const recordedHtml = a.recorded_json
    ? `<details class="json-box">
         <summary>ActionRecorder Canonical JSON (RecordedInstruction)</summary>
         <pre class="mono">${esc(JSON.stringify(a.recorded_json, null, 2))}</pre>
       </details>`
    : "";

  els.tabFidelity.innerHTML = `
    <div class="kv-grid">
      <div class="kv-card"><div class="kv-label">Coverage</div><div class="kv-value">${esc(f.coverage)}</div></div>
      <div class="kv-card"><div class="kv-label">Determinism</div><div class="kv-value">${esc(f.determinism)}</div></div>
      <div class="kv-card"><div class="kv-label">Approximation</div><div class="kv-value">${esc(f.approximation)}</div></div>
      <div class="kv-card"><div class="kv-label">Terminal Control</div><div class="kv-value">${esc(f.terminal_coverage)} / ${esc(f.terminal_determinism)}</div></div>
    </div>

    <div class="kv-grid">
      <div class="kv-card"><div class="kv-label">Choice Kinds</div><div class="badge-row" style="margin-top:4px">${choicePills}</div></div>
      <div class="kv-card"><div class="kv-label">Observable Facets</div><div class="badge-row" style="margin-top:4px">${facetPills}</div></div>
      <div class="kv-card"><div class="kv-label">Validation Evidence</div><div class="badge-row" style="margin-top:4px">${evidencePills}</div></div>
      <div class="kv-card"><div class="kv-label">Qualification Reasons</div><div class="badge-row" style="margin-top:4px">${reasonPills}</div></div>
    </div>

    <div>
      <h4 class="section-title">Memory Effect Contracts</h4>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Kind</th>
              <th>Address Space</th>
              <th>Widths</th>
              <th>Endian</th>
              <th>Ordering</th>
              <th>Atomicity</th>
              <th>Fault Policy</th>
            </tr>
          </thead>
          <tbody>${memRows}</tbody>
        </table>
      </div>
    </div>

    <div>
      <h4 class="section-title">Architectural Choices &amp; Faults</h4>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Value</th>
              <th>Choice Kind</th>
              <th>Scope</th>
              <th>Domain</th>
            </tr>
          </thead>
          <tbody>${choiceRows}</tbody>
        </table>
      </div>
      ${
        fx.faults.length
          ? `<div class="badge-row" style="margin-top:8px">${fx.faults
              .map((fl) => `<span class="pill pill-red">Fault: ${esc(fl)}</span>`)
              .join("")}</div>`
          : ""
      }
      ${
        fx.requirements.length
          ? `<div class="badge-row" style="margin-top:8px">${fx.requirements
              .map((rq) => `<span class="pill pill-amber">Require: ${esc(rq)}</span>`)
              .join("")}</div>`
          : ""
      }
    </div>

    <div>
      <h4 class="section-title">Underlying SemProgram (.asem micro-ops)</h4>
      ${semProgramHtml}
    </div>

    ${recordedHtml}
  `;
}

// Event wiring
els.archSelect.addEventListener("change", () => {
  const arch = els.archSelect.value;
  populatePresets(arch);
  applyPreset(arch, 0);
  selectedInsnIdx = 0;
  runAnalysis();
});

els.presetSelect.addEventListener("change", () => {
  if (els.presetSelect.value === "") return;
  applyPreset(els.archSelect.value, Number(els.presetSelect.value));
  selectedInsnIdx = 0;
  runAnalysis();
});

els.hexInput.addEventListener("input", () => {
  els.presetSelect.value = "";
  updateByteCounter();
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(runAnalysis, 180);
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
  els.hexInput.value = "";
  updateByteCounter();
  showError(null);
  showNote(null);
});

els.shareBtn.addEventListener("click", async () => {
  updateUrlHash();
  try {
    await navigator.clipboard.writeText(location.href);
    const old = els.shareBtn.textContent;
    els.shareBtn.textContent = "Copied Link!";
    setTimeout(() => {
      els.shareBtn.textContent = old;
    }, 1500);
  } catch {
    // URL hash is already updated in the address bar as fallback
  }
});

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    activeTab = btn.dataset.tab;
    document.querySelectorAll(".tab").forEach((t) => {
      const isSelected = t.dataset.tab === activeTab;
      t.classList.toggle("active", isSelected);
      t.setAttribute("aria-selected", String(isSelected));
    });
    document.querySelectorAll(".tab-content").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${activeTab}`);
    });
  });
});

// Initialize default UI state & start Wasm load
if (!loadFromHash()) {
  populatePresets(els.archSelect.value);
  applyPreset(els.archSelect.value, 0);
}
initWasm();
