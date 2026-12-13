// Run with Node 22. Supports an optional earlier Wasm binary for paired trials.
// Standard output is CSV. Assertions, warmup and JS decoding are outside the timer.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { PRESETS } from "./web/presets.js";

async function analyzer(path) {
  const wasm = readFileSync(path);
  const bytes = String(path).endsWith(".gz") ? gunzipSync(wasm) : wasm;
  const { instance: { exports: e } } = await WebAssembly.instantiate(bytes);
  return (req) => {
    const input = Buffer.from(JSON.stringify(req));
    const ptr = e.playground_alloc(input.length);
    const len = e.playground_alloc(4);
    new Uint8Array(e.memory.buffer, ptr, input.length).set(input);
    const start = performance.now();
    const out = e.playground_analyze(ptr, input.length, len);
    const us = (performance.now() - start) * 1000;
    const size = new DataView(e.memory.buffer).getUint32(len, true);
    const report = JSON.parse(Buffer.from(e.memory.buffer, out, size).toString());
    e.playground_free(out, size);
    e.playground_free(len, 4);
    e.playground_free(ptr, input.length);
    assert.ok(report.ok, report.error);
    return { report, us, size };
  };
}

const run = await analyzer(new URL("./target/wasm32-unknown-unknown/release/architectura_playground.wasm", import.meta.url));
const before = process.argv[2] ? await analyzer(process.argv[2]) : null;
const rounds = Number(process.env.ROUNDS ?? 15);
assert.ok(Number.isInteger(rounds) && rounds > 0);
const trials = [];
for (const [arch, list] of Object.entries(PRESETS)) {
  for (const [i, preset] of list.entries()) {
    for (const [j, state] of preset.statePresets.entries()) {
      const req = {
        arch, base: preset.base, hex: preset.hex,
        sandbox: { ...state, map_code: !!preset.mapCode },
        sequence: { exit_liveness: preset.defaultExitLiveness, forward_memory: !!preset.forwardMemory },
      };
      const cases = [["current", run, req]];
      const group = preset.forwardMemory ? "inspector" : "original";
      if (before && group === "original") {
        cases.unshift(["baseline", before, req]);
        // Ignore additional diagnostics and changed-row highlighting. Compare
        // every old scenario's static stages and architectural observations.
        const observations = ({ report: { execution: e, sequence } }) => ({
          stages: sequence?.stages,
          completed: e?.completed,
          steps: e?.steps.map(s => [
            s.outcome, s.next_pc, s.registers, s.flags,
            s.memory.map(m => [m.address, m.hex]),
            s.mem_deltas.map(m => [m.address, m.bits, m.old_hex, m.new_hex]),
          ]),
        });
        assert.deepEqual(observations(run(req)), observations(before(req)), preset.name);
      }
      trials.push({ group, name: [arch, i, j].join("-"), cases });
    }
  }
}

const code = "0f b6 05 02 00 00 00 b9 44 33 22 11";
const word = "c7 04 24 44 33 22 11";
const overwrite = "c6 44 24 01 aa";
const reload = "8b 04 24";
for (const [name, hex, expected, fold, memory = []] of [
  ["live", code, 0x33, true],
  ["dead", code + " 31 c9", 0x33, true],
  ["override", code, 0x7e, false, [{ address: "0x401009", hex: "7e" }]],
  ["exact", [word, reload].join(" "), 0x11223344, true],
  ["narrow", word + " 0f b7 44 24 01", 0x2233, true],
  ["mixed", [word, overwrite, reload].join(" "), 0x1122aa44, true],
  ["repeated", [word, overwrite, "c6 44 24 01 bb", reload].join(" "), 0x1122bb44, true],
  ["disjoint", [word, "c6 44 24 04 aa", reload].join(" "), 0x11223344, true],
  ["partial", [overwrite, reload].join(" "), 0xaa00, false],
]) {
  const cases = [false, true].map((forward) => [forward ? "on" : "off", run, {
    arch: "x86_64", base: "0x401000", hex,
    sandbox: { registers: { RSP: "0x1000" }, map_code: hex.startsWith(code), memory },
    sequence: { exit_liveness: "ignore_flags", forward_memory: forward },
  }]);
  const [off, on] = cases.map(([, analyze, req]) => analyze(req).report);
  assert.deepEqual(off.execution, on.execution, name);
  assert.ok(on.execution.completed, name);
  assert.equal(Number(on.execution.steps.at(-1).registers.find(r => r.name === "RAX").hex), expected, name);
  assert.equal(off.sequence.forwarded_loads.length, 0, name);
  assert.equal(on.sequence.forwarded_loads.length, Number(fold), name);
  if (fold) assert.equal(Number(on.sequence.forwarded_loads[0].value), expected, name);
  trials.push({ group: "paired", name, cases });
}

// Vary every byte of the immediate while keeping the instruction valid.
if (process.env.SWEEP === "1") {
  for (const dead of [false, true]) {
    for (let lane = 0; lane < 4; ++lane) {
      for (let value = 0; value < 256; ++value) {
        const input = Buffer.from(code.replaceAll(" ", "") + (dead ? "31c9" : ""), "hex");
        input[3] = 1 + lane;
        input[8 + lane] = value;
        const { report } = run({
          arch: "x86_64", base: "0x401000", hex: input.toString("hex"),
          sequence: { exit_liveness: "ignore_flags", forward_memory: true },
          sandbox: { map_code: true },
        });
        const { steps, completed } = report.execution;
        assert.ok(completed);
        const regs = Object.fromEntries(steps.at(-1).registers.map(r => [r.name, Number(r.hex)]));
        assert.equal(regs.RAX, value);
        assert.equal(regs.RCX, dead ? 0 : input.readUInt32LE(8));
        assert.deepEqual(steps[1].memory_events[0].bytes[0].source,
          { kind: "mapped", insn_index: 1, offset: lane + 1 });
        const out = report.sequence.stages.at(-1).instructions;
        assert.equal(out[1].outputs.find(o => o.name === "RCX").status === "eliminated", dead);
        assert.equal(Number(out[0].outputs.find(o => o.name === "RAX").known_const), value);
        assert.equal(Number(report.sequence.forwarded_loads[0].value), value);
      }
    }
  }
  console.error("2,048 mapped immediate variants passed");

  // Overwrite a window in two adjacent words and reload a second window.
  // Compute bytes and sources independently of the IR using a flat buffer.
  const windows = [];
  for (const width of [1, 2, 4]) {
    for (let at = 0; at + width <= 8; ++at) windows.push({ width, at });
  }
  for (const write of windows) {
    const expected = Buffer.from("4433221188776655", "hex");
    const patch = Buffer.from("aabbccdd", "hex").subarray(0, write.width);
    patch.copy(expected, write.at);
    const store = { 1: "c6", 2: "66 c7", 4: "c7" }[write.width];
    for (const read of windows) {
      const load = { 1: "0f b6", 2: "0f b7", 4: "8b" }[read.width];
      const hex = [
        word, "c7 44 24 04 88 77 66 55",
        `${store} 44 24 0${write.at} ${patch.toString("hex")}`,
        `${load} 44 24 0${read.at}`,
      ].join(" ");
      const { report } = run({
        arch: "x86_64", base: "0x401000", hex,
        sandbox: { registers: { RSP: "0x1000" } },
        sequence: { forward_memory: true },
      });
      const { steps, completed } = report.execution;
      assert.ok(completed, hex);
      const value = expected.readUIntLE(read.at, read.width);
      assert.equal(Number(steps.at(-1).registers.find(r => r.name === "RAX").hex), value, hex);
      assert.equal(Number(report.sequence.forwarded_loads[0]?.value), value, hex);
      const bytes = steps.at(-1).memory_events[0].bytes;
      assert.equal(bytes.length, read.width, hex);
      for (let i = 0; i < bytes.length; ++i) {
        const pos = read.at + i;
        const patched = write.at <= pos && pos < write.at + write.width;
        assert.equal(bytes[i].source.insn_index, patched ? 2 : Math.floor(pos / 4), hex);
        assert.equal(bytes[i].source.offset, patched ? pos - write.at : pos % 4, hex);
      }
    }
  }
  console.error("400 overlapping and adjacent stack windows passed");
}

console.log("round,group,case,variant,us,bytes,loads_forwarded,trace_bytes");
for (let round = -3; round < rounds; ++round) {
  for (const { group, name, cases } of trials) {
    for (const [variant, analyze, req] of round % 2 ? [...cases].reverse() : cases) {
      const { report, us, size } = analyze(req);
      if (round < 0) continue;
      const events = report.execution?.steps.flatMap(s => s.memory_events ?? []) ?? [];
      const lanes = events.reduce((n, e) => n + e.bytes.length, 0);
      console.log([round, group, name, variant, us.toFixed(2), size,
        report.sequence?.forwarded_loads?.length ?? 0, lanes].join(","));
    }
  }
}
