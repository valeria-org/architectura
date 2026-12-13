// Curated multi-instruction sequences paired with initial sandbox states
// across x86-64, x86-32, x86-16, AArch64, EVM, and WebAssembly.

export const PRESETS = {
  x86_64: [
    {
      name: "Dead flags, constant forward & branch (xor; add; cmp; je; mov; ret)",
      description:
        "3-block CFG: xor & add flags are overwritten by cmp and removed in DCE; RAX=0x2a forwards into cmp; toggle RBX=42 vs RBX=10 to step both paths.",
      base: "0x401000",
      hex: "31 c0 48 83 c0 2a 48 39 d8 74 08 48 c7 c1 01 00 00 00 c3 48 c7 c1 02 00 00 00 c3",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "Branch taken (RBX = 42)",
          registers: { RAX: "0xdead", RBX: "42", RCX: "0", RSP: "0x7fff0020" },
          memory: [{ address: "0x7fff0020", hex: "00 20 40 00 00 00 00 00" }],
        },
        {
          label: "Fallthrough (RBX = 10)",
          registers: { RAX: "0xdead", RBX: "10", RCX: "0", RSP: "0x7fff0020" },
          memory: [{ address: "0x7fff0020", hex: "00 20 40 00 00 00 00 00" }],
        },
      ],
    },
    {
      name: "Branchless max & flag fusion (cmp rax, rbx; cmovl rax, rbx)",
      description:
        "All 6 flags from cmp fuse directly into cmovl (42 → 5 RTL ops); step both RAX < RBX and RAX ≥ RBX.",
      base: "0x401000",
      hex: "48 39 d8 48 0f 4c c3",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "RAX < RBX (5 vs 42)",
          registers: { RAX: "5", RBX: "42" },
          memory: [],
        },
        {
          label: "RAX ≥ RBX (100 vs 42)",
          registers: { RAX: "100", RBX: "42" },
          memory: [],
        },
      ],
    },
    {
      name: "MBA addition identity ((a ^ b) + 2*(a & b))",
      description:
        "Mixed Boolean-Arithmetic encoding of RAX + RBX: mov rcx, rax; xor rcx, rbx; and rax, rbx; lea rax, [rcx + rax*2].",
      base: "0x401000",
      hex: "48 89 c1 48 31 d9 48 21 d8 48 8d 04 41",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "19 + 23 = 42",
          registers: { RAX: "19", RBX: "23" },
          memory: [],
        },
        {
          label: "0xff + 1 = 0x100",
          registers: { RAX: "0xff", RBX: "1" },
          memory: [],
        },
      ],
    },
    {
      name: "Self-cancelling arithmetic (not; neg; dec)",
      description:
        "Computes -(~RAX) - 1 == RAX; demonstrates algebraic folding and dead flag removal across 3 unary ops.",
      base: "0x401000",
      hex: "48 f7 d0 48 f7 d8 48 ff c8",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "RAX = 0x1234",
          registers: { RAX: "0x1234" },
          memory: [],
        },
        {
          label: "RAX = -1",
          registers: { RAX: "-1" },
          memory: [],
        },
      ],
    },
    {
      name: "Countdown loop (dec rcx; jne; ret)",
      description:
        "2-block loop CFG executing concretely until RCX reaches 0, then popping the return address from [RSP].",
      base: "0x401000",
      hex: "48 ff c9 75 fb c3",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "4 iterations (RCX = 4)",
          registers: { RCX: "4", RSP: "0x7fff0020" },
          memory: [{ address: "0x7fff0020", hex: "00 20 40 00 00 00 00 00" }],
        },
        {
          label: "1 iteration (RCX = 1)",
          registers: { RCX: "1", RSP: "0x7fff0020" },
          memory: [{ address: "0x7fff0020", hex: "00 20 40 00 00 00 00 00" }],
        },
      ],
    },
    {
      name: "Carry flag chain (add rax, rbx; adc rcx, rdx)",
      description:
        "Live cross-instruction CF handoff from ADD into ADC while ADD's remaining 5 flags are eliminated as dead.",
      base: "0x401000",
      hex: "48 01 d8 48 11 d1",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "Carry wrap (CF: 0 → 1)",
          registers: { RAX: "0xffffffffffffffff", RBX: "1", RCX: "10", RDX: "5" },
          memory: [],
        },
        {
          label: "No carry (CF = 0)",
          registers: { RAX: "40", RBX: "2", RCX: "10", RDX: "5" },
          memory: [],
        },
      ],
    },
    {
      name: "Signed division & #DE fault (cqo; idiv rbx)",
      description:
        "128-bit RDX:RAX signed division with explicit divide-by-zero and overflow trap guards.",
      base: "0x401000",
      hex: "48 99 48 f7 fb",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "Normal (-42 / 7 = -6)",
          registers: { RAX: "-42", RBX: "7" },
          memory: [],
        },
        {
          label: "Fault: #DE (42 / 0)",
          registers: { RAX: "42", RBX: "0" },
          memory: [],
        },
      ],
    },
    {
      name: "Stack frame & memory load (push; mov; add [rsp+8]; pop; ret)",
      description:
        "Live stack stores, loads, RSP tracking, and memory-to-register handoffs across a function frame.",
      base: "0x401000",
      hex: "55 48 89 e5 48 03 44 24 08 5d c3",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "Arg = 0x2a, RAX = 0x100",
          registers: { RAX: "0x100", RBP: "0x7fff0040", RSP: "0x7fff0020" },
          memory: [{ address: "0x7fff0020", hex: "2a 00 00 00 00 00 00 00" }],
        },
      ],
    },
    {
      name: "32→64 zero-ext & AddZero fold (mov eax, ebx; and 0xff; add 0)",
      description:
        "32-bit zero-extension, known-bits narrowing (upper 56 bits = 0), and AddZero algebraic folding.",
      base: "0x401000",
      hex: "89 d8 25 ff 00 00 00 48 83 c0 00",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "RBX = 0xdeadbeef12345678",
          registers: { RAX: "0xffffffffffffffff", RBX: "0xdeadbeef12345678" },
          memory: [],
        },
        {
          label: "RBX = 0x1ab",
          registers: { RAX: "0", RBX: "0x1ab" },
          memory: [],
        },
      ],
    },
    {
      name: "Unspecified flag modeling (shl rax, cl)",
      description:
        "Explicit Choice modeling for architecturally undefined OF/AF flags on variable shifts.",
      base: "0x401000",
      hex: "48 d3 e0",
      defaultExitLiveness: "all_written",
      statePresets: [
        {
          label: "Shift by 4",
          registers: { RAX: "0x1234", RCX: "4" },
          memory: [],
        },
        {
          label: "Shift by 0 (flags kept)",
          registers: { RAX: "0x1234", RCX: "0", CF: "1", ZF: "1" },
          memory: [],
        },
      ],
    },
    {
      name: "Code as data · RIP-relative byte load",
      description:
        "With code mapped, I0 reads 0x33 from I1’s immediate. XOR overwrites ECX, so DCE can remove I1’s register write.",
      base: "0x401000",
      hex: "0f b6 05 02 00 00 00 b9 44 33 22 11 31 c9",
      defaultExitLiveness: "ignore_flags",
      mapCode: true,
      forwardMemory: true,
      defaultTab: "bytes",
      statePresets: [
        { label: "Instruction bytes", registers: {}, memory: [] },
        {
          label: "Override with 0x7e",
          registers: {},
          memory: [{ address: "0x401009", hex: "7e" }],
        },
      ],
    },
    {
      name: "Stack bytes · partial overwrite and reload",
      description:
        "I0 stores 0x11223344 at RSP. I1 overwrites byte 1 with 0xaa. Follow each byte of the reload to see how EAX becomes 0x1122aa44.",
      base: "0x401000",
      hex: "c7 04 24 44 33 22 11 c6 44 24 01 aa 8b 04 24",
      defaultExitLiveness: "ignore_flags",
      forwardMemory: true,
      defaultTab: "bytes",
      statePresets: [
        { label: "RSP = 0x1000", registers: { RSP: "0x1000" }, memory: [] },
      ],
    },
  ],

  x86_32: [
    {
      name: "Zero, increment & shift (xor eax, eax; inc eax; shl eax, 4)",
      description:
        "32-bit sequence where INC preserves CF while overwriting ZF/SF/OF/PF/AF and constants fold to 0x10.",
      base: "0x401000",
      hex: "31 c0 40 c1 e0 04",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "EAX = 0x99",
          registers: { EAX: "0x99" },
          memory: [],
        },
      ],
    },
    {
      name: "Byte-swap & mask (bswap eax; shr eax, 16; and eax, 0xff)",
      description:
        "Endian swap followed by bit extraction and known-bits narrowing (134 → 17 RTL ops).",
      base: "0x401000",
      hex: "0f c8 c1 e8 10 25 ff 00 00 00",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "EAX = 0x11223344",
          registers: { EAX: "0x11223344" },
          memory: [],
        },
      ],
    },
    {
      name: "Stack load, add & return (mov eax, [esp+4]; add 0x10; ret)",
      description:
        "Loads a 32-bit cdecl stack argument, adds 0x10, and returns to the saved caller address.",
      base: "0x401000",
      hex: "8b 44 24 04 83 c0 10 c3",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "Arg [esp+4] = 0x20",
          registers: { ESP: "0x10000", EAX: "0" },
          memory: [{ address: "0x10000", hex: "00 20 40 00 20 00 00 00" }],
        },
      ],
    },
  ],

  x86_16: [
    {
      name: "Partial register merge (xor ax, ax; mov al, 0x55; add ax, 0x100)",
      description:
        "8-bit AL merge into 16-bit AX (preserving AH) followed by 16-bit addition.",
      base: "0x1000",
      hex: "31 c0 b0 55 05 00 01",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "AX = 0xffff",
          registers: { AX: "0xffff" },
          memory: [],
        },
      ],
    },
    {
      name: "Real-mode frame epilogue (push bp; mov bp, sp; pop bp; ret)",
      description:
        "16-bit stack frame push/pop/ret with live stack memory stepping.",
      base: "0x1000",
      hex: "55 89 e5 5d c3",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "SP = 0x8000, BP = 0x1234",
          registers: { SP: "0x8000", BP: "0x1234" },
          memory: [{ address: "0x8000", hex: "00 20" }],
        },
      ],
    },
  ],

  aarch64: [
    {
      name: "Dead NZCV & branch fusion (adds; subs; b.eq)",
      description:
        "ADDS writes NZCV, then SUBS immediately overwrites them before B.EQ reads Z — DCE removes ADDS flags and fuses SUBS + B.EQ.",
      base: "0x401000",
      hex: "20 00 02 ab 03 28 00 f1 40 00 00 54",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "Branch taken (X1+X2 = 10)",
          registers: { X1: "6", X2: "4" },
          memory: [],
        },
        {
          label: "Not taken (X1+X2 = 15)",
          registers: { X1: "10", X2: "5" },
          memory: [],
        },
      ],
    },
    {
      name: "Branchless max (cmp x0, x1; csel x2, x0, x1, gt)",
      description:
        "Flag-driven conditional select (CSEL) fusing signed comparison predicates into a Select node.",
      base: "0x401000",
      hex: "1f 00 01 eb 02 c0 81 9a",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "X0 > X1 (50 vs 12)",
          registers: { X0: "50", X1: "12" },
          memory: [],
        },
        {
          label: "X0 ≤ X1 (5 vs 12)",
          registers: { X0: "5", X1: "12" },
          memory: [],
        },
      ],
    },
    {
      name: "Triangular sum loop (add x1, x1, x0; sub x0, #1; cbnz)",
      description:
        "Flagless AArch64 loop accumulating X1 = X0 + (X0-1) + … + 1 via CBNZ back-edge.",
      base: "0x401000",
      hex: "21 00 00 8b 00 04 00 d1 c0 ff ff b5",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "Sum 1..4 = 10",
          registers: { X0: "4", X1: "0" },
          memory: [],
        },
        {
          label: "Sum 1..6 = 21",
          registers: { X0: "6", X1: "0" },
          memory: [],
        },
      ],
    },
    {
      name: "Multiply-add & byte reverse (madd x0, x1, x2, x3; rev x0, x0)",
      description:
        "64-bit fused multiply-add flowing directly into 64-bit endian byte reversal.",
      base: "0x401000",
      hex: "20 0c 02 9b 00 0c c0 da",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "6 * 7 + 0x100 → bswap",
          registers: { X1: "6", X2: "7", X3: "0x100" },
          memory: [],
        },
      ],
    },
    {
      name: "Movz, adds & constant branch (movz #0x1234; adds #1; b.eq)",
      description:
        "Constant propagation folds X0 = 0x1235 and resolves B.EQ statically.",
      base: "0x401000",
      hex: "80 46 82 d2 00 04 00 b1 40 00 00 54",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "Default",
          registers: { X0: "0" },
          memory: [],
        },
      ],
    },
    {
      name: "Bitfield extract & AddZero (ubfx x0, x1, #4, #8; add #0)",
      description:
        "UBFX narrows X0 to 8 bits (upper 56 bits known zero) and AddZero folds away.",
      base: "0x401000",
      hex: "20 2c 44 d3 00 00 00 91",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "X1 = 0xabcde420",
          registers: { X1: "0xabcde420" },
          memory: [],
        },
      ],
    },
    {
      name: "Mask W0 & shift left (and w0, w1, #0xff; lsl x0, x0, #3)",
      description:
        "32-bit W0 write zero-extends X0, then shifts left by 3 bits.",
      base: "0x401000",
      hex: "20 1c 00 12 00 f0 7d d3",
      defaultExitLiveness: "ignore_flags",
      statePresets: [
        {
          label: "X1 = 0xffffffff00000105",
          registers: { X1: "0xffffffff00000105" },
          memory: [],
        },
      ],
    },
  ],

  evm: [
    {
      name: "Conditional JUMPI CFG (CALLDATASIZE; EQ; JUMPI; JUMPDEST)",
      description:
        "2-path EVM CFG: toggle calldatasize = 0 vs 32 to step taken JUMPI vs fallthrough STOP.",
      base: "0x0",
      hex: "36 60 00 14 60 08 57 00 5b 60 2a 00",
      defaultExitLiveness: "all_written",
      statePresets: [
        {
          label: "Taken (calldatasize = 0)",
          registers: { calldatasize: "0" },
          memory: [],
        },
        {
          label: "Fallthrough (calldatasize = 32)",
          registers: { calldatasize: "32" },
          memory: [],
        },
      ],
    },
    {
      name: "Memory roundtrip (MSTORE; MLOAD; ADD; STOP)",
      description:
        "Stores 0x2a to EVM linear memory, reloads via MLOAD, increments by 1, and halts.",
      base: "0x0",
      hex: "60 2a 60 00 52 60 00 51 60 01 01 00",
      defaultExitLiveness: "all_written",
      statePresets: [
        {
          label: "Empty EVM state",
          registers: {},
          memory: [],
        },
      ],
    },
    {
      name: "256-bit byte extract (CALLVALUE; PUSH1 8; SHR; AND 0xff)",
      description:
        "Right-shifts 256-bit CALLVALUE by 8 bits and masks low byte (upper 248 bits known zero).",
      base: "0x0",
      hex: "34 60 08 1c 60 ff 16 00",
      defaultExitLiveness: "all_written",
      statePresets: [
        {
          label: "callvalue = 0x123456",
          registers: { callvalue: "0x123456" },
          memory: [],
        },
      ],
    },
    {
      name: "Push, add, MSTORE & STOP (5 + 7 → mem[0])",
      description:
        "256-bit stack arithmetic flowing into EVM linear memory MSTORE.",
      base: "0x0",
      hex: "60 05 60 07 01 60 00 52 00",
      defaultExitLiveness: "all_written",
      statePresets: [
        {
          label: "Empty EVM state",
          registers: {},
          memory: [],
        },
      ],
    },
    {
      name: "Callvalue mask to memory (PUSH1 0xff; CALLVALUE; AND; MSTORE)",
      description:
        "Masks 256-bit CALLVALUE to low 8 bits and writes to linear memory offset 0.",
      base: "0x0",
      hex: "60 ff 34 16 60 00 52 00",
      defaultExitLiveness: "all_written",
      statePresets: [
        {
          label: "callvalue = 0x123456",
          registers: { callvalue: "0x123456" },
          memory: [],
        },
      ],
    },
  ],

  wasm: [
    {
      name: "Signed division & traps (local.get 0; local.get 1; i32.div_s)",
      description:
        "Explicit WebAssembly trap guards for divide-by-zero and INT32_MIN / -1 overflow.",
      base: "0x0",
      hex: "20 00 20 01 6d 0b",
      defaultExitLiveness: "all_written",
      statePresets: [
        {
          label: "Normal (42 / 7 = 6)",
          registers: { local0: "42", local1: "7" },
          memory: [],
        },
        {
          label: "Trap: div by zero",
          registers: { local0: "42", local1: "0" },
          memory: [],
        },
        {
          label: "Trap: signed overflow",
          registers: { local0: "0x80000000", local1: "0xffffffff" },
          memory: [],
        },
      ],
    },
    {
      name: "Structured if / else (local.get 0 ? 10 : 20)",
      description:
        "Multi-block WebAssembly structured control flow returning 10 or 20 on stack0.",
      base: "0x0",
      hex: "20 00 04 7f 41 0a 05 41 14 0b 0b",
      defaultExitLiveness: "all_written",
      statePresets: [
        {
          label: "True branch (local0 = 1 → 10)",
          registers: { local0: "1" },
          memory: [],
        },
        {
          label: "False branch (local0 = 0 → 20)",
          registers: { local0: "0" },
          memory: [],
        },
      ],
    },
    {
      name: "Rotate left & sign-extend (i32.rotl 8; i32.extend8_s)",
      description:
        "Rotates top byte into bit 7 and sign-extends low 8 bits to 32-bit two's complement.",
      base: "0x0",
      hex: "20 00 41 08 77 c0 0b",
      defaultExitLiveness: "all_written",
      statePresets: [
        {
          label: "Negative low byte (→ -128)",
          registers: { local0: "0x80000001" },
          memory: [],
        },
        {
          label: "Positive low byte (→ 0x42)",
          registers: { local0: "0x42000001" },
          memory: [],
        },
      ],
    },
    {
      name: "Stack add & AddZero fold (local.get 0 + local.get 1 + 0)",
      description:
        "Cross-instruction stack-slot flow with AddZero algebraic folding.",
      base: "0x0",
      hex: "20 00 20 01 6a 41 00 6a 0b",
      defaultExitLiveness: "all_written",
      statePresets: [
        {
          label: "40 + 2 = 42",
          registers: { local0: "40", local1: "2" },
          memory: [],
        },
      ],
    },
    {
      name: "Full .wasm module (param i32 → mask 0xff + add 0)",
      description:
        "Complete WebAssembly binary module demonstrating bitmask known-bits + AddZero folding.",
      base: "0x0",
      hex: "00 61 73 6d 01 00 00 00 01 06 01 60 01 7f 01 7f 03 02 01 00 05 03 01 00 01 07 05 01 01 66 00 00 0a 0d 01 0b 00 20 00 41 ff 01 71 41 00 6a 0b",
      defaultExitLiveness: "all_written",
      statePresets: [
        {
          label: "local0 = 0x123456",
          registers: { local0: "0x123456" },
          memory: [],
        },
      ],
    },
  ],
};
