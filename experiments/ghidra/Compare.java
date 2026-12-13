import java.io.*;
import java.nio.file.*;
import java.util.*;

import ghidra.GhidraApplicationLayout;
import ghidra.app.plugin.processors.sleigh.SleighLanguage;
import ghidra.app.util.PseudoInstruction;
import ghidra.framework.Application;
import ghidra.framework.HeadlessGhidraApplicationConfiguration;
import ghidra.pcode.exec.*;
import ghidra.pcode.exec.PcodeArithmetic.Purpose;
import ghidra.pcode.exec.PcodeExecutorStatePiece.Reason;
import ghidra.program.model.address.*;
import ghidra.program.model.lang.*;
import ghidra.program.model.mem.ByteMemBufferImpl;
import ghidra.program.model.pcode.*;
import ghidra.program.util.DefaultLanguageService;

/** APC1 experiment driver. No decompiler injection or per-op JNI. */
public final class Compare {
    private static final int TRIALS = 64;
    private static final PcodeUseropLibrary<byte[]> USEROPS = PcodeUseropLibrary.nil();
    private static final BytesPcodeArithmetic LE = BytesPcodeArithmetic.LITTLE_ENDIAN;
    private final SleighLanguage language;
    private final AddressSpace ram;
    private final AddressSpace[] spaces;
    private final Register[] regs = new Register[36];
    private final Register pc;

    private record Access(boolean read, long offset, int size) {}
    private record Case(long pc, byte[] word, boolean inject, long[] initial, long[] expected,
                        long next, boolean abort, byte[] memory, List<Access> trace,
                        List<PcodeOp> exported, List<PcodeOp> sleigh) {}
    private record Fixture(long base, byte[] memory, List<Case> cases) {}

    private static void check(boolean ok, String detail) {
        if (!ok) {
            throw new AssertionError(detail);
        }
    }

    private Compare() throws Exception {
        Application.initializeApplication(new GhidraApplicationLayout(),
            new HeadlessGhidraApplicationConfiguration());
        language = (SleighLanguage) DefaultLanguageService.getLanguageService()
            .getLanguage(new LanguageID("AARCH64:LE:64:v8A"));
        AddressFactory factory = language.getAddressFactory();
        ram = language.getDefaultSpace();
        spaces = new AddressSpace[] { factory.getConstantSpace(), factory.getRegisterSpace(),
            factory.getUniqueSpace(), ram };
        check(!language.isBigEndian() && ram.getSpaceID() == 433 && ram.getPointerSize() == 8
            && ram.getAddressableUnitSize() == 1, "unexpected language layout");
        pc = register("pc", 0, 8);
        for (int i = 0; i < 31; i++) {
            regs[i] = register("x" + i, 0x4000 + 8 * i, 8);
            register("w" + i, 0x4000 + 8 * i, 4);
        }
        regs[31] = register("sp", 8, 8);
        for (int i = 0; i < 4; i++) {
            regs[32 + i] = register(List.of("NG", "ZR", "CY", "OV").get(i), 0x100 + i, 1);
        }
    }

    private Register register(String name, long offset, int bytes) {
        Register r = language.getRegister(name);
        check(r != null && r.getAddress().getOffset() == offset && r.getMinimumByteSize() == bytes,
            "register layout " + name);
        return r;
    }

    private Varnode node(DataInputStream in) throws IOException {
        int space = in.readUnsignedByte(), bytes = in.readUnsignedByte();
        check(space < spaces.length && bytes > 0 && bytes <= 8, "invalid varnode");
        return new Varnode(spaces[space].getAddress(in.readLong()), bytes);
    }

    private List<PcodeOp> decode(Address at, byte[] word) throws Exception {
        if (Arrays.equals(word, new byte[4])) {
            return null; // Synthetic callback sequence
        }
        var buf = new ByteMemBufferImpl(at, word, false);
        var ctx = new ProcessorContextImpl(language);
        var prototype = language.parse(buf, ctx, false);
        check(prototype.getLength() == word.length, "SLEIGH length");
        var insn = new PseudoInstruction(language.getAddressFactory(), at, prototype, buf, ctx);
        return Arrays.asList(insn.getPcode(false));
    }

    private long decodeNs;

    private Fixture parse(byte[] data) throws Exception {
        DataInputStream in = new DataInputStream(new ByteArrayInputStream(data));
        check(in.readInt() == 0x41504331, "APC1 magic");
        int count = in.readInt();
        check(count > 0 && count <= 1024, "batch limit");
        long base = in.readLong();
        byte[] memory = in.readNBytes(16);
        List<Case> cases = new ArrayList<>();
        for (int i = 0; i < count; i++) {
            long address = in.readLong();
            Address at = ram.getAddress(address);
            check(in.readUnsignedByte() == 4, "instruction length");
            byte[] word = in.readNBytes(4);
            boolean inject = in.readBoolean();
            long[] initial = new long[regs.length], expected = new long[regs.length];
            for (long[] values : List.of(initial, expected)) {
                for (int j = 0; j < values.length; j++) {
                    values[j] = in.readLong();
                }
            }
            long next = in.readLong();
            boolean abort = in.readBoolean();
            byte[] result = in.readNBytes(16);
            List<Access> trace = new ArrayList<>();
            for (int j = in.readUnsignedByte(); j > 0; j--) {
                trace.add(new Access(in.readBoolean(), in.readLong(), in.readUnsignedByte()));
            }
            int size = in.readUnsignedShort();
            check(size <= 1024, "operation limit");
            List<PcodeOp> ops = new ArrayList<>(size);
            for (int j = 0; j < size; j++) {
                int opcode = in.readUnsignedByte();
                boolean output = in.readBoolean();
                int inputs = in.readUnsignedByte();
                check(inputs <= 3, "too many inputs");
                Varnode out = output ? node(in) : null;
                Varnode[] args = new Varnode[inputs];
                for (int k = 0; k < inputs; k++) {
                    args[k] = node(in);
                }
                ops.add(new PcodeOp(at, j, opcode, args, out));
            }
            long start = System.nanoTime();
            List<PcodeOp> sleigh = decode(at, word);
            decodeNs += System.nanoTime() - start;
            cases.add(new Case(address, word, inject, initial, expected, next, abort, result, trace, ops, sleigh));
        }
        check(in.available() == 0, "trailing bytes");
        return new Fixture(base, memory, cases);
    }

    private static final class DataAbort extends RuntimeException {}

    private static final class Executor extends PcodeExecutor<byte[]> {
        final List<Access> accesses = new ArrayList<>();
        final boolean inject;

        Executor(SleighLanguage lang, boolean inject) {
            super(lang, LE, new BytesPcodeExecutorState(lang, PcodeStateCallbacks.NONE), Reason.EXECUTE_READ);
            this.inject = inject;
        }

        private void access(AddressSpace space, byte[] addr, int size, boolean load) {
            check(space == language.getDefaultSpace(), "unexpected memory space");
            accesses.add(new Access(load, LE.toLong(addr, Purpose.INSPECT), size));
            if (inject) {
                throw new DataAbort();
            }
        }

        @Override
        protected void beforeLoad(PcodeOp op, AddressSpace space, byte[] addr, int bytes) {
            access(space, addr, bytes, true);
        }

        @Override
        protected void beforeStore(PcodeOp op, AddressSpace space, byte[] addr, int bytes, byte[] value) {
            access(space, addr, bytes, false);
        }
    }

    private long execute(Fixture f, Case c, List<PcodeOp> code) {
        Executor exec = new Executor(language, c.inject);
        var state = exec.getState();
        for (int i = 0; i < regs.length; i++) {
            state.setVar(regs[i], LE.fromConst(c.initial[i], regs[i].getMinimumByteSize()));
        }
        state.setVar(pc, LE.fromConst(c.pc, 8));
        state.setVar(ram, f.base, f.memory.length, false, f.memory);
        boolean abort = false;
        long start = System.nanoTime();
        PcodeFrame frame = exec.begin(code, Map.of());
        try {
            for (int step = 0; !frame.isFinished(); step++) {
                check(step < 1024, "exhausted step budget");
                exec.step(frame, USEROPS);
            }
        } catch (PcodeExecutionException ex) {
            if (!(ex.getCause() instanceof DataAbort)) {
                throw ex;
            }
            abort = true;
        }
        long elapsed = System.nanoTime() - start;
        long next = abort || frame.isBranch() ? LE.toLong(state.getVar(pc, Reason.INSPECT), Purpose.INSPECT)
            : c.pc + c.word.length;
        check(abort == c.abort, "data abort mismatch");
        check(next == c.next, "next PC " + next + " expected " + c.next);
        check(c.trace.equals(exec.accesses), "trace " + exec.accesses + " expected " + c.trace);
        for (int i = 0; i < regs.length; i++) {
            long actual = LE.toLong(state.getVar(regs[i], Reason.INSPECT), Purpose.INSPECT);
            if (actual != c.expected[i]) {
                throw new AssertionError(regs[i] + " " + actual + " expected " + c.expected[i]);
            }
        }
        check(Arrays.equals(c.memory, state.getVar(ram, f.base, c.memory.length, false, Reason.INSPECT)),
            "memory mismatch");
        return elapsed;
    }

    private long replay(Fixture f, Case c, boolean sleigh) {
        List<PcodeOp> code = sleigh ? c.sleigh : c.exported;
        try {
            return execute(f, c, code);
        } catch (RuntimeException | AssertionError failure) {
            System.err.printf("case=%d bytes=%s injected=%s route=%s%n%s%n",
                f.cases.indexOf(c), HexFormat.of().formatHex(c.word), c.inject,
                sleigh ? "SLEIGH" : "export", code);
            try {
                execute(f, c, code);
            } catch (RuntimeException | AssertionError repeated) {
                failure.addSuppressed(repeated);
            }
            throw failure;
        }
    }

    private void run(Path input) throws Exception {
        check(Files.size(input) <= 1_048_576, "fixture size");
        byte[] data = Files.readAllBytes(input);
        Fixture warmup = parse(data);
        for (int i = 0; i < 8; i++) {
            for (Case c : warmup.cases) {
                replay(warmup, c, false);
                if (c.sleigh != null) {
                    replay(warmup, c, true);
                }
            }
        }
        long reads = 0, parseNs = 0, exportNs = 0, sleighNs = 0, syntheticNs = 0;
        int n = 0, real = 0;
        decodeNs = 0;
        for (int trial = 0; trial < TRIALS; trial++) {
            long start = System.nanoTime();
            data = Files.readAllBytes(input);
            reads += System.nanoTime() - start;
            start = System.nanoTime();
            Fixture f = parse(data);
            parseNs += System.nanoTime() - start;
            for (Case c : f.cases) {
                n++;
                if (c.sleigh != null) {
                    real++;
                    // Alternate the order on the matched machine inputs.
                    long first = replay(f, c, trial % 2 == 0);
                    long second = replay(f, c, trial % 2 != 0);
                    exportNs += trial % 2 == 0 ? second : first;
                    sleighNs += trial % 2 == 0 ? first : second;
                } else {
                    syntheticNs += replay(f, c, false);
                }
            }
        }
        check(real == 40 * TRIALS && n == 56 * TRIALS, "unexpected coverage");
        System.out.printf("batches=%d three_way=%d trials=%d bytes=%d read_ns=%d construct_ns=%d " +
            "sleigh_decode_ns=%d execute_export_ns=%d execute_sleigh_ns=%d synthetic_ns=%d%n", n/TRIALS, real/TRIALS,
            TRIALS, data.length, reads/n, (parseNs-decodeNs)/n, decodeNs/real, exportNs/real, sleighNs/real, syntheticNs/(n-real));
    }

    public static void main(String[] args) throws Exception {
        new Compare().run(Path.of(args[0]));
    }
}
