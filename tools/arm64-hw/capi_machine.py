"""Concrete AArch64 one-step execution through Architectura's public C API."""
import ctypes as c

FLAGS = (b"n", b"z", b"c", b"v")


class Step(c.Structure):
    _fields_ = [("exit", c.c_uint32), ("control", c.c_uint32), ("address", c.c_uint64),
                ("instructions", c.c_uint64), ("detail", c.c_char_p), ("block", c.c_uint32),
                ("has_address", c.c_uint8), ("has_error_code", c.c_uint8),
                ("reserved", c.c_uint8 * 2), ("error_code", c.c_uint64)]


def check_status(status):
    if status != 0:
        raise RuntimeError(f"Architectura returned status {status}")


class Machine:
    def __init__(self, path, *, optimize=False):
        lib = c.CDLL(str(path.resolve()))
        p, pp, q = c.c_void_p, c.POINTER(c.c_void_p), c.c_uint64
        ptr = c.POINTER(q)

        def bind(name, args, result=c.c_int):
            fn = getattr(lib, "archsem_" + name)
            fn.argtypes, fn.restype = args, result
            return fn

        self.free = bind("machine_free", [p], None)
        self.free_lifter = bind("lifter_free", [p], None)
        self.machine, self.lifter = p(), p()
        check_status(bind("machine_new", [c.c_uint32, c.c_uint32, pp, pp])(3, 0, c.byref(self.machine), None))
        check_status(bind("lifter_new", [c.c_uint32, c.c_uint32, pp, pp])(3, int(optimize), c.byref(self.lifter), None))
        self.set_reg = bind("machine_set_register", [p, c.c_char_p, ptr, c.c_size_t, pp])
        self.get_reg = bind("machine_get_register", [p, c.c_char_p, ptr, c.c_size_t, c.POINTER(c.c_uint16), pp])
        self.write = bind("machine_write_memory", [p, q, c.c_char_p, c.c_size_t, pp])
        self.set_pc = bind("machine_set_pc", [p, q], None)
        self.pc = bind("machine_pc", [p], q)
        self.step = bind("machine_step", [p, p, c.POINTER(Step), pp])
        self.bind_arm64 = bind("machine_bind_arm64", [p, c.c_uint16, c.c_uint16, q, c.c_uint8, pp])

    def enable_fixed_simd(self, *, m5=False):
        # Public header feature bits BF16, FP16, FHM, AdvSIMD; permission bit SIMD.
        bits = [16, 26, 51, 52]
        if m5:
            bits.extend([22, 23, 55])  # AFP, EBF16, RPRES
        check_status(self.bind_arm64(self.machine, 128, 128, sum(1 << n for n in bits), 4, None))
        for i in range(3):
            self.set_limbs(f"z{i}".encode(), *([0] * 32))

    def reg(self, name):
        v = c.c_uint64()
        check_status(self.get_reg(self.machine, name, c.byref(v), 1, None, None))
        return v.value

    def read_limbs(self, name, count):
        limbs = (c.c_uint64 * count)()
        check_status(self.get_reg(self.machine, name, limbs, count, None, None))
        return tuple(limbs)

    def set_limbs(self, name, *values):
        limbs = (c.c_uint64 * len(values))(*values)
        check_status(self.set_reg(self.machine, name, limbs, len(values), None))

    def seed_registers(self, inputs):
        for i in range(3):
            self.set_limbs(f"x{i}".encode(), inputs[i])
            self.set_limbs(f"q{i}".encode(), *inputs[3 + i * 2:5 + i * 2])
        for i, flag in enumerate(FLAGS):
            self.set_limbs(flag, (inputs[9] >> (31 - i)) & 1)
        self.set_limbs(b"fpcr", inputs[10])
        self.set_limbs(b"fpsr", inputs[11])

    def nzcv(self):
        return sum(self.reg(flag) << (31 - i) for i, flag in enumerate(FLAGS))

    def load_code(self, pc, data):
        check_status(self.write(self.machine, pc, data, len(data), None))

    def step_one(self):
        step = Step()
        check_status(self.step(self.machine, self.lifter, c.byref(step), None))
        if step.exit != 0 or step.instructions != 1:
            raise ValueError(f"exit={step.exit}, completed={step.instructions}, detail={step.detail!r}")
        return step

    def close(self):
        self.free_lifter(self.lifter)
        self.free(self.machine)
