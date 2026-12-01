// Emulate a small x86-64 function and trace what each instruction writes.
//
// The function computes fib(n) iteratively for n in edi and returns it in
// rax; the harness calls it with a return address it uses as a breakpoint.

#include "archsem.hpp"

#include <array>
#include <cstdint>
#include <iostream>

int main() {
    const std::uint8_t fib[] = {
        0x31, 0xc0,       // xor eax, eax
        0xb9, 0x01, 0x00, 0x00, 0x00, // mov ecx, 1
        0x85, 0xff,       // test edi, edi       loop:
        0x74, 0x0b,       // je done
        0x8d, 0x14, 0x08, // lea edx, [rax+rcx]
        0x89, 0xc8,       // mov eax, ecx
        0x89, 0xd1,       // mov ecx, edx
        0xff, 0xcf,       // dec edi
        0xeb, 0xf1,       // jmp loop
        0xc3,             // ret                 done:
    };
    const std::uint64_t code = 0x401000, stack = 0x7fff0000, caller = 0xdead0000;

    try {
        archsem::Lifter lifter(archsem::Arch::X86_64);
        archsem::Machine machine(archsem::Arch::X86_64);
        machine.load(code, fib);
        machine.set("rsp", stack);
        machine.write(stack, std::array<std::uint64_t, 1>{caller});
        for (const char *reg : {"rax", "rcx", "rdx", "rdi"}) machine.set(reg, 0);
        machine.set("edi", 10);

        for (int step = 0; step < 100; ++step) {
            std::uint64_t pc = machine.pc();
            archsem::ExecutionResult result = machine.step(lifter);
            if (step < 12) {
                std::cout << "0x" << std::hex << pc << std::dec << ":";
                for (archsem::RegisterWrite write : machine.register_writes())
                    if (write.reg().role() == archsem::RegisterRole::Physical)
                        std::cout << ' ' << write.reg().name() << '=' << write.value()[0];
                std::cout << '\n';
            }
            if (!result.ok()) {
                std::cerr << "stopped: " << archsem::to_string(result.exit) << ' '
                          << result.detail << '\n';
                return 1;
            }
            if (machine.pc() == caller) break;
        }
        std::cout << "fib(10) = " << machine.get("rax") << '\n';
    } catch (const archsem::Error &error) {
        std::cerr << archsem::to_string(error.status()) << ": " << error.what() << '\n';
        return 1;
    }
    return 0;
}
