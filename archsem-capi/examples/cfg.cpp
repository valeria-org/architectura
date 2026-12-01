// Discover and lift a small function's CFG from an in-memory image.
//
// The image is a fixed x86-64 snippet:
//
//   0x1000  test edi, edi
//   0x1002  je   0x1009
//   0x1004  mov  eax, 1
//   0x1009  ret             (reached from both paths; see the listing)
//
// It prints each block, its instructions, and its terminator's targets.

#include "archsem.hpp"

#include <cstdint>
#include <iostream>

int main() {
    const std::uint8_t image[] = {
        0x85, 0xff,                   // test edi, edi
        0x74, 0x05,                   // je +5
        0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
        0xc3,                         // ret
    };
    const std::uint64_t base = 0x1000;

    try {
        archsem::Lifter lifter(archsem::Arch::X86_64, {/*optimize=*/true});
        archsem::Function function = lifter.lift_function(image, base, base);
        std::cout << "complete: " << (function.complete() ? "yes" : "no") << '\n';
        for (archsem::Block block : function.blocks()) {
            std::cout << "block " << block.id() << " @ 0x" << std::hex << block.start_address()
                      << std::dec << (block.id() == function.entry_block() ? " (entry)" : "")
                      << '\n';
            for (archsem::FragmentRef fragment : block.fragments())
                std::cout << "  " << fragment.disassembly() << "  (" << fragment.nodes().size()
                          << " nodes)\n";
            archsem::Terminator terminator = block.terminator();
            std::cout << "  " << archsem::to_string(terminator.kind());
            for (archsem::CfgTarget target : terminator.targets()) {
                if (auto id = target.block()) std::cout << " block" << *id;
                else if (auto address = target.address())
                    std::cout << " 0x" << std::hex << *address << std::dec;
                else std::cout << " <indirect>";
            }
            std::cout << '\n';
        }
    } catch (const archsem::Error &error) {
        std::cerr << archsem::to_string(error.status()) << ": " << error.what() << '\n';
        return 1;
    }
    return 0;
}
