// Lift one instruction and walk its semantics.
//
//   archsem-lift x86-64 48 01 d8
//   archsem-lift aarch64 20 00 02 8b
//
// Bytes are hex, in memory order. Prints the RTL listing, then the registers
// the instruction reads and writes and its successors.

#include "archsem.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

bool parse_arch(const std::string &name, archsem::Arch &arch) {
    if (name == "x86-64" || name == "x86_64" || name == "amd64") arch = archsem::Arch::X86_64;
    else if (name == "x86-32" || name == "x86") arch = archsem::Arch::X86_32;
    else if (name == "x86-16") arch = archsem::Arch::X86_16;
    else if (name == "aarch64" || name == "arm64") arch = archsem::Arch::AArch64;
    else return false;
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    archsem::Arch arch{};
    if (argc < 3 || !parse_arch(argv[1], arch)) {
        std::cerr << "usage: " << argv[0] << " <x86-64|x86-32|x86-16|aarch64> <hex bytes...>\n";
        return 2;
    }
    std::vector<std::uint8_t> bytes;
    for (int i = 2; i < argc; ++i)
        bytes.push_back(static_cast<std::uint8_t>(std::strtoul(argv[i], nullptr, 16)));

    try {
        archsem::Lifter lifter(arch);
        archsem::Fragment insn = lifter.lift(bytes, 0x1000);
        std::cout << insn.text();

        std::cout << "reads: ";
        for (archsem::Node node : insn.nodes())
            if (node.kind() == archsem::NodeKind::ReadReg) std::cout << node.reg().name() << ' ';
        std::cout << "\nwrites:";
        for (archsem::Node node : insn.nodes())
            if (node.kind() == archsem::NodeKind::WriteReg) std::cout << ' ' << node.reg().name();
        std::cout << "\nmemory:";
        for (archsem::Node node : insn.nodes())
            if (node.is_memory())
                std::cout << ' ' << archsem::to_string(node.kind()) << '.'
                          << node.memory().data_bits();

        archsem::Control control = insn.control();
        std::cout << "\ncontrol: " << archsem::to_string(control.kind()) << '\n';
        for (archsem::Successor successor : control.successors()) {
            std::cout << "  -> ";
            if (auto address = successor.address())
                std::cout << "0x" << std::hex << *address << std::dec;
            else if (auto value = successor.target_value())
                std::cout << "[v" << *value << ']';
            else
                std::cout << successor.detail();
            std::cout << '\n';
        }
    } catch (const archsem::Error &error) {
        std::cerr << archsem::to_string(error.status()) << ": " << error.what() << '\n';
        return 1;
    }
    return 0;
}
