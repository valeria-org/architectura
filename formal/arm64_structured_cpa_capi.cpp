// Check the public flat-machine interface on an AdvSIMD tag-byte crossing.
#include "archsem.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
constexpr std::uint64_t code = 0x4000;
constexpr std::uint64_t base = 0x21ff'ffff'ffff'fffc;
constexpr std::uint64_t first = 0x00ff'ffff'ffff'fffc;
constexpr std::uint64_t tag_mask = 0x00ff'ffff'ffff'ffff;
constexpr std::uint64_t poisoned = 0x0080'0000'0000'0000;
constexpr std::uint64_t updated = 0x2180'0000'0000'0004;
constexpr std::uint64_t data = 0x8877'6655'4433'2211;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void run(bool checked, bool alignment_check, bool big_endian) {
    archsem::Machine machine(archsem::Arch::AArch64, {.zero_registers = true});
    const archsem::Lifter lifter(archsem::Arch::AArch64);
    machine.bind_arm64(2048, 128, 1, 5);
    machine.bind_arm64_memory(big_endian ? 1 : 0, tag_mask, 0, 0, 0);
    machine.bind_arm64_asimd_memory(alignment_check, 0);
    machine.bind_arm64_cpa(2, 1 << 9, checked ? 4 : 0);

    std::vector<std::uint64_t> wide(32);
    wide[0] = data;
    wide[31] = 1ull << 63;
    machine.set("z0", wide);
    require(machine.get_wide("z0") == wide, "2,048-bit Z0 read lost high storage");
    const auto z0 = archsem::RegisterFile(archsem::Arch::AArch64).find("z0");
    require(z0 && machine.get(z0->reg()) == wide, "structural Z0 read lost high storage");
    machine.set("x1", base);
    machine.set("x2", 8);
    machine.load(code, std::array<std::uint32_t, 2>{0x0d828420, 0x0dc28420});
    const auto store = machine.step(lifter);
    if (alignment_check) {
        require(store.exit == archsem::Exit::Fault, "strict alignment did not fault");
        require(machine.get("x1") == base, "faulting store updated X1");
        require(machine.memory_writes().size() == 0, "faulting store published bytes");
        return;
    }
    require(store.ok(), store.detail.c_str());
    require(machine.get("x1") == updated, "post-index AddressAdd used the increment choice");
    const auto writes = machine.memory_writes();
    require(writes.size() == 8, "the split store did not publish eight byte writes");
    const auto second = checked ? poisoned : 0;
    for (std::size_t offset = 0; offset < writes.size(); ++offset) {
        const auto address = offset < 4 ? first + offset : second + offset - 4;
        const auto value_index = big_endian ? 7 - offset : offset;
        require(writes[offset].address() == address, "published write address differs from backing");
        const auto expected = static_cast<std::uint8_t>(data >> (8 * value_index));
        const auto actual = machine.read(address, 1);
        require(actual.size() == 1 && actual[0] == expected, "backing byte order differs");
    }
    machine.set("x1", base);
    machine.set("d0", std::uint64_t{0});
    const auto load = machine.step(lifter);
    require(load.ok(), load.detail.c_str());
    require(machine.get("d0") == data, "split load read the wrong bytes");
    require(machine.get("x1") == updated, "split load did not commit checked writeback");
}
} // namespace

int main() {
    for (bool checked : {false, true}) {
        for (bool alignment_check : {false, true}) {
            for (bool big_endian : {false, true}) run(checked, alignment_check, big_endian);
        }
    }
    std::cout << "8 flat C API structured cases and full-width Z reads matched\n";
}
