// End-to-end check of archsem.hpp against the built library.
// Run by tests/header.rs and by CMake's ctest.

#include "archsem.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::cerr << __FILE__ << ':' << __LINE__ << ": check failed: " #cond << '\n'; \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

namespace {

std::vector<std::string> registers(const archsem::FragmentRef &fragment, archsem::NodeKind kind) {
    std::vector<std::string> names;
    for (archsem::Node node : fragment.nodes())
        if (node.kind() == kind) names.emplace_back(node.reg().name());
    return names;
}

bool contains(const std::vector<std::string> &names, std::string_view name) {
    return std::find(names.begin(), names.end(), name) != names.end();
}

void x86_add() {
    archsem::Lifter lifter(archsem::Arch::X86_64);
    archsem::Fragment add = lifter.lift({0x48, 0x01, 0xd8, 0x90}, 0x401000);
    CHECK(add.address() == 0x401000u);
    CHECK(add.length() == 3);
    CHECK(add.mnemonic() == "ADD");
    CHECK(add.disassembly() == "add rax,rbx");

    std::vector<std::string> reads = registers(add, archsem::NodeKind::ReadReg);
    CHECK(contains(reads, "rax") && contains(reads, "rbx"));
    std::vector<std::string> writes = registers(add, archsem::NodeKind::WriteReg);
    for (const char *flag : {"rax", "cf", "zf", "sf", "of", "pf"}) CHECK(contains(writes, flag));

    // Follow the written value of RAX back to an add of the two reads.
    std::optional<archsem::ValueId> rax_value;
    for (archsem::Node node : add.nodes())
        if (node.kind() == archsem::NodeKind::WriteReg && node.reg().name() == "rax")
            rax_value = node.input(0);
    CHECK(rax_value.has_value());
    bool found = false;
    for (archsem::Node node : add.nodes()) {
        if (node.output() == rax_value) {
            CHECK(node.kind() == archsem::NodeKind::BinOp);
            CHECK(node.binop() == archsem::BinOp::Add);
            CHECK(node.op_name() == "Add");
            CHECK(node.bits() == 64);
            CHECK(node.inputs().size() == 2);
            CHECK(add.bits_of(*rax_value) == 64);
            found = true;
        }
    }
    CHECK(found);

    archsem::Control control = add.control();
    CHECK(control.kind() == archsem::ControlKind::Fallthrough);
    CHECK(control.successors().size() == 1);
    CHECK(control.successors()[0].destination() == archsem::Destination::NextInstruction);
    CHECK(control.successors()[0].address() == 0x401003u);

    CHECK(add.text().find("add rax,rbx") != std::string_view::npos);
    std::string_view json = add.json();
    CHECK(!json.empty() && json.front() == '{');
}

void x86_control() {
    archsem::Lifter lifter(archsem::Arch::X86_64);

    archsem::Fragment jne = lifter.lift({0x75, 0x05}, 0x1000);
    archsem::Control branch = jne.control();
    CHECK(branch.kind() == archsem::ControlKind::Branch);
    auto taken = branch.successor(archsem::SuccessorRole::Taken);
    auto not_taken = branch.successor(archsem::SuccessorRole::NotTaken);
    CHECK(taken && not_taken);
    CHECK(taken->address() == 0x1007u);
    CHECK(not_taken->address() == 0x1002u);
    CHECK(taken->guard() == archsem::Guard::When);
    CHECK(jne.bits_of(taken->guard_value()) == 1);

    archsem::Fragment jmp = lifter.lift({0xff, 0xe0}, 0x1000);  // jmp rax
    CHECK(jmp.control().kind() == archsem::ControlKind::Jump);
    CHECK(jmp.control().successors()[0].target_value().has_value());

    archsem::Fragment call = lifter.lift({0xe8, 0x10, 0x00, 0x00, 0x00}, 0x2000);
    CHECK(call.control().kind() == archsem::ControlKind::Call);
    CHECK(call.control().successor(archsem::SuccessorRole::CallTarget)->address() == 0x2015u);
    bool stores_return_address = false;
    for (archsem::Node node : call.nodes())
        if (node.kind() == archsem::NodeKind::Store) {
            CHECK(node.memory().data_bits() == 64);
            CHECK(node.memory().space() == archsem::AddressSpace::Data);
            CHECK(!node.memory().detail().empty());
            stores_return_address = true;
        }
    CHECK(stores_return_address);
}

void failures() {
    archsem::Lifter lifter(archsem::Arch::X86_64);
    archsem::Fragment rdmsrlist = lifter.lift({0xf2, 0x0f, 0x01, 0xc6}, 0);
    CHECK(rdmsrlist.control().kind() == archsem::ControlKind::Repeat);

    bool threw = false;
    try {
        lifter.lift({0x0f}, 0);
    } catch (const archsem::Error &error) {
        threw = error.status() == archsem::Status::DecodeFailed;
    }
    CHECK(threw);

    threw = false;
    try {
        archsem::Lifter bad(static_cast<archsem::Arch>(42));
    } catch (const archsem::Error &error) {
        threw = error.status() == archsem::Status::InvalidArgument;
    }
    CHECK(threw);
}

void aarch64() {
    archsem::Lifter lifter(archsem::Arch::AArch64);
    // cbz x3, +8
    archsem::Fragment cbz = lifter.lift({0x43, 0x00, 0x00, 0xb4}, 0x4000);
    CHECK(cbz.mnemonic() == "CBZ");
    CHECK(registers(cbz, archsem::NodeKind::ReadReg) == std::vector<std::string>{"x3"});
    CHECK(cbz.control().successor(archsem::SuccessorRole::Taken)->address() == 0x4008u);

    // add x0, x1, x2 with the optimizer on.
    archsem::Lifter optimizing(archsem::Arch::AArch64, {/*optimize=*/true});
    archsem::Fragment add = optimizing.lift({0x20, 0x00, 0x02, 0x8b}, 0x4000);
    CHECK(registers(add, archsem::NodeKind::WriteReg) == std::vector<std::string>{"x0"});
    CHECK(add.aarch64_native_fp() == nullptr);
    auto frintx = lifter.lift({0x20, 0x40, 0x27, 0x1e}, 0x4004);
    const auto *fp = frintx.aarch64_native_fp();
    CHECK(fp && std::string_view(fp->operation) == "FRINTX");
    CHECK(fp && fp->encoding == 0x1e274020u && fp->fpcr_mask == 0x03c09107u);
}

void function_cfg() {
    const std::uint8_t image[] = {
        0x85, 0xff,                   // test edi, edi
        0x74, 0x05,                   // je +5
        0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
        0xc3,                         // ret
    };
    archsem::Lifter lifter(archsem::Arch::X86_64);
    archsem::Function function = lifter.lift_function(image, 0x1000, 0x1000);
    CHECK(function.complete());
    CHECK(function.entry().start_address() == 0x1000u);

    std::size_t branches = 0, returns = 0;
    for (archsem::Block block : function.blocks()) {
        CHECK(!block.fragments().empty());
        archsem::Terminator terminator = block.terminator();
        if (terminator.kind() == archsem::TerminatorKind::Branch) {
            ++branches;
            CHECK(terminator.targets().size() == 2);
            auto condition = terminator.condition();
            CHECK(condition.has_value());
            CHECK(block.fragment(*condition).bits_of(condition->value) == 1);
            for (archsem::CfgTarget target : terminator.targets())
                CHECK(target.block() && function.block(*target.block()));
        }
        if (terminator.kind() == archsem::TerminatorKind::Return) ++returns;
    }
    CHECK(branches == 1);
    CHECK(returns == 1);

    // A truncated opcode stops discovery after the NOP. keep_partial returns
    // the snapshot of the decoded prefix.
    const std::uint8_t bad[] = {0x90, 0x0f};
    archsem::Result<archsem::Function> partial =
        lifter.try_lift_function(bad, 0x2000, 0x2000, /*keep_partial=*/true);
    CHECK(partial.status == archsem::Status::DecodeFailed);
    CHECK(partial.value.has_value() && !partial.value->complete());
}

void options() {
    std::vector<std::string_view> names = archsem::extensions(archsem::Arch::X86_64);
    CHECK(std::find(names.begin(), names.end(), "avx") != names.end());

    archsem::LifterOptions sse_only;
    sse_only.extensions = std::vector<std::string>{"sse2"};
    archsem::Lifter restricted(archsem::Arch::X86_64, sse_only);
    const std::uint8_t vaddps[] = {0xc5, 0xf4, 0x58, 0xc2};
    CHECK(restricted.try_lift(vaddps, 0).status == archsem::Status::DecodeFailed);
    CHECK(archsem::Lifter(archsem::Arch::X86_64).try_lift(vaddps, 0).ok());

    // A sparse address space behind a reader: jmp 0x5000 ... ret.
    const std::uint8_t at_1000[] = {0xe9, 0xfb, 0x3f, 0x00, 0x00};
    const std::uint8_t at_5000[] = {0xc3};
    auto region = [&](std::uint64_t address, std::uint8_t *out, std::size_t len) {
        auto copy = [&](std::uint64_t base, const std::uint8_t *bytes, std::size_t size) {
            if (address < base || address + len > base + size) return false;
            std::copy_n(bytes + (address - base), len, out);
            return true;
        };
        return copy(0x1000, at_1000, sizeof at_1000) || copy(0x5000, at_5000, sizeof at_5000);
    };
    archsem::Lifter lifter(archsem::Arch::X86_64);
    archsem::Function function = lifter.discover(archsem::Image::reader(region), 0x1000);
    CHECK(function.blocks().size() == 2);

    archsem::DiscoveryOptions scoped;
    scoped.scope = std::make_pair(0x1000, 0x2000);
    archsem::Function exit = lifter.discover(archsem::Image::reader(region), 0x1000, scoped);
    CHECK(exit.blocks().size() == 1);
    CHECK(exit.entry().terminator().targets()[0].address() == 0x5000u);

    // A throwing reader's exception reaches the caller.
    bool rethrown = false;
    try {
        lifter.discover(archsem::Image::reader([](std::uint64_t, std::uint8_t *, std::size_t)
                                                   -> bool { throw std::runtime_error("io"); }),
                        0x1000);
    } catch (const std::runtime_error &error) {
        rethrown = std::string_view(error.what()) == "io";
    }
    CHECK(rethrown);

    // Additional entries reach code no edge does.
    const std::uint8_t code[] = {0xc3, 0x90, 0xc3};
    archsem::DiscoveryOptions extra;
    extra.additional_entries = {0x101};
    archsem::Function both = lifter.discover(archsem::Image::buffer(code, 0x100), 0x100, extra);
    CHECK(std::any_of(both.blocks().begin(), both.blocks().end(),
                      [](archsem::Block block) { return block.start_address() == 0x101; }));
}

void machine() {
    archsem::Lifter lifter(archsem::Arch::X86_64);
    archsem::Machine m(archsem::Arch::X86_64);
    const std::uint64_t ret = 0xdead0000;
    m.set("rsp", 0x8000);
    m.set("rax", 99);
    m.write(0x8000, std::array<std::uint64_t, 1>{ret});
    const std::uint8_t sum[] = {
        0xb9, 0x05, 0x00, 0x00, 0x00, // mov ecx, 5
        0x31, 0xc0,                   // xor eax, eax
        0x01, 0xc8,                   // add eax, ecx
        0xff, 0xc9,                   // dec ecx
        0x75, 0xfa,                   // jnz -6
        0xc3,                         // ret
    };
    m.load(0x1000, sum);
    archsem::Machine snapshot = m.clone();
    archsem::ExecutionResult result = m.run(lifter, 1000, {ret});
    CHECK(result.exit == archsem::Exit::Breakpoint);
    CHECK(result.control == archsem::ControlKind::Return);
    CHECK(m.get("rax") == 15);
    CHECK(m.pc() == ret);
    CHECK(snapshot.get("rax") == 99);
    CHECK(snapshot.pc() == 0x1000);

    // Aliasing and effects.
    m.set("rbx", 0x1122334455667788);
    const std::uint8_t mov_bh[] = {0xb7, 0xab}; // mov bh, 0xab
    m.load(0x2000, mov_bh);
    CHECK(m.step(lifter).ok());
    CHECK(m.get("rbx") == 0x112233445566ab88);
    CHECK(m.register_writes().size() == 1);
    CHECK(m.register_writes()[0].reg().name() == "bh");

    // Unmapped memory is reported, and the instruction has no effect.
    const std::uint8_t load[] = {0x48, 0x8b, 0x03}; // mov rax, [rbx]
    m.set("rbx", 0x5000);
    m.load(0x3000, load);
    archsem::ExecutionResult unmapped = m.step(lifter);
    CHECK(unmapped.exit == archsem::Exit::Unmapped && unmapped.address == 0x5000u);
    CHECK(m.get("rax") == 15);

    // Floating point through the host FPU.
    archsem::Machine fp(archsem::Arch::X86_64);
    fp.set("xmm0", {0x3ff8000000000000ull, 0}); // 1.5
    fp.set("xmm1", {0x4002000000000000ull, 0}); // 2.25
    fp.set("mxcsr", 0x1f80);
    fp.set("cr0:64", 0);
    fp.set("cr4:64", 1u << 9); // CR4.OSFXSR enables the legacy SSE instruction.
    const std::uint8_t addsd[] = {0xf2, 0x0f, 0x58, 0xc1};
    fp.load(0x1000, addsd);
    CHECK(fp.step(lifter).exit == archsem::Exit::Boundary);
    fp.set_pc(0x1000);
    fp.set_floating_point(archsem::host_floating_point());
    CHECK(fp.step(lifter).ok());
    CHECK(fp.get("xmm0") == 0x400e000000000000ull); // 3.75
    CHECK(fp.get("mxcsr") == 0x1f80);
    // 1/3 is inexact: MXCSR.PE (bit 5) becomes sticky.
    fp.set("xmm0", {0x3ff0000000000000ull, 0});  // 1.0
    fp.set("xmm1", {0x4008000000000000ull, 0});  // 3.0
    const std::uint8_t divsd[] = {0xf2, 0x0f, 0x5e, 0xc1};
    fp.load(0x2000, divsd);
    CHECK(fp.step(lifter).ok());
    CHECK(fp.get("xmm0") == 0x3fd5555555555555ull);
    CHECK((fp.get("mxcsr") & 0x20) != 0);

    // A throwing handler's exception reaches the caller.
    fp.set_floating_point([](const archsem_fp_request &) -> std::optional<archsem::FpResult> {
        throw std::runtime_error("fp");
    });
    fp.load(0x3000, addsd);
    bool rethrown = false;
    try {
        fp.step(lifter);
    } catch (const std::runtime_error &error) {
        rethrown = std::string_view(error.what()) == "fp";
    }
    CHECK(rethrown);

    // Opaque operations through a handler.
    archsem::Machine cpu(archsem::Arch::X86_64);
    for (const char *reg : {"rax", "rbx", "rcx", "rdx"}) cpu.set(reg, 0);
    std::string seen;
    cpu.set_opaque([&](const archsem::OpaqueCall &call,
                       std::vector<std::vector<std::uint64_t>> &outputs) {
        seen = std::string(call.name);
        if (call.name == "x86.cpuid") {
            CHECK(outputs.size() == 4);
            for (auto &output : outputs) output[0] = 0x47656e75; // "Genu"
        } else {
            CHECK(call.name == "x86.rdpmc" && outputs.size() == 1);
            outputs[0][0] = 0x0123456789abcdefull;
        }
        return true;
    });
    const std::uint8_t cpuid[] = {0x0f, 0xa2};
    cpu.load(0x1000, cpuid);
    archsem::ExecutionResult serialized = cpu.step(lifter);
    const bool fence_rejected = serialized.detail.find("fence contract") != std::string::npos;
    if (serialized.exit != archsem::Exit::Boundary || !fence_rejected)
        std::cerr << "CPUID: " << archsem::to_string(serialized.exit) << ": " << serialized.detail << '\n';
    CHECK(serialized.exit == archsem::Exit::Boundary);
    CHECK(fence_rejected);
    // Admission checks the serializing fence before invoking the CPUID callback.
    CHECK(seen.empty());
    CHECK(cpu.pc() == 0x1000 && cpu.get("ebx") == 0);

    const std::uint8_t rdpmc[] = {0x0f, 0x33};
    cpu.load(0x2000, rdpmc);
    archsem::ExecutionResult counter = cpu.step(lifter);
    if (!counter.ok()) std::cerr << "RDPMC: " << counter.detail << '\n';
    CHECK(counter.ok());
    CHECK(seen == "x86.rdpmc");
    CHECK(cpu.get("rax") == 0x89abcdefu && cpu.get("rdx") == 0x01234567u);

    // Architecturally unspecified values through a handler: AF after XOR.
    archsem::Machine xor_machine(archsem::Arch::X86_64);
    xor_machine.set("rax", 7);
    unsigned unspecified_af = 0;
    unsigned af_policy = 0;
    xor_machine.set_choice([&](const archsem_choice_request &request)
                               -> std::optional<std::vector<std::uint64_t>> {
        if (request.kind == ARCHSEM_CHOICE_KIND_UNSPECIFIED) {
            CHECK(request.domain == ARCHSEM_CHOICE_DOMAIN_ANY && request.bits == 1);
            ++unspecified_af;
            return std::vector<std::uint64_t>{1};
        }
        if (request.kind == ARCHSEM_CHOICE_KIND_IMPLEMENTATION_DEFINED) {
            CHECK(request.bits == 1);
            ++af_policy;
            return std::vector<std::uint64_t>{0};
        }
        return std::nullopt;
    });
    const std::uint8_t xor_eax[] = {0x31, 0xc0};
    xor_machine.load(0x1000, xor_eax);
    archsem::ExecutionResult xored = xor_machine.step(lifter);
    if (!xored.ok()) std::cerr << "XOR: " << xored.detail << '\n';
    CHECK(xored.ok());
    CHECK(xor_machine.get("af") == 1);
    CHECK(unspecified_af == 1 && af_policy == 1);
}

void frontends() {
    const std::uint8_t evm[] = {0x60, 0x04, 0x56, 0x00, 0x5b, 0x60, 0x01, 0x60, 0x02, 0x01, 0x00};
    archsem::Function contract = archsem::lift_evm(evm);
    CHECK(contract.complete());
    bool saw_add = false;
    for (archsem::Block block : contract.blocks())
        for (archsem::FragmentRef fragment : block.fragments())
            saw_add |= fragment.mnemonic() == "ADD";
    CHECK(saw_add);

    const std::uint8_t wasm[] = {
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01, 0x60, 0x01, 0x7f,
        0x01, 0x7f, 0x03, 0x02, 0x01, 0x00, 0x0a, 0x0e, 0x01, 0x0c, 0x00, 0x20, 0x00, 0x04,
        0x7f, 0x41, 0x01, 0x05, 0x41, 0x02, 0x0b, 0x0b,
    };
    archsem::WasmModule wasm_module(wasm);
    CHECK(wasm_module.function_count() == 1 && !wasm_module.is_imported(0));
    archsem::Function wasm_function = wasm_module.lift(0);
    CHECK(wasm_function.complete());
    bool wasm_branch = false;
    for (archsem::Block block : wasm_function.blocks())
        wasm_branch |= block.terminator().kind() == archsem::TerminatorKind::Branch;
    CHECK(wasm_branch);

    // A minimal Lua 5.1 chunk: LOADBOOL R0,true; RETURN. This checks the
    // owning C++ wrapper and the shared CFG surface without a Lua compiler.
    std::vector<std::uint8_t> lua = {0x1b, 'L', 'u', 'a', 0x51, 0, 1, 4, 8, 4, 8, 0};
    auto lua_u32 = [&](std::uint32_t value) {
        for (unsigned i = 0; i < 4; ++i) lua.push_back(static_cast<std::uint8_t>(value >> (i * 8)));
    };
    for (unsigned i = 0; i < 8; ++i) lua.push_back(0); // no source name
    lua_u32(0); lua_u32(0); // first/last source line
    lua.insert(lua.end(), {0, 0, 2, 2}); // upvalues, parameters, vararg, frame size
    lua_u32(2); lua_u32(2u | (1u << 23)); lua_u32(30u | (1u << 23));
    for (unsigned i = 0; i < 5; ++i) lua_u32(0); // constants, children and debug tables
    archsem::LuaModule lua_module(lua);
    CHECK(lua_module.function_count() == 1 && lua_module.root_index() == 0);
    CHECK(lua_module.function_source(0).empty());
    archsem::Function lua_function = lua_module.lift(lua_module.root_index());
    CHECK(lua_function.complete());
    CHECK(!lua_module.try_lift(1));
    CHECK(!lua_module.try_lift_restored_with_header(0, 0, {}));

    // Run it: `if` picks the then-arm for any non-zero i32.
    archsem::Machine wasm_machine = archsem::Machine::for_function(wasm_function, {true, false});
    wasm_machine.set("local0:32", 2);
    CHECK(wasm_machine.run(wasm_function).ok());
    CHECK(wasm_machine.get("stack0:32") == 1);

#ifdef ARCHSEM_CIL_FIXTURE
    std::FILE *file = std::fopen(ARCHSEM_CIL_FIXTURE, "rb");
    CHECK(file != nullptr);
    std::vector<std::uint8_t> image;
    for (int c; (c = std::fgetc(file)) != EOF;) image.push_back(static_cast<std::uint8_t>(c));
    std::fclose(file);
    archsem::CilModule module(image);
    auto id = module.find("NestedFinally");
    CHECK(id.has_value());
    CHECK(module.method_name(*id) == "NestedFinally");
    archsem::Function method = module.lift(*id);
    std::size_t edges = 0;
    for (archsem::Block block : method.blocks()) edges += block.exceptional_edges().size();
    CHECK(edges > 0);
#endif
}

void symbolic() {
#ifdef ARCHSEM_EXPECT_SYMEX
    CHECK(archsem::symex_available() == (ARCHSEM_EXPECT_SYMEX != 0));
#endif
    archsem::Lifter lifter(archsem::Arch::X86_64);
    const std::uint8_t code[] = {0x83, 0xff, 0x05, 0x77, 0x06, 0xb8, 0x01, 0x00, 0x00,
                                 0x00, 0xc3, 0xb8, 0x02, 0x00, 0x00, 0x00, 0xc3};
    archsem::Function function = lifter.lift_function(code, 0x1000, 0x1000);
    if (!archsem::symex_available()) {
        bool threw = false;
        try {
            archsem::symex(function);
        } catch (const archsem::Error &error) {
            threw = error.status() == archsem::Status::Unsupported;
        }
        CHECK(threw);
        return;
    }
    archsem::SymexOptions options;
    options.memory = archsem::SymMemory::Symbolic;
    options.registers = {{"rsp", {0x8000}}};
    archsem::SymbolicReport report = archsem::symex(function, options);
    CHECK(report.paths().size() == 2);
    std::vector<std::uint64_t> results;
    for (const archsem_sym_path &path : report.paths()) {
        CHECK(static_cast<archsem::PathExit>(path.exit) == archsem::PathExit::Return);
        auto rax = report.value(path, "rax");
        CHECK(rax && rax->constant());
        results.push_back(*rax->constant());
        CHECK(path.constraint_count > 0);
        CHECK(report.text(path.constraints[0]).find("rdi") != std::string_view::npos);
    }
    std::sort(results.begin(), results.end());
    CHECK((results == std::vector<std::uint64_t>{1, 2}));
}

void analyses() {
    archsem::Lifter lifter(archsem::Arch::X86_64);
    archsem::Fragment add = lifter.lift({0x48, 0x01, 0xd8}, 0x1000);
    CHECK(!add.dependencies().empty());
    std::uint32_t rax_write = 0;
    for (std::uint32_t i = 0; i < add.nodes().size(); ++i)
        if (add.nodes()[i].kind() == archsem::NodeKind::WriteReg &&
            add.nodes()[i].reg().name() == "rax")
            rax_write = i;
    archsem::FragmentRef::Slice value_slice = add.backward_slice({rax_write}, {}, ARCHSEM_SLICE_VALUE);
    std::size_t reads = 0;
    for (std::uint32_t i = 0; i < add.nodes().size(); ++i)
        if (value_slice.nodes[i] && add.nodes()[i].kind() == archsem::NodeKind::ReadReg) ++reads;
    CHECK(reads == 2);
    CHECK(add.fingerprint() == lifter.lift({0x48, 0x01, 0xd8}, 0x5000).fingerprint());
    archsem::InstanceKey key{"intel-sdm", 202607, std::nullopt};
    CHECK(add.instance_fingerprint(key) == lifter.lift({0x48, 0x01, 0xd8}, 0x1000).instance_fingerprint(key));
    CHECK(add.instance_fingerprint(key) != lifter.lift({0x48, 0x01, 0xd8}, 0x5000).instance_fingerprint(key));
    archsem::InstanceKey epoch = key;
    epoch.code_epoch = std::vector<std::uint8_t>{};
    CHECK(add.instance_fingerprint(key) != add.instance_fingerprint(epoch));

    const std::uint8_t code[] = {0xb8, 0x01, 0x00, 0x00, 0x00, 0x83, 0xff, 0x05,
                                 0x77, 0x05, 0xb8, 0x02, 0x00, 0x00, 0x00, 0xc3};
    archsem::Function function = lifter.lift_function(code, 0x1000, 0x1000);
    archsem::RegisterSsa ssa = function.register_ssa();
    bool rax_phi = false;
    for (const archsem_ssa_phi &phi : ssa.phis())
        rax_phi |= archsem::detail::view(ssa.values()[phi.output].reg.name) == "rax" &&
                   phi.input_count == 2;
    CHECK(rax_phi);
    function.fingerprint();

    // cmp edi, 5 ; ja skip ; mov [rsi], eax ; skip: mov eax, [rdx] ; ret
    const std::uint8_t stores[] = {0x83, 0xff, 0x05, 0x77, 0x02, 0x89, 0x06, 0x8b, 0x02, 0xc3};
    archsem::Function join = lifter.lift_function(stores, 0x1000, 0x1000);
    CHECK(join.instance_fingerprint(key) == join.instance_fingerprint(key));
    archsem::MemorySsa memory = join.memory_ssa();
    CHECK(!memory.partitioned());
    CHECK(memory.classes().size() == 1);
    bool load_reads_phi = false;
    for (const archsem_memory_state &state : memory.states())
        load_reads_phi |= state.point == ARCHSEM_MEMORY_AT_READ &&
                          memory.values()[state.value].def == ARCHSEM_MEMORY_DEF_PHI;
    CHECK(load_reads_phi);

    archsem::MemoryPartition partition;
    partition.label = "rsi-is-private";
    partition.classes = {1, 2};
    partition.classify = [](const archsem_memory_request_event &event) {
        return std::vector<std::uint32_t>{event.kind == ARCHSEM_MEMORY_REQUEST_STORE ? 1u : 2u};
    };
    archsem::MemorySsa split = join.memory_ssa(partition);
    CHECK(split.label() == "rsi-is-private");
    CHECK(split.phis().size() == 0 || split.phis()[0].class_id == 1);
    for (const archsem_memory_state &state : split.states())
        if (state.point == ARCHSEM_MEMORY_AT_READ)
            CHECK(state.class_id == 2 && split.values()[state.value].def == ARCHSEM_MEMORY_DEF_ENTRY);

    partition.classify = [](const archsem_memory_request_event &)
        -> std::vector<std::uint32_t> { throw std::runtime_error("classifier"); };
    bool rethrown = false;
    try {
        join.memory_ssa(partition);
    } catch (const std::runtime_error &error) {
        rethrown = std::string_view(error.what()) == "classifier";
    }
    CHECK(rethrown);
}

void segmentation() {
    // mov eax, [ebx] under the architectural model: protected-mode address
    // formation checks DS and raises #GP(0) through a TRAP_IF whose error
    // code is a value.
    archsem::LifterOptions architectural;
    architectural.segmentation = archsem::Segmentation::Architectural;
    archsem::Lifter lifter(archsem::Arch::X86_32, architectural);
    const std::uint8_t mov_eax_ebx[] = {0x8b, 0x03};
    archsem::Fragment fragment = lifter.lift(mov_eax_ebx, 0x1000);
    std::size_t coded = 0;
    for (archsem::Node node : fragment.nodes()) {
        if (node.kind() != archsem::NodeKind::TrapIf || !node.error_code()) continue;
        ++coded;
        CHECK(node.inputs().size() == 2 && node.input(1) == *node.error_code());
        CHECK(fragment.bits_of(*node.error_code()) == 32);
    }
    CHECK(coded > 0);

    // Protected mode with every hidden DS cache field zero: the dword at DS:0
    // lies past the zero limit, so the load faults with error code 0.
    archsem::MachineOptions zero;
    zero.zero_registers = true;
    zero.zero_memory = true;
    archsem::Machine m(archsem::Arch::X86_32, zero);
    m.set("cr0:64", 1);
    m.load(0x1000, mov_eax_ebx);
    archsem::ExecutionResult fault = m.step(lifter);
    CHECK(fault.exit == archsem::Exit::Fault && fault.detail == "#GP");
    CHECK(fault.error_code == std::optional<std::uint64_t>(0));
    CHECK(m.pc() == 0x1000);

    // A fault without an error code reports none.
    archsem::Machine flat(archsem::Arch::X86_32, zero);
    const std::uint8_t ud2[] = {0x0f, 0x0b};
    flat.load(0x1000, ud2);
    archsem::ExecutionResult undefined = flat.step(archsem::Lifter(archsem::Arch::X86_32));
    CHECK(undefined.exit == archsem::Exit::Fault && !undefined.error_code);

    // An unknown model is rejected.
    archsem_lifter_options bogus{};
    bogus.struct_size = sizeof bogus;
    bogus.segmentation = 7;
    archsem_lifter *raw = nullptr;
    archsem_error *error = nullptr;
    CHECK(archsem_lifter_new_with_options(ARCHSEM_ARCH_X86_32, &bogus, &raw, &error) ==
          ARCHSEM_STATUS_INVALID_ARGUMENT);
    CHECK(raw == nullptr);
    archsem_error_free(error);
}

void threads() {
    // One lifter, many threads.
    archsem::Lifter lifter(archsem::Arch::X86_64);
    std::vector<std::thread> workers;
    std::array<bool, 8> ok{};
    for (std::size_t i = 0; i < ok.size(); ++i)
        workers.emplace_back([&, i] {
            for (int round = 0; round < 50; ++round) {
                archsem::Fragment add = lifter.lift({0x48, 0x01, 0xd8}, 0x1000 + round);
                if (add.length() != 3) return;
            }
            ok[i] = true;
        });
    for (std::thread &worker : workers) worker.join();
    CHECK(std::all_of(ok.begin(), ok.end(), [](bool b) { return b; }));
}

std::size_t flag_writes(const archsem::Function &function) {
    std::size_t count = 0;
    for (archsem::Block block : function.blocks())
        for (archsem::FragmentRef fragment : block.fragments())
            for (archsem::Node node : fragment.nodes())
                if (node.kind() == archsem::NodeKind::WriteReg &&
                    node.reg().role() == archsem::RegisterRole::Flag)
                    ++count;
    return count;
}

void optimization() {
    CHECK(archsem::abi_current());
    // cmp rdi, rsi ; jl L ; add rax, rbx ; ret ; L: sub rax, 1 ; ret
    const std::uint8_t chain[] = {0x48, 0x39, 0xf7, 0x7c, 0x04, 0x48, 0x01,
                                  0xd8, 0xc3, 0x48, 0x83, 0xe8, 0x01, 0xc3};
    archsem::Lifter plain(archsem::Arch::X86_64);
    archsem::Function raw = plain.lift_function(chain, 0x1000, 0x1000);
    CHECK(flag_writes(raw) == 18);
    // Every written register stays live at a return.
    CHECK(flag_writes(raw.optimize()) == 14);
    // Status flags are dead at returns under the ABI; RET's stack load no
    // longer observes them once fault-boundary state is unobserved.
    archsem::OptimizeOptions abi = archsem::OptimizeOptions::abi();
    CHECK(flag_writes(raw.optimize(abi)) == 14);
    abi.assume_fault_state_unobserved();
    CHECK(flag_writes(raw.optimize(abi)) == 2);
    CHECK(flag_writes(raw) == 18);

    archsem::LifterOptions lifter_options;
    lifter_options.optimization = abi;
    archsem::Lifter abi_lifter(archsem::Arch::X86_64, lifter_options);
    CHECK(flag_writes(abi_lifter.lift_function(chain, 0x1000, 0x1000)) == 2);
    archsem::DiscoveryOptions per_call;
    per_call.optimization = abi;
    CHECK(flag_writes(plain.discover(archsem::Image::buffer(chain, 0x1000), 0x1000, per_call)) ==
          2);

    archsem::OptimizeOptions only_rax;
    only_rax.exit_liveness = archsem::ExitLiveness::Explicit;
    only_rax.live_registers.push_back(archsem::RegisterSpec::named("rax"));
    only_rax.assume_fault_state_unobserved();
    CHECK(flag_writes(raw.optimize(only_rax)) == 2);

    archsem::OptimizeOptions per_exit;
    per_exit.roots(archsem::ExitKind::Return,
                   {archsem::ExitRootsKind::AllWrittenExceptStatusFlags, {}})
        .assume_fault_state_unobserved();
    CHECK(flag_writes(raw.optimize(per_exit)) == 2);

    archsem::OptimizeOptions bad;
    bad.exit_liveness = archsem::ExitLiveness::Explicit;
    bad.live_registers.push_back(archsem::RegisterSpec::named("r99"));
    archsem::Result<archsem::Function> refused = raw.try_optimize(bad);
    CHECK(!refused && refused.status == archsem::Status::InvalidArgument);

    archsem::Fragment zero = plain.lift({0x31, 0xc0}, 0x1000); // xor eax, eax
    archsem::OptimizeOptions none;
    none.disabled_fragment_passes = ARCHSEM_FRAGMENT_PASSES_ALL;
    CHECK(zero.optimize(none).nodes().size() == zero.nodes().size());
    archsem::Fragment smaller = zero.optimize();
    CHECK(smaller.nodes().size() < zero.nodes().size());
    CHECK(smaller.mnemonic() == "XOR");

    // Indirect jumps leave the CFG open; optimization still succeeds.
    archsem::Lifter optimizing(archsem::Arch::X86_64, {true});
    const std::uint8_t thunk[] = {0xff, 0x25, 0x10, 0x00, 0x00, 0x00}; // jmp [rip+0x10]
    const std::uint8_t via_rax[] = {0x48, 0x89, 0xf8, 0xff, 0xe0};     // mov rax, rdi ; jmp rax
    CHECK(optimizing.lift_function(thunk, 0x1000, 0x1000).complete());
    CHECK(optimizing.lift_function(via_rax, 0x1000, 0x1000).complete());
}

void register_file() {
    archsem::RegisterFile x86(archsem::Arch::X86_64);
    std::optional<archsem::RegisterInfo> rax = x86.find(std::string("rax"));
    CHECK(rax && rax->is_parent() && rax->reg().bits() == 64);
    for (const char *name : {"al", "ah", "ax", "eax"}) {
        std::optional<archsem::RegisterInfo> view = x86.find(std::string(name));
        CHECK(view && !view->is_parent());
        CHECK(x86.parent(*view) == *rax);
        CHECK(x86.parent_of(view->reg()) == rax);
    }
    CHECK(x86.find(std::string("ah"))->reg().offset() == 8);
    CHECK(x86.stack_pointer()->name() == "rsp");
    CHECK(x86.find(std::string("zf"))->flag() == archsem::CpuFlag::Zero);
    CHECK(x86.find(std::string("zf"))->is_status_flag());
    CHECK(!x86.find(std::string("df"))->is_status_flag());
    CHECK(!x86.find(std::string("nonsense")));

    // Every register a lifted instruction names maps to a parent.
    archsem::Lifter lifter(archsem::Arch::X86_64);
    archsem::Fragment add = lifter.lift({0x48, 0x01, 0xd8}, 0x1000);
    for (archsem::Node node : add.nodes())
        if (node.kind() == archsem::NodeKind::ReadReg || node.kind() == archsem::NodeKind::WriteReg)
            CHECK(x86.parent_of(node.reg()).has_value());

    archsem::RegisterFile arm(archsem::Arch::AArch64);
    CHECK(arm.parent(*arm.find(std::string("w0"))).name() == "x0");
    CHECK(arm.parent(*arm.find(std::string("s1"))).name() == "z1");
    CHECK(arm.stack_pointer()->name() == "sp");
    CHECK(arm.find(std::string("x30"))->is_link_register());
    CHECK(arm.find(std::string("n"))->flag() == archsem::CpuFlag::Sign);
    std::size_t parents = arm.parents().size();
    CHECK(parents > 64 && parents < arm.registers().size());
}

std::vector<archsem::FpInfo> fp_ops(const archsem::FragmentRef &fragment) {
    std::vector<archsem::FpInfo> ops;
    for (std::size_t i = 0; i < fragment.nodes().size(); ++i)
        if (std::optional<archsem::FpInfo> fp = fragment.fp(i)) ops.push_back(*fp);
    return ops;
}

void floating_point() {
    archsem::Lifter x86(archsem::Arch::X86_64);
    // cvttsd2si rax, xmm1
    std::vector<archsem::FpInfo> ops = fp_ops(x86.lift({0xf2, 0x48, 0x0f, 0x2c, 0xc1}, 0x1000));
    CHECK(ops.size() == 1);
    CHECK(ops[0].kind() == archsem::FpKind::ToInteger);
    CHECK(ops[0].rounding() == archsem::Rounding::Zero);
    CHECK(ops[0].is_signed() && ops[0].format() == archsem::FpFormat::F64);
    CHECK(ops[0].status().has_value());
    // ucomisd xmm0, xmm1
    ops = fp_ops(x86.lift({0x66, 0x0f, 0x2e, 0xc1}, 0x1000));
    CHECK(ops.size() == 3 && ops[1].predicate() == archsem::FpCmp::Uno);
    // roundsd xmm0, xmm1, 2
    ops = fp_ops(x86.lift({0x66, 0x0f, 0x3a, 0x0b, 0xc1, 0x02}, 0x1000));
    CHECK(ops.size() == 1 && ops[0].unop() == archsem::FpUnOp::Round);
    CHECK(ops[0].rounding() == archsem::Rounding::Up);

    archsem::Lifter arm(archsem::Arch::AArch64);
    const std::uint8_t fsqrt[] = {0x20, 0xc0, 0x61, 0x1e}; // fsqrt d0, d1
    ops = fp_ops(arm.lift(fsqrt, 0x1000));
    CHECK(ops.size() == 1 && ops[0].unop() == archsem::FpUnOp::Sqrt);
    CHECK(ops[0].rounding() == archsem::Rounding::Dynamic && !ops[0].status());
    archsem::Fragment add = x86.lift({0x48, 0x01, 0xd8}, 0x1000);
    CHECK(fp_ops(add).empty() && !add.fp(1000));
}

void typed_details() {
    archsem::Lifter x86(archsem::Arch::X86_64);
    // cpuid
    archsem::Fragment cpuid = x86.lift({0x0f, 0xa2}, 0x1000);
    bool found = false;
    bool serializing = false;
    for (std::size_t i = 0; i < cpuid.nodes().size(); ++i) {
        if (std::optional<archsem::IntrinsicInfo> info = cpuid.intrinsic(i)) {
            found = true;
            CHECK(info->name() == "x86.cpuid" && info->is_volatile());
            CHECK(info->reason() == archsem::OpaqueReason::ExternalEnvironment);
            CHECK(info->may_fault() == archsem::MayFault::Never);
        }
        if (auto fence = cpuid.fence(i)) {
            CHECK(fence->kind() == archsem::FenceKind::Combined);
            CHECK(fence->completion() == archsem::FenceCompletion::SynchronizeInstructionStream);
            serializing = true;
        }
    }
    CHECK(found && serializing);
    // lock xadd [rdi], eax
    archsem::Fragment xadd = x86.lift({0xf0, 0x0f, 0xc1, 0x07}, 0x1000);
    found = false;
    for (std::size_t i = 0; i < xadd.nodes().size(); ++i)
        if (std::optional<archsem::MemoryAccess> access = xadd.memory_access(i)) {
            found = true;
            CHECK(access->atomicity() == archsem::Atomicity::Atomic);
            CHECK(access->ordering() == archsem::MemoryOrder::SeqCst);
            CHECK(!access->condition());
        }
    CHECK(found);
    // mfence
    archsem::Fragment mfence = x86.lift({0x0f, 0xae, 0xf0}, 0x1000);
    CHECK(mfence.fence(0) && mfence.fence(0)->kind() == archsem::FenceKind::Memory);
    // div rcx
    archsem::Fragment div = x86.lift({0x48, 0xf7, 0xf1}, 0x1000);
    found = false;
    for (std::size_t i = 0; i < div.nodes().size(); ++i)
        if (std::optional<archsem::FaultInfo> fault = div.fault(i)) {
            found = true;
            CHECK(fault->name() == "#DE" && fault->condition().has_value());
            CHECK(fault->trigger() == archsem::FaultTrigger::DivideByZero);
        }
    CHECK(found);
    // rdtsc
    archsem::Fragment rdtsc = x86.lift({0x0f, 0x31}, 0x1000);
    std::size_t choices = 0;
    for (std::size_t i = 0; i < rdtsc.nodes().size(); ++i)
        if (auto choice = rdtsc.choice(i)) {
            ++choices;
            CHECK(choice->kind() == archsem::ChoiceKind::Environment);
            CHECK(choice->domain() == archsem::ChoiceDomain::Any && !choice->correlation());
        }
    CHECK(choices == 1);
}

void canonical_cfg() {
    // mov eax, 1 ; add eax, 2 ; cmp edi, 3 ; jne L ; add eax, 4 ; L: add rax, rax ; ret
    const std::uint8_t diamond[] = {0xb8, 0x01, 0x00, 0x00, 0x00, 0x83, 0xc0,
                                    0x02, 0x83, 0xff, 0x03, 0x75, 0x03, 0x83,
                                    0xc0, 0x04, 0x48, 0x01, 0xc0, 0xc3};
    archsem::Lifter lifter(archsem::Arch::X86_64);
    archsem::Function raw = lifter.lift_function(diamond, 0x1000, 0x1000);
    CHECK(raw.blocks().size() == 7);
    archsem::DiscoveryOptions options;
    options.canonicalize_cfg = true;
    archsem::Function merged = lifter.discover(archsem::Image::buffer(diamond, 0x1000), 0x1000, options);
    CHECK(merged.blocks().size() == 3);
    CHECK(merged.entry_block() == raw.entry_block());
    CHECK(merged.entry().fragments().size() == 4);
    CHECK(raw.canonicalize_cfg().blocks().size() == 3);
    for (archsem::Block block : merged.blocks()) CHECK(raw.block(block.id()).has_value());
}

void bit_facts() {
    archsem::Lifter lifter(archsem::Arch::X86_64);

    // xor eax, eax -> no demanded bits on eax, constant 0 written to rax.
    archsem::Fragment x = lifter.lift({0x31, 0xc0}, 0x1000);
    archsem::BitEffects xe = x.bit_effects();
    for (const archsem_register_read_demand &r : xe.reads()) CHECK(r.demanded_bit_count == 0u);
    bool saw_rax = false;
    for (const archsem_register_write_facts &w : xe.writes()) {
        if (std::string_view(w.reg.name) == "rax") {
            saw_rax = true;
            CHECK(w.limb_count == 1u);
            CHECK(w.known_zero[0] == ~std::uint64_t(0));
            CHECK(w.known_one[0] == 0u);
            CHECK(w.has_unsigned_range != 0u);
            CHECK(w.range_min[0] == 0u && w.range_max[0] == 0u);
        }
    }
    CHECK(saw_rax);

    // add rax, rbx with flags dropped and rax narrowed to low 8 bits.
    archsem::Fragment add = lifter.lift({0x48, 0x01, 0xd8}, 0x1000);
    archsem::BitAnalysis analysis = add.bit_analysis();
    archsem::BitDemand demand = archsem::BitDemand::drop_flags();
    demand.set_register("rax", {0xffu});
    archsem::BitEffects ae = analysis.effects(demand);
    for (const archsem_register_read_demand &r : ae.reads()) {
        if (std::string_view(r.reg.name) == "rax" || std::string_view(r.reg.name) == "rbx") {
            CHECK(r.demanded_bit_count == 8u);
            CHECK(r.demanded[0] == 0xffu);
        }
    }

    // rep movsb via Lifter::repeat_bit_analysis.
    archsem::BitAnalysis rep = lifter.repeat_bit_analysis({0xf3, 0xa4}, 0x2000);
    archsem::BitEffects re = rep.effects();
    CHECK(!re.reads().empty());
    CHECK(!re.writes().empty());
}

}  // namespace

int main() {
    CHECK(archsem::abi_compatible());
    static_assert(ARCHSEM_ABI_VERSION == 4u, "ABI revision 4 adds NODE_PROBE_WRITE");
    static_assert(static_cast<std::uint32_t>(archsem::NodeKind::ProbeWrite) == 30u,
                  "NODE_PROBE_WRITE is 30");
    CHECK(archsem::to_string(archsem::NodeKind::ProbeWrite) == "probe_write");
    x86_add();
    x86_control();
    failures();
    aarch64();
    function_cfg();
    options();
    machine();
    segmentation();
    frontends();
    symbolic();
    analyses();
    threads();
    optimization();
    register_file();
    floating_point();
    typed_details();
    canonical_cfg();
    bit_facts();
    std::cout << "archsem C++ smoke test passed\n";
    return 0;
}
