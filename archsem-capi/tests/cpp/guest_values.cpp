#include "archsem.hpp"

#include <cassert>
#include <fstream>
#include <iterator>
#include <iostream>

struct Context {
    std::uint64_t value[2] = {0x7ff8123456789abcULL, 3};
    unsigned calls = 0;
    unsigned fault = ARCHSEM_GUEST_FAULT_LUA_ERROR;
};

static int raise_value(void *opaque, const archsem_guest_service_call *,
                       std::uint64_t *const *, archsem_guest_service_report_v2 *report) {
    auto &context = *static_cast<Context *>(opaque);
    ++context.calls;
    report->effects.fault = context.fault;
    report->effects.fault_class = 1;
    report->fault_bits = 128;
    report->fault_limb_count = 2;
    report->fault_value = context.value;
    return 1;
}

int main(int argc, char **argv) {
    assert(argc == 2);
    std::ifstream input(argv[1], std::ios::binary);
    assert(input);
    std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(input), {}};
    archsem::LuaModule module(bytes);
    auto function = module.lift(module.root_index());
    const auto first = *function.entry().fragments().begin();
    assert(first.address());
    assert(module.function_line(module.root_index(), *first.address()));
    assert(!module.function_line(module.root_index(), *first.address() + 1));
    assert(!module.function_line(UINT32_MAX, *first.address()));
    Context context;
    std::optional<archsem::ExecutionResult> retained;
    {
        auto machine = archsem::Machine::for_function(function, {true, true});
        machine.set_guest_service_handler_v2(raise_value, &context, 0);
        auto result = machine.run(function);
        assert(context.calls == 1);
        assert(result.exit == archsem::Exit::Fault);
        assert(result.detail == "LUA_ERROR");
        assert(!result.error_code);
        assert(result.fault_value && result.fault_value->bits == 128);
        assert(result.fault_value->limbs == std::vector<std::uint64_t>({context.value[0], 3}));
        context.value[0] = 0;
        retained = std::move(result);
        // Both versions remove the same slot; the next boundary has no payload.
        machine.set_guest_service_handler(nullptr, nullptr, 0);
        assert(!machine.run(function).fault_value);
        machine.set_named_guest_service_handler_v2("lua.runtime.vararg.prepare", 0,
                                                   raise_value, &context, 0);
        auto zero_payload_result = machine.run(function);
        assert(zero_payload_result.fault_value && zero_payload_result.fault_value->limbs[0] == 0);
        context.fault = ARCHSEM_GUEST_FAULT_LUA_GC_ERROR;
        auto finalizer_result = machine.run(function);
        assert(finalizer_result.detail == "LUA_GC_ERROR");
        assert(finalizer_result.fault_value && finalizer_result.fault_value->bits == 128);
        assert(finalizer_result.fault_value->limbs == std::vector<std::uint64_t>({0, 3}));
        machine.set_named_guest_service_handler_v2("lua.runtime.vararg.prepare", 0,
                                                   nullptr, nullptr, 0);
    }
    assert(retained->fault_value->limbs[0] == 0x7ff8123456789abcULL);
    assert(retained->fault_value->limbs[1] == 3);
    std::cout << "guest fault values passed\n";
}
