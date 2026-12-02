use crate::reference::{
    BitVector, ChoiceEnvironment, EnvironmentError, FloatingPointEnvironment, FloatingPointRequest,
    MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation, OpaqueResult, RegisterEnvironment,
};
use architectura_core::{
    ChoiceContext, ChoiceSpec, FaultKind, MemoryAccessRequest, RegisterDesc, RegisterWritePolicy,
    RoundMode,
};

use super::{LuaRuntime, RuntimeError};

pub(super) fn service_report(
    result: Result<Vec<BitVector>, EnvironmentError>,
) -> Result<OpaqueResult, EnvironmentError> {
    match result {
        Ok(outputs) => Ok(OpaqueResult {
            outputs,
            effects: None,
            fault: None,
        }),
        Err(
            fault @ (EnvironmentError::ArchitecturalFault { .. }
            | EnvironmentError::ArchitecturalValueFault { .. }
            | EnvironmentError::ArchitecturalMemoryFault { .. }),
        ) => Ok(OpaqueResult {
            outputs: vec![],
            effects: None,
            fault: Some(fault),
        }),
        Err(error) => Err(error),
    }
}

#[derive(Clone, Copy)]
pub(super) enum MetamethodResult {
    First,
    Ignore,
    Truthy,
    NotTruthy,
    Concat {
        frame: u64,
        prototype: usize,
        source: u64,
        remaining: usize,
    },
}

pub(super) const LUA_METAMETHOD_PENDING: FaultKind = FaultKind::software("LUA_METAMETHOD_PENDING");

pub(super) struct DeferredMetamethod {
    pub(super) callable: u128,
    pub(super) arguments: Vec<u128>,
    pub(super) result: MetamethodResult,
}

pub(super) struct DeferredScopeClose {
    pub(super) frame: u64,
    pub(super) prototype: usize,
    pub(super) first: usize,
    pub(super) keep_top: bool,
    pub(super) slot: u32,
    pub(super) callable: u128,
    pub(super) arguments: [u128; 2],
    pub(super) previous: Option<super::RunFailureReport>,
}

/// Adds concrete Lua object services to an existing reference environment.
/// Scalar registers/memory, choices and FP retain the host's policies. Object
/// state lives in `runtime.heap`; opaque effect logs conservatively retain an
/// external-state boundary rather than claiming a complete replay delta.
pub struct RuntimeEnvironment<'m, 'data, E> {
    pub inner: E,
    pub runtime: LuaRuntime<'m, 'data>,
    /// Library backend for binary64 power; defaults to the current host library.
    /// Lua 5.4 compares the exponent and evaluates squares through the inner FP
    /// environment before selecting this library path.
    pub power: super::PowerFunction,
    /// Target Lua 5.3/5.4 binary32 power library; exponent two is squared
    /// through the inner FP evaluator in Lua 5.4.
    pub power32: super::Power32Function,
    /// Lua 5.1/5.2 integral-number `luai_num*` macro policy. The header only
    /// identifies the width; bind the target's arithmetic for fallback paths.
    pub integral_arithmetic: Option<super::IntegralArithmeticFunction>,
    /// Lua 5.1/5.2 integral-number scanner and locale policy. Required for
    /// arithmetic on numeric strings in those nonstandard builds.
    pub integral_string_number: Option<super::IntegralNumberStringFunction>,
    /// Lua 5.1/5.2 integral-number `lua_number2str` formatting policy. Required
    /// when a VM operation converts one of those numbers to string bytes.
    pub integral_number_string: Option<super::IntegralNumberFormatFunction>,
    /// Target overflow and C-library policy for integral-number
    /// `tonumber(s, base)` where the chunk width does not determine a result.
    pub integral_base_number: Option<super::IntegralBaseNumberFunction>,
    /// Target parser for explicit-base `tonumber` in ordinary PUC Lua and
    /// LuaJIT. None uses the documented C-locale profile. Integral-number
    /// Lua 5.1/5.2 builds use `integral_base_number` instead.
    pub base_number: Option<super::BaseNumberFunction>,
    /// Target time/clock mix for Lua 5.3/5.4 `table.sort` pivot selection
    /// after a highly imbalanced partition. Small balanced sorts do not need it.
    pub sort_pivot_random: Option<super::SortPivotRandomFunction>,
    /// Target numeric `lua_compare` for `table.sort`, including special-value
    /// policy. None uses target FP for float pairs and exact integer/mixed
    /// ordering after narrowing floats to the chunk's number width.
    pub sort_number_less: Option<super::SortNumberLessFunction<E>>,
    /// PUC collation/library binding; defaults to C-locale order. LuaJIT bypasses it.
    pub string_order: super::StringOrderFunction,
    /// PUC `string.lower`/`string.upper` byte mapping for the target C locale.
    /// None uses the C-locale ASCII mapping; LuaJIT always uses ASCII.
    pub string_case: Option<super::StringCaseFunction>,
    /// Lua 5.1/5.2 C `lua_Integer` width in bits. None uses the chunk's
    /// pointer width, matching the default `ptrdiff_t` configuration.
    pub legacy_lua_integer_bits: Option<u16>,
    /// Target `lua_number2integer` macro for Lua 5.1/5.2 library arguments.
    /// Installed bindings handle every float, including invalid conversions,
    /// and can observe FP status or refusal.
    pub legacy_lua_integer_conversion_with_fp: Option<super::LegacyIntegerConversionWithFp>,
    /// Target C-locale classification for PUC string patterns. The class is
    /// lowercase (`a`, `c`, `d`, `g`, `l`, `p`, `s`, `u`, `w`, `x`, or `z`).
    /// None uses C-locale ASCII classes; LuaJIT always uses ASCII.
    pub string_pattern_class: Option<super::StringPatternClassFunction>,
    /// C ABI used by Lua 5.3/5.4 string.pack/unpack. The bytecode header does
    /// not encode C short/long/size_t sizes, default alignment or endianness.
    pub string_pack_profile: super::StringPackProfile,
    /// Target C `printf`/Lua hex-float formatting for `string.format` numeric
    /// floating conversions. The bytecode does not record libc or locale.
    pub string_format_float: Option<super::StringFormatFloatFunction>,
    /// Lua 5.1/5.2 `LUA_INTFRM_T` size in bytes. None uses the target C long
    /// size; set 8 for a build using `LUA_USE_LONGLONG` on a 32-bit-long ABI.
    pub legacy_format_integer_size: Option<u8>,
    /// Target C integer casts for Lua 5.1/5.2 `string.format`, separate from
    /// the `lua_Integer` conversion used by other library arguments.
    pub legacy_format_integer_conversion_with_fp:
        Option<super::LegacyFormatIntegerConversionWithFp>,
    /// Target pointer presentation for Lua 5.4 and LuaJIT
    /// `string.format("%p", value)`.
    pub string_format_pointer: Option<super::StringFormatPointerFunction<E>>,
    /// Target bytecode writer for `string.dump`. It receives an admitted
    /// prototype and version-specific strip/deterministic options.
    pub string_dump: Option<super::StringDumpFunction<E>>,
    /// Raw table border policy. None uses the logical heap's first border.
    /// A native target can bind its array/hash history here.
    pub table_border: Option<Box<super::TableBorderFunction>>,
    /// Optional native table traversal order for the registered `next` generator.
    /// None iterates the logical heap's key order.
    pub table_next: Option<Box<super::TableNextFunction>>,
    /// Native LuaJIT array/hash cursor traversal for guarded ISNEXT/ITERN.
    /// Without it, the pair despecializes to the ordinary generator path.
    pub luajit_table_cursor: Option<Box<super::JitTableCursorFunction>>,
    pub(super) luajit_next_functions: std::collections::BTreeSet<u128>,
    pub(super) luajit_iter_patches: std::collections::BTreeSet<(usize, u64)>,
    /// Enable LuaJIT's build-time Lua 5.2 compatibility behavior for table
    /// `pairs`. CType `__pairs` lookup is available independently of this flag.
    /// The bytecode header does not record the build flag.
    pub luajit_pairs_metamethod: bool,
    /// Enable LuaJIT's build-time Lua 5.2 compatibility behavior for table
    /// `ipairs`. CType `__ipairs` lookup is available independently of this flag.
    pub luajit_ipairs_metamethod: bool,
    /// LuaJIT's `LJ_DUALNUM` build profile for iterator numeric key/control
    /// boxing. The bytecode header does not record this build setting.
    pub luajit_dualnum: bool,
    /// Status-aware `lj_num2int_check` for mixed-control dual-number `FORI`.
    /// Called for every floating control, including fractional, out-of-range
    /// and NaN probes, before any loop slot is narrowed.
    pub luajit_for_integer_check_with_fp: Option<super::JitForIntegerCheckWithFp>,
    /// Target float-to-signed-32 conversion used by LuaJIT `ipairs`, `ISTYPE`
    /// integer assertions and library integer arguments such as format `%c`.
    /// None requests an in-range target FP conversion (with a concrete-host
    /// fallback when no FP hook exists) and uses the x64 indefinite-result
    /// profile for invalid inputs.
    pub luajit_iterator_index_conversion: Option<super::JitIteratorIndexConversion>,
    /// Status-aware LuaJIT float-to-int32 conversion for `ipairs`, dualnum
    /// `ISTYPE` and library integer arguments. Takes precedence over the
    /// bits-only conversion callback.
    pub luajit_iterator_index_conversion_with_fp: Option<super::JitIteratorIndexConversionWithFp>,
    /// Status-aware signed-32 conversion for LuaJIT `TGETR` and `TSETR` keys.
    /// An installed binding observes invalid inputs and takes precedence over
    /// the default in-range FP request and standalone ASEM conversion.
    pub luajit_raw_index_conversion_with_fp: Option<super::JitIteratorIndexConversionWithFp>,
    /// Enable Lua 5.3's optional `LUA_COMPAT_IPAIRS` library behavior.
    pub lua53_ipairs_metamethod: bool,
    /// LuaJIT double-to-i64/u64 conversion for FFI and `string.format`
    /// integer arguments with NaN or out-of-range values.
    /// In-range conversions use the target FP environment for their value,
    /// with a concrete-host fallback when no FP hook exists;
    /// None leaves out-of-range conversions explicitly unsupported.
    pub cdata_number_conversion: Option<super::CdataNumberConversion>,
    /// Status-aware LuaJIT FFI and `string.format` conversion for all doubles.
    /// Takes precedence over `cdata_number_conversion` and observes the target
    /// FP environment's conversion status, unsigned retry and trap/refusal.
    pub cdata_number_conversion_with_fp: Option<super::CdataNumberConversionWithFp>,
    /// Target LuaJIT `tonumber` ctype lookup and conversion for host-managed
    /// cdata. Numeric results must follow the selected dual-number profile.
    pub cdata_to_number: Option<super::CdataToNumberFunction<E>>,
    /// Target LuaJIT FFI ctype/metatype arithmetic and comparison binding.
    /// Built-in i64/u64 operations remain concrete; unresolved cdata operations
    /// are passed to this binding with their original boxed operands.
    pub cdata_operation: Option<super::CdataOperationFunction<E>>,
    /// Target LuaJIT FFI cdata reads and writes from table-index bytecodes.
    /// Predefined complex fields run first; the binding owns other ctype and
    /// metatype behavior for these accesses.
    pub cdata_index: Option<super::CdataIndexFunction<E>>,
    /// Target LuaJIT ctype/metatype lookup for operators such as cdata length
    /// and concatenation. A resolved callable runs through the normal Lua
    /// call path, preserving its actual result count and guest failures.
    pub cdata_metamethod: Option<super::CdataMetamethodFunction<E>>,
    /// Target LuaJIT FFI ctype constructors and C function-pointer calls.
    /// The binding owns ABI conversion and returns boxed Lua values.
    pub cdata_call: Option<super::CdataCallFunction<E>>,
    /// Target conversion of host-managed cdata used by LuaJIT bit operators.
    pub cdata_bit_conversion: Option<super::CdataBitConversionFunction<E>>,
    /// Target Lua 5.4's LUA_COMPAT_LT_LE build option. Standard default: disabled.
    pub lua54_lt_le: bool,
    /// LEN behavior of LuaJIT's LUAJIT_ENABLE_LUA52COMPAT option. Default: off.
    /// Other behaviors of that build option require separate support.
    pub luajit_len52: bool,
    /// LuaJIT's build-time 5.2 table-library additions (`pack` and `unpack`).
    /// The bytecode header does not record this option.
    pub luajit_table52: bool,
    /// LuaJIT's `LUAJIT_ENABLE_LUA52COMPAT` coroutine.running result shape.
    /// The bytecode header does not record this build option.
    pub luajit_coroutine52: bool,
    /// The LuaJIT base `unpack` function, reused by `table.unpack` when the
    /// 5.2 table-library option is enabled.
    pub(super) luajit_unpack_function: Option<u128>,
    /// Lua 5.1's optional LUA_COMPAT_GETN build profile. When enabled,
    /// legacy table lengths consult a raw numeric `n` field, then the weak
    /// LUA_SIZES registry, before falling back to the raw table border.
    pub lua51_compat_getn: bool,
    /// Non-rooting LUA_SIZES entries for Lua 5.1's compatibility profile.
    /// Hosts can preload sizes from an external Lua registry here.
    pub lua51_array_sizes: std::collections::BTreeMap<u128, i32>,
    /// Number-to-string library binding (boxed integer/float -> binary bytes).
    pub number_string: super::NumberStringFunction,
    /// Target default `tostring` representation for tables, functions and
    /// cdata without `__tostring`. The abstract heap has no native pointer.
    pub object_string: Option<super::ObjectStringFunction<E>>,
    /// Target byte writer for base `print`, including tabs and newlines.
    pub print_output: Option<Box<super::PrintOutputFunction>>,
    /// Target Lua 5.4 `lua_warning` hook for base `warn` and finalizer errors.
    pub warning: Option<Box<super::WarningFunction>>,
    /// Target LuaJIT stderr writer for a failed VM event handler, including
    /// ERRFIN. Without it, the owned collection report retains the diagnostic.
    pub vm_event_output: Option<Box<super::VmEventOutputFunction>>,
    /// Target `lua_gc` control, collection phase and native heap accounting.
    pub gc_control: Option<super::GcControlFunction<E>>,
    /// Lua 5.3/5.4's numeric string coercion (LUA_NOCVTN2S disables it).
    pub puc_number_to_string: bool,
    /// Numeric text parser/library binding; returns boxed integer/float or None.
    /// Lua 5.1/5.2 binary32 chunks require a float result, narrowed through the
    /// target FP binding before use, matching the stock `strtod` macro. Bind a
    /// target parser for custom `strtof` builds or locale rules.
    pub string_number: super::StringNumberFunction,
    /// Status-aware target scanner for numeric text. When bound, this serves
    /// VM coercion, `tonumber`'s standard numeric-text path, and Lua 5.4
    /// string arithmetic before chunk-width normalization. The callback owns
    /// FP effects.
    pub string_number_with_fp: Option<super::StringNumberWithFpFunction>,
    /// LuaJIT dual-number VM coercion and standard `tonumber` string parsing.
    /// The default requests the scanner's TOINT result; set this alongside
    /// `string_number` when binding a custom target parser. None uses
    /// `string_number` directly.
    pub luajit_dualnum_string_number: Option<super::StringNumberFunction>,
    /// LUA_NOCVTS2N: controls modern VM string coercion and 5.4 method installation.
    /// Changing this after 5.4 installation does not remove existing methods.
    pub puc_string_to_number: bool,
    /// Error-object construction profile. Default retains modeled faults.
    pub vm_errors: super::VmErrorPolicy,
    /// Loader-supplied name for a stripped LuaJIT chunk. None uses `=?`.
    /// A serialized source name takes precedence. Like native lua_load, names
    /// end at NUL and a name starting with the binary signature uses `=?`.
    pub luajit_chunk_name: Option<Vec<u8>>,
    pub(super) numeric_programs:
        std::collections::BTreeMap<u64, std::sync::Arc<crate::lua::LuaFunction>>,
    pub(super) string_arithmetic_callbacks: [u128; 8],
    pub(super) callbacks: std::collections::BTreeMap<u128, super::NativeCallback<E>>,
    /// Registered base protected calls; true selects xpcall's handler shape.
    pub(super) protected_callbacks: std::collections::BTreeMap<u128, bool>,
    /// Registered `pairs` handles with a yieldable Lua 5.4 `__pairs` call.
    pub(super) pairs_callbacks: std::collections::BTreeSet<u128>,
    /// Temporarily captures one VM metamethod call at an owned service boundary.
    pub(super) metamethod_capture: Option<MetamethodResult>,
    pub(super) deferred_metamethod: Option<DeferredMetamethod>,
    pub(super) scope_close_capture: bool,
    pub(super) deferred_scope_close: Option<DeferredScopeClose>,
    pub(super) string_iterators:
        std::collections::BTreeMap<u128, super::string_pattern::StringIterator>,
}
impl<'m, 'data, E: MemoryEnvironment> RuntimeEnvironment<'m, 'data, E> {
    pub fn new(inner: E, runtime: LuaRuntime<'m, 'data>) -> Self {
        Self {
            inner,
            runtime,
            power: super::host_power,
            power32: super::host_power32,
            integral_arithmetic: None,
            integral_string_number: None,
            integral_number_string: None,
            integral_base_number: None,
            base_number: None,
            sort_pivot_random: None,
            sort_number_less: None,
            string_order: super::c_locale_string_order,
            string_case: None,
            legacy_lua_integer_bits: None,
            legacy_lua_integer_conversion_with_fp: None,
            string_pattern_class: None,
            string_pack_profile: super::StringPackProfile::default(),
            string_format_float: None,
            legacy_format_integer_size: None,
            legacy_format_integer_conversion_with_fp: None,
            string_format_pointer: None,
            string_dump: None,
            table_border: None,
            table_next: None,
            luajit_table_cursor: None,
            luajit_next_functions: std::collections::BTreeSet::new(),
            luajit_iter_patches: std::collections::BTreeSet::new(),
            luajit_pairs_metamethod: false,
            luajit_ipairs_metamethod: false,
            luajit_dualnum: false,
            luajit_for_integer_check_with_fp: None,
            luajit_iterator_index_conversion: None,
            luajit_iterator_index_conversion_with_fp: None,
            luajit_raw_index_conversion_with_fp: None,
            lua53_ipairs_metamethod: false,
            cdata_number_conversion: None,
            cdata_number_conversion_with_fp: None,
            cdata_to_number: None,
            cdata_operation: None,
            cdata_index: None,
            cdata_metamethod: None,
            cdata_call: None,
            cdata_bit_conversion: None,
            lua54_lt_le: false,
            luajit_len52: false,
            luajit_table52: false,
            luajit_coroutine52: false,
            luajit_unpack_function: None,
            lua51_compat_getn: false,
            lua51_array_sizes: std::collections::BTreeMap::new(),
            number_string: super::c_locale_number_string,
            object_string: None,
            print_output: None,
            warning: None,
            vm_event_output: None,
            gc_control: None,
            puc_number_to_string: true,
            string_number: super::c_locale_string_number,
            string_number_with_fp: None,
            luajit_dualnum_string_number: Some(super::c_locale_luajit_dualnum_string_number),
            puc_string_to_number: true,
            vm_errors: super::VmErrorPolicy::default(),
            luajit_chunk_name: None,
            numeric_programs: std::collections::BTreeMap::new(),
            string_arithmetic_callbacks: [0; 8],
            callbacks: std::collections::BTreeMap::new(),
            protected_callbacks: std::collections::BTreeMap::new(),
            pairs_callbacks: std::collections::BTreeSet::new(),
            metamethod_capture: None,
            deferred_metamethod: None,
            scope_close_capture: false,
            deferred_scope_close: None,
            string_iterators: std::collections::BTreeMap::new(),
        }
    }
    fn owned(invocation: OpaqueInvocation<'_>) -> bool {
        (invocation.descriptor.identity.revision == 0
            && matches!(
                invocation.descriptor.identity.name.as_str(),
                "lua.runtime.constant"
                    | "lua.runtime.length"
                    | "lua.runtime.concat"
                    | "lua.runtime.concat.finish"
                    | "lua.runtime.compare"
                    | "lua.runtime.arithmetic.method"
                    | "lua.runtime.arithmetic.coerce"
                    | "lua.runtime.number.pow"
                    | "lua.runtime.number.pow32"
                    | "lua.runtime.loop.coerce"
                    | "lua.runtime.table.duplicate"
                    | "lua.runtime.table.get"
                    | "lua.runtime.table.set"
                    | "lua.runtime.global.get"
                    | "lua.runtime.global.set"
                    | "lua.runtime.table.raw_get"
                    | "lua.runtime.table.raw_set"
                    | "lua.runtime.upvalue.get"
                    | "lua.runtime.upvalue.set"
                    | "lua.runtime.upvalue.close"
                    | "lua.runtime.scope.mark"
                    | "lua.runtime.scope.close"
                    | "lua.runtime.closure.new"
            ))
            || (invocation.descriptor.identity.revision == 1
                && matches!(
                    invocation.descriptor.identity.name.as_str(),
                    "lua.runtime.table.new"
                        | "lua.runtime.table.raw_get"
                        | "lua.runtime.table.raw_set"
                ))
    }
    fn owns_type_check(&self, invocation: OpaqueInvocation<'_>) -> bool {
        invocation.descriptor.identity.revision == 0
            && invocation.descriptor.identity.name == "lua.runtime.execute"
            && invocation.arguments.len() == 6
            && invocation.arguments[4].bits() == 64
            && matches!(
                flua::decode_word(
                    self.runtime.module.header().version,
                    invocation.arguments[4].low_u64() as u32,
                    invocation.arguments[3].low_u64(),
                )
                .code(),
                flua::Code::LjIstype | flua::Code::LjIsnum
            )
    }
}
impl<E: crate::reference::ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    fn luajit_raw_integer_key(
        &mut self,
        portable: u128,
        source: u128,
    ) -> Result<u128, EnvironmentError> {
        if self.luajit_dualnum {
            let key = source as u32 as i32;
            return Ok(crate::lua::INTEGER_TAG | u128::from(i64::from(key) as u64));
        }
        if source >> 64 != 3 {
            return Ok(portable);
        }
        let number = f64::from_bits(source as u64);
        let converted = if let Some(binding) = self.luajit_raw_index_conversion_with_fp {
            binding(&mut self.inner, number)?
        } else if number.is_finite() && number >= f64::from(i32::MIN) && number < 2147483648.0 {
            let request = FloatingPointRequest::ToInteger {
                value: BitVector::from_u64(number.to_bits(), 64).unwrap(),
                to_bits: 32,
                signed: true,
                round: RoundMode::Zero,
            };
            match self.inner.evaluate_fp(&request) {
                Ok(result) => {
                    if result.bits() != 32 || result.low_u64() as u32 != number as i32 as u32 {
                        return Err(EnvironmentError::failure(
                            "LuaJIT raw table index",
                            "FP binding disagrees with signed-32 truncation",
                        ));
                    }
                    number as i32
                }
                Err(EnvironmentError::Unsupported {
                    surface: "floating point",
                    detail,
                }) if detail == "ConcreteEnvironment requires an explicit FP hook" => {
                    return Ok(portable);
                }
                Err(error) => return Err(error),
            }
        } else {
            return Ok(portable);
        };
        Ok(crate::lua::INTEGER_TAG | u128::from(i64::from(converted) as u64))
    }

    fn service(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        if let Some(result) = self.frame_service(invocation) {
            return result;
        }
        if self.owns_type_check(invocation) {
            return self.type_check(invocation.arguments);
        }
        let name = invocation.descriptor.identity.name.as_str();
        let args = invocation.arguments;
        let widths: &[u16] = match name {
            "lua.runtime.constant" => &[64, 64],
            "lua.runtime.length" => &[128],
            "lua.runtime.concat" => &[64, 64, 64, 64],
            "lua.runtime.concat.finish" => &[64, 64],
            "lua.runtime.compare" => &[64, 128, 128],
            "lua.runtime.arithmetic.method" | "lua.runtime.arithmetic.coerce" => &[64, 128, 128],
            "lua.runtime.number.pow" => &[64, 64],
            "lua.runtime.number.pow32" => &[32, 32],
            "lua.runtime.loop.coerce" => &[64],
            "lua.runtime.table.duplicate" => &[64, 64],
            "lua.runtime.table.new" => &[64, 64],
            "lua.runtime.table.get" => &[128, 128],
            "lua.runtime.table.set" => &[128, 128, 128],
            "lua.runtime.table.raw_get" if invocation.descriptor.identity.revision == 1 => {
                &[128, 128, 128]
            }
            "lua.runtime.table.raw_set" if invocation.descriptor.identity.revision == 1 => {
                &[128, 128, 128, 128]
            }
            "lua.runtime.table.raw_get" => &[128, 128],
            "lua.runtime.table.raw_set" => &[128, 128, 128],
            "lua.runtime.global.get" => &[64, 128],
            "lua.runtime.global.set" => &[64, 128, 128],
            "lua.runtime.upvalue.get" | "lua.runtime.upvalue.close" => &[64, 64, 64],
            "lua.runtime.scope.mark" | "lua.runtime.scope.close" => &[64, 64, 64],
            "lua.runtime.upvalue.set" => &[64, 64, 64, 128],
            "lua.runtime.closure.new" => &[64, 64, 64, 64],
            _ => unreachable!(),
        };
        if args.len() != widths.len() || args.iter().zip(widths).any(|(a, w)| a.bits() != *w) {
            return Err(EnvironmentError::failure(
                "Lua service contract",
                "argument count or width disagrees with the service descriptor",
            ));
        }
        let value =
            |i: usize| u128::from(args[i].low_u64()) | (u128::from(args[i].limbs()[1]) << 64);
        self.runtime.last_error = None;
        if name == "lua.runtime.loop.coerce" {
            return self
                .coerce_loop(args[0].low_u64())
                .map(|target| vec![BitVector::from_u64(u64::from(target), 1).unwrap()]);
        }
        if name == "lua.runtime.arithmetic.coerce" {
            return self
                .arithmetic_coerce(args[0].low_u64(), value(1), value(2))
                .map(|value| vec![BitVector::from_u128(value, 128).unwrap()]);
        }
        if name == "lua.runtime.arithmetic.method" {
            return self
                .arithmetic_method(args[0].low_u64(), value(1), value(2))
                .map(|value| vec![BitVector::from_u128(value, 128).unwrap()]);
        }
        if matches!(name, "lua.runtime.concat" | "lua.runtime.concat.finish") {
            let frame = args[0].low_u64();
            let prototype = usize::try_from(args[1].low_u64())
                .map_err(|_| self.object_error(RuntimeError::InvalidActivation))?;
            return if name == "lua.runtime.concat" {
                self.concat(frame, prototype, args[2].low_u64(), args[3].low_u64())
                    .map(|value| vec![BitVector::from_u128(value, 128).unwrap()])
            } else {
                self.finish_concat(frame, prototype).map(|()| vec![])
            };
        }
        if name == "lua.runtime.length" {
            return self
                .length(value(0))
                .map(|value| vec![BitVector::from_u128(value, 128).unwrap()]);
        }
        if name == "lua.runtime.compare" {
            return self
                .compare_objects(args[0].low_u64(), value(1), value(2))
                .map(|value| vec![BitVector::from_u64(u64::from(value), 1).unwrap()]);
        }
        if name == "lua.runtime.number.pow" {
            return (self.power)(args[0].low_u64(), args[1].low_u64())
                .map(|bits| vec![BitVector::from_u64(bits, 64).unwrap()]);
        }
        if name == "lua.runtime.number.pow32" {
            return (self.power32)(args[0].low_u64() as u32, args[1].low_u64() as u32)
                .map(|bits| vec![BitVector::from_u64(u64::from(bits), 32).unwrap()]);
        }
        if matches!(name, "lua.runtime.scope.mark" | "lua.runtime.scope.close") {
            let frame = args[0].low_u64();
            let prototype = usize::try_from(args[1].low_u64())
                .map_err(|_| self.object_error(RuntimeError::InvalidActivation))?;
            let first = usize::try_from(args[2].low_u64())
                .map_err(|_| self.object_error(RuntimeError::InvalidCapture))?;
            if name == "lua.runtime.scope.mark" {
                self.mark_to_close(frame, prototype, first)?;
            } else {
                self.close_scope(frame, prototype, first)?;
            }
            return Ok(vec![]);
        }
        if matches!(
            name,
            "lua.runtime.upvalue.get" | "lua.runtime.upvalue.set" | "lua.runtime.upvalue.close"
        ) {
            let frame = args[0].low_u64();
            let prototype = usize::try_from(args[1].low_u64())
                .map_err(|_| self.object_error(RuntimeError::InvalidActivation))?;
            let index = usize::try_from(args[2].low_u64())
                .map_err(|_| self.object_error(RuntimeError::InvalidCapture))?;
            return match name {
                "lua.runtime.upvalue.get" => self
                    .read_upvalue(frame, prototype, index)
                    .map(|v| vec![BitVector::from_u128(v, 128).unwrap()]),
                "lua.runtime.upvalue.set" => self
                    .write_upvalue(frame, prototype, index, value(3))
                    .map(|()| vec![]),
                _ => self
                    .close_upvalues(frame, prototype, index)
                    .map(|()| vec![]),
            };
        }
        match name {
            "lua.runtime.table.get" => {
                return self
                    .indexed_get(value(0), value(1))
                    .map(|v| vec![BitVector::from_u128(v, 128).unwrap()])
            }
            "lua.runtime.table.set" => {
                return self
                    .indexed_set(value(0), value(1), value(2))
                    .map(|()| vec![])
            }
            "lua.runtime.global.get" => {
                return self
                    .indexed_get(self.runtime.environment(args[0].low_u64()), value(1))
                    .map(|v| vec![BitVector::from_u128(v, 128).unwrap()])
            }
            "lua.runtime.global.set" => {
                return self
                    .indexed_set(
                        self.runtime.environment(args[0].low_u64()),
                        value(1),
                        value(2),
                    )
                    .map(|()| vec![])
            }
            _ => {}
        }
        let raw_key = if matches!(
            name,
            "lua.runtime.table.raw_get" | "lua.runtime.table.raw_set"
        ) && invocation.descriptor.identity.revision == 1
        {
            Some(self.luajit_raw_integer_key(
                value(1),
                value(if name == "lua.runtime.table.raw_get" {
                    2
                } else {
                    3
                }),
            )?)
        } else {
            None
        };
        let runtime = &mut self.runtime;
        runtime.last_error = None;
        let result = match name {
            "lua.runtime.constant" => usize::try_from(args[0].low_u64())
                .ok()
                .zip(usize::try_from(args[1].low_u64()).ok())
                .ok_or(RuntimeError::InvalidConstant)
                .and_then(|(p, k)| runtime.constant(p, k))
                .map(Some),
            "lua.runtime.table.new" => usize::try_from(args[0].low_u64())
                .ok()
                .zip(usize::try_from(args[1].low_u64()).ok())
                .ok_or(RuntimeError::TableSlotLimit)
                .and_then(|(array, hash)| runtime.heap.new_table_with_capacity(array, hash))
                .map(Some),
            "lua.runtime.table.duplicate" => usize::try_from(args[0].low_u64())
                .ok()
                .zip(usize::try_from(args[1].low_u64()).ok())
                .ok_or(RuntimeError::InvalidConstant)
                .and_then(|(p, k)| runtime.duplicate_table_luajit(p, k, self.luajit_dualnum))
                .map(Some),
            "lua.runtime.table.raw_get" => runtime
                .heap
                .raw_get(value(0), raw_key.unwrap_or(value(1)))
                .map(Some),
            "lua.runtime.table.raw_set" => runtime
                .heap
                .raw_set(value(0), raw_key.unwrap_or(value(1)), value(2))
                .map(|()| None),
            "lua.runtime.closure.new" => usize::try_from(args[1].low_u64())
                .ok()
                .zip(usize::try_from(args[2].low_u64()).ok())
                .ok_or(RuntimeError::InvalidCapture)
                .and_then(|(parent, child)| {
                    runtime.create_closure(args[0].low_u64(), parent, child, args[3].low_u64())
                })
                .map(Some),
            _ => unreachable!(),
        };
        match result {
            Ok(result) => Ok(result
                .into_iter()
                .map(|v| BitVector::from_u128(v, 128).unwrap())
                .collect()),
            Err(error) => Err(self.object_error(error)),
        }
    }
}
impl<E: MemoryEnvironment> RuntimeEnvironment<'_, '_, E> {
    pub(super) fn object_error(&mut self, error: RuntimeError) -> EnvironmentError {
        self.runtime.last_error = Some(error.clone());
        match error {
            RuntimeError::NonClosableValue => {
                EnvironmentError::architectural_fault(FaultKind::software("LUA_CLOSE_ERROR"))
            }
            RuntimeError::TypeError => {
                EnvironmentError::architectural_fault(FaultKind::software("LUA_TYPE_ERROR"))
            }
            RuntimeError::OrderError => {
                EnvironmentError::architectural_fault(FaultKind::software("LUA_ORDER_ERROR"))
            }
            RuntimeError::LengthError => {
                EnvironmentError::architectural_fault(FaultKind::software("LUA_LENGTH_ERROR"))
            }
            RuntimeError::ConcatError => {
                EnvironmentError::architectural_fault(FaultKind::software("LUA_CONCAT_ERROR"))
            }
            RuntimeError::ArithmeticError => {
                EnvironmentError::architectural_fault(FaultKind::software("LUA_ARITHMETIC_ERROR"))
            }
            RuntimeError::BitwiseError => {
                EnvironmentError::architectural_fault(FaultKind::software("LUA_BITWISE_ERROR"))
            }
            RuntimeError::ForInitialError => {
                EnvironmentError::architectural_fault(FaultKind::software("LUA_FOR_INITIAL_ERROR"))
            }
            RuntimeError::ForLimitError => {
                EnvironmentError::architectural_fault(FaultKind::software("LUA_FOR_LIMIT_ERROR"))
            }
            RuntimeError::ForStepError => {
                EnvironmentError::architectural_fault(FaultKind::software("LUA_FOR_STEP_ERROR"))
            }
            RuntimeError::IntegerRepresentationError => EnvironmentError::architectural_fault(
                FaultKind::software("LUA_INTEGER_REPRESENTATION_ERROR"),
            ),
            RuntimeError::InvalidKey => {
                EnvironmentError::architectural_fault(FaultKind::software("LUA_INVALID_TABLE_KEY"))
            }
            RuntimeError::TableSlotLimit => {
                EnvironmentError::architectural_fault(FaultKind::software("LUA_TABLE_SLOT_LIMIT"))
            }
            RuntimeError::TableOverflow => {
                EnvironmentError::architectural_fault(FaultKind::software("LUA_TABLE_OVERFLOW"))
            }
            RuntimeError::IndexChainLoop => {
                EnvironmentError::architectural_fault(FaultKind::software("LUA_INDEX_CHAIN_LOOP"))
            }
            RuntimeError::NewIndexChainLoop => EnvironmentError::architectural_fault(
                FaultKind::software("LUA_NEWINDEX_CHAIN_LOOP"),
            ),
            RuntimeError::UnsupportedConstant => {
                EnvironmentError::unsupported("Lua constant", error.to_string())
            }
            _ => EnvironmentError::failure("Lua object runtime", error.to_string()),
        }
    }
}
impl<E: RegisterEnvironment> RegisterEnvironment for RuntimeEnvironment<'_, '_, E> {
    fn read_register(&mut self, r: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.inner.read_register(r)
    }
    fn write_register(
        &mut self,
        r: RegisterDesc,
        v: &BitVector,
        p: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.inner.write_register(r, v, p)
    }
}
impl<E: MemoryEnvironment> MemoryEnvironment for RuntimeEnvironment<'_, '_, E> {
    fn memory_store_progress_bound(
        &self,
        a: &BitVector,
        v: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<Option<u16>, EnvironmentError> {
        self.inner.memory_store_progress_bound(a, v, r)
    }
    fn store_memory_progress(
        &mut self,
        a: &BitVector,
        v: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<crate::reference::MemoryStoreProgress, EnvironmentError> {
        let progress = self.inner.store_memory_progress(a, v, r)?;
        if progress.fault.is_none()
            && a.bits() == 64
            && v.bits() == 128
            && r.address_space == crate::lua::LUA_STATE_SPACE
        {
            self.note_gc_slot(a.low_u64());
        }
        Ok(progress)
    }
    fn preflight_guest_atomicity(
        &self,
        p: architectura_core::GuestAtomicityPolicy,
    ) -> Result<(), EnvironmentError> {
        self.inner.preflight_guest_atomicity(p)
    }
    fn preflight_reservation_clear(
        &self,
        r: architectura_core::ReservationId,
    ) -> Result<(), EnvironmentError> {
        self.inner.preflight_reservation_clear(r)
    }
    fn clear_reservation(
        &mut self,
        r: architectura_core::ReservationId,
    ) -> Result<(), EnvironmentError> {
        self.inner.clear_reservation(r)
    }
    fn probe_store_memory(
        &mut self,
        a: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<(), EnvironmentError> {
        self.inner.probe_store_memory(a, r)
    }
    fn load_memory(
        &mut self,
        a: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.inner.load_memory(a, r)
    }
    fn store_memory(
        &mut self,
        a: &BitVector,
        v: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        let previous = self.inner.store_memory(a, v, r)?;
        if a.bits() == 64 && v.bits() == 128 && r.address_space == crate::lua::LUA_STATE_SPACE {
            self.note_gc_slot(a.low_u64());
        }
        Ok(previous)
    }
}
impl<E: ChoiceEnvironment> ChoiceEnvironment for RuntimeEnvironment<'_, '_, E> {
    fn choose(&mut self, s: ChoiceSpec, c: ChoiceContext) -> Result<BitVector, EnvironmentError> {
        self.inner.choose(s, c)
    }
}
impl<E: FloatingPointEnvironment> FloatingPointEnvironment for RuntimeEnvironment<'_, '_, E> {
    fn begin_fp_instruction(&mut self) {
        self.inner.begin_fp_instruction();
    }
    fn evaluate_fp(&mut self, r: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        self.inner.evaluate_fp(r)
    }
    fn evaluate_fp_with_status(
        &mut self,
        r: &FloatingPointRequest,
    ) -> Result<(BitVector, u32), EnvironmentError> {
        self.inner.evaluate_fp_with_status(r)
    }
}
impl<E: crate::reference::ReferenceEnvironment> OpaqueEnvironment
    for RuntimeEnvironment<'_, '_, E>
{
    fn opaque_effect_bound(
        &self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Option<usize>, EnvironmentError> {
        if Self::owned(i) || Self::owns_frame_service(i) || self.owns_type_check(i) {
            Ok(None)
        } else {
            self.inner.opaque_effect_bound(i)
        }
    }
    fn invoke_opaque_with_effects(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        if Self::owned(i) || Self::owns_frame_service(i) || self.owns_type_check(i) {
            service_report(self.service(i))
        } else {
            self.inner.invoke_opaque_with_effects(i)
        }
    }
    fn invoke_opaque(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        if Self::owned(i) || Self::owns_frame_service(i) || self.owns_type_check(i) {
            self.service(i)
        } else {
            self.inner.invoke_opaque(i)
        }
    }
}
