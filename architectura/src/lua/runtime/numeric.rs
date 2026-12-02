//! Evaluation of numeric ASEM using temporary value ports. Registers and reads
//! stay private; loop stores can map back to guest slots under the caller's
//! memory policy. FP/choices/power use the actual bindings. No Rust numerical
//! implementation of arithmetic or loop opcodes.
use super::*;
use crate::reference::*;
use architectura_core::*;
use flua::{Code, Endianness, Version};
use std::sync::Arc;

struct Ports<'a, 'm, 'data, E> {
    local: ConcreteEnvironment,
    guest_writes: Option<u64>,
    external: &'a mut RuntimeEnvironment<'m, 'data, E>,
}
impl<E: ReferenceEnvironment> RegisterEnvironment for Ports<'_, '_, '_, E> {
    fn read_register(&mut self, r: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.local.read_register(r)
    }
    fn write_register(
        &mut self,
        r: RegisterDesc,
        v: &BitVector,
        p: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.local.write_register(r, v, p)
    }
}
impl<E: ReferenceEnvironment> MemoryEnvironment for Ports<'_, '_, '_, E> {
    fn load_memory(
        &mut self,
        a: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.local.load_memory(a, r)
    }
    fn store_memory(
        &mut self,
        a: &BitVector,
        v: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        if let Some(base) = self.guest_writes {
            let offset = a.low_u64();
            if offset > 48 || !offset.is_multiple_of(16) {
                return Err(EnvironmentError::failure(
                    "Lua numeric ASEM",
                    "invalid loop write port",
                ));
            }
            let address = base.checked_add(offset).ok_or_else(|| {
                EnvironmentError::failure("Lua numeric ASEM", "guest address overflow")
            })?;
            let previous = self.external.inner.store_memory(
                &BitVector::from_u64(address, 64).unwrap(),
                v,
                r,
            )?;
            self.local.store_memory(a, v, r)?;
            Ok(previous)
        } else {
            self.local.store_memory(a, v, r)
        }
    }
}
impl<E: ReferenceEnvironment> ChoiceEnvironment for Ports<'_, '_, '_, E> {
    fn choose(&mut self, s: ChoiceSpec, c: ChoiceContext) -> Result<BitVector, EnvironmentError> {
        self.external.choose(s, c)
    }
}
impl<E: ReferenceEnvironment> OpaqueEnvironment for Ports<'_, '_, '_, E> {
    fn invoke_opaque(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.external.invoke_opaque(i)
    }
    fn invoke_opaque_with_effects(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        self.external.invoke_opaque_with_effects(i)
    }
}
impl<E: ReferenceEnvironment> FloatingPointEnvironment for Ports<'_, '_, '_, E> {
    fn begin_fp_instruction(&mut self) {
        self.external.begin_fp_instruction();
    }
    fn evaluate_fp(&mut self, r: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        self.external.evaluate_fp(r)
    }
    fn evaluate_fp_with_status(
        &mut self,
        r: &FloatingPointRequest,
    ) -> Result<(BitVector, u32), EnvironmentError> {
        self.external.evaluate_fp_with_status(r)
    }
}
fn word(v: Version, code: Code, fields: &[i64]) -> Result<u32, EnvironmentError> {
    let opcode = code.op_code(v).ok_or_else(|| {
        EnvironmentError::unsupported("Lua numeric ASEM", "operation unavailable in this dialect")
    })?;
    let mut i = flua::decode_word(v, u32::from(opcode.opcode), 0);
    for (n, &value) in fields.iter().enumerate() {
        if !i.set_field(n as u32, value) {
            return Err(EnvironmentError::failure(
                "Lua numeric ASEM",
                "invalid private value port",
            ));
        }
    }
    i.encode()
        .map_err(|e| EnvironmentError::failure("Lua numeric ASEM", e.to_string()))
}
fn function(v: Version, event: u64) -> Result<crate::lua::LuaFunction, EnvironmentError> {
    let code = if v.is_luajit() {
        match event {
            6 => Code::LjAddvv,
            7 => Code::LjSubvv,
            8 => Code::LjMulvv,
            9 => Code::LjModvv,
            10 => Code::LjPow,
            11 => Code::LjDivvv,
            13 => Code::LjBand,
            14 => Code::LjBor,
            15 => Code::LjBxor,
            16 => Code::LjBshl,
            17 => Code::LjBshr,
            18 => Code::LjUnm,
            19 => Code::LjBnot,
            20 => Code::LjBsar,
            _ => {
                return Err(EnvironmentError::failure(
                    "Lua numeric ASEM",
                    "invalid operation",
                ))
            }
        }
    } else {
        *[
            Code::Add,
            Code::Sub,
            Code::Mul,
            Code::Mod,
            Code::Pow,
            Code::Div,
            Code::Idiv,
            Code::Band,
            Code::Bor,
            Code::Bxor,
            Code::Shl,
            Code::Shr,
            Code::Unm,
            Code::Bnot,
        ]
        .get(event.checked_sub(6).unwrap_or(u64::MAX) as usize)
        .ok_or_else(|| EnvironmentError::failure("Lua numeric ASEM", "invalid operation"))?
    };
    let unary = matches!(event, 18 | 19);
    let mut words = vec![word(v, code, &[0, 1, 2][..if unary { 2 } else { 3 }])?];
    if v == Version::Lua54 && !unary {
        words.push(word(v, Code::Mmbin, &[1, 2, event as i64, 0])?);
    }
    words.push(word(
        v,
        if v.is_luajit() {
            Code::LjRet0
        } else {
            Code::Return
        },
        if v.is_luajit() { &[0, 1] } else { &[0, 1, 0] },
    )?);
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    crate::lua::LuaFunction::decode_at(v, Endianness::Little, 0x1000, &bytes)
        .map_err(|e| EnvironmentError::failure("Lua numeric ASEM", e.to_string()))
}
fn step<E: ReferenceEnvironment>(
    ports: &mut Ports<'_, '_, '_, E>,
    i: &crate::lua::LuaInsn,
) -> Result<u64, EnvironmentError> {
    let mut emitter = ReferenceEmitter::new(ports, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let mut ctx = LiftCtx {
        emitter: &mut emitter,
        arch: &crate::lua::LUA_MANIFEST,
        mode: crate::lua::mode_for_version(i.instruction().version()),
        profile: ModeProfile::flat(64),
        insn_va: i.address(),
        next_va: i.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    let control = crate::lua::lift(&mut ctx, i);
    let execution = emitter.finish_vm(control);
    let Ok(ReferenceCompletion::Control(control)) = &execution.completion else {
        return Err(ports
            .external
            .vm_execution_error(&execution, Some(i.opcode())));
    };
    let edges = control
        .edges()
        .ok_or_else(|| EnvironmentError::failure("Lua numeric ASEM", "expected a control edge"))?;
    for edge in edges.successors() {
        let taken = match edge.guard() {
            ControlGuard::Always => true,
            ControlGuard::When(v) => !v.is_zero(),
            ControlGuard::Unless(v) => v.is_zero(),
            ControlGuard::SelectorEquals { selector, value } => selector.limbs() == value.limbs(),
            ControlGuard::SelectorDefault { selector } => !edges.successors().iter().any(|s| {
                matches!(s.guard(), ControlGuard::SelectorEquals { value, .. } if value.limbs() == selector.limbs())
            }),
            _ => false,
        };
        if taken {
            return match edge.destination() {
                ControlDestination::Target(ControlTarget::Direct(pc)) => Ok(*pc),
                ControlDestination::Target(ControlTarget::NextInstruction) => Ok(i.next_address()),
                _ => Err(EnvironmentError::failure(
                    "Lua numeric ASEM",
                    "invalid control destination",
                )),
            };
        }
    }
    Err(EnvironmentError::failure(
        "Lua numeric ASEM",
        "no selected edge",
    ))
}
impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    pub(super) fn numeric_value(
        &mut self,
        event: u64,
        left: u128,
        right: u128,
        convert: bool,
    ) -> Result<Option<u128>, EnvironmentError> {
        let version = self.runtime.module.header().version;
        let dualnum = version.is_luajit() && self.luajit_dualnum;
        let integer = |value: u128| -> Result<Option<i32>, EnvironmentError> {
            if !dualnum || value >> 64 != 2 {
                return Ok(None);
            }
            i32::try_from(value as u64 as i64).map(Some).map_err(|_| {
                EnvironmentError::unsupported(
                    "LuaJIT dual-number arithmetic",
                    "integer tag is outside signed 32-bit range",
                )
            })
        };
        let left_integer = integer(left)?;
        let right_integer = integer(right)?;
        if dualnum && !convert {
            let int_result =
                |value: i32| crate::lua::INTEGER_TAG | u128::from((i64::from(value)) as u64);
            if let Some(a) = left_integer {
                if event == 18 {
                    return Ok(Some(match a {
                        0 => crate::lua::FLOAT_TAG | u128::from((-0.0f64).to_bits()),
                        i32::MIN => crate::lua::FLOAT_TAG | u128::from(2147483648.0f64.to_bits()),
                        _ => int_result(-a),
                    }));
                }
                if event == 19 {
                    return Ok(Some(int_result(!a)));
                }
                if let Some(b) = right_integer {
                    let result = match event {
                        6 => a.checked_add(b),
                        7 => a.checked_sub(b),
                        8 => a.checked_mul(b),
                        13 => Some(a & b),
                        14 => Some(a | b),
                        15 => Some(a ^ b),
                        16 => Some(a.wrapping_shl((b as u32) & 31)),
                        17 => Some(((a as u32) >> ((b as u32) & 31)) as i32),
                        20 => Some(a >> ((b as u32) & 31)),
                        _ => None,
                    };
                    if let Some(result) = result {
                        return Ok(Some(int_result(result)));
                    }
                }
            }
        }
        let mut widen = |value: u128| -> Result<u128, EnvironmentError> {
            if !dualnum || value >> 64 != 2 {
                return Ok(value);
            }
            let integer = integer(value)?.unwrap();
            let number =
                self.integer_to_float(i64::from(integer), 64, "LuaJIT dual-number arithmetic")?;
            Ok(crate::lua::FLOAT_TAG | u128::from(number.to_bits()))
        };
        let arithmetic_left = widen(left)?;
        let arithmetic_right = widen(right)?;
        let narrow_float = self.runtime.module.header().number_size == 4
            && !self.runtime.module.header().integral_numbers
            && matches!(
                version,
                Version::Lua51 | Version::Lua52 | Version::Lua53 | Version::Lua54
            );
        let modern_binary32 = narrow_float && matches!(version, Version::Lua53 | Version::Lua54);
        let modern_integer32 = modern_binary32 && self.runtime.module.header().integer_size == 4;
        let narrow_supported = if modern_binary32 {
            matches!(event, 6..=19)
        } else {
            matches!(event, 6..=11 | 18)
        };
        if narrow_float && !convert && !narrow_supported {
            return Ok(None);
        }
        let operation = if convert { 6 } else { event };
        let key = (u64::from(crate::lua::mode_for_version(version).0) << 32) | operation;
        let f = if let Some(f) = self.numeric_programs.get(&key) {
            Arc::clone(f)
        } else {
            let f = Arc::new(function(version, operation)?);
            self.numeric_programs.insert(key, Arc::clone(&f));
            f
        };
        let mut local = ConcreteEnvironment::new();
        local.write_register(
            crate::lua::LUA_FRAME,
            &BitVector::from_u64(0, 64).unwrap(),
            RegisterWritePolicy::Default,
        )?;
        for (index, value) in [0, arithmetic_left, arithmetic_right]
            .into_iter()
            .enumerate()
        {
            local.initialize_memory_bytes(
                crate::lua::LUA_STATE_SPACE,
                &BitVector::from_u64(index as u64 * 16, 64).unwrap(),
                &value.to_le_bytes(),
            )?;
        }
        let mut ports = Ports {
            local,
            guest_writes: None,
            external: self,
        };
        let first = &f.instructions()[0];
        let end = first.next_address();
        if convert {
            let mut i = first.clone();
            i.set_route(
                crate::lua::LuaRoute::NumericToFloat,
                vec![
                    crate::lua::normalize::slot(0),
                    crate::lua::normalize::slot(1),
                    crate::lua::normalize::slot(2),
                    crate::lua::normalize::immediate(end),
                ],
            );
            step(&mut ports, &i)?;
        } else {
            let mut pc = first.address();
            for _ in 0..16 {
                if pc == end {
                    break;
                }
                let i = f.instruction_at(pc).ok_or_else(|| {
                    EnvironmentError::failure("Lua numeric ASEM", "invalid private step")
                })?;
                if matches!(
                    i.route(),
                    crate::lua::LuaRoute::Runtime
                        | crate::lua::LuaRoute::RuntimeContinue
                        | crate::lua::LuaRoute::ArithmeticMethodGuard
                        | crate::lua::LuaRoute::ArithmeticMethod
                        | crate::lua::LuaRoute::ArithmeticCoerce
                ) {
                    return Ok(None);
                }
                if narrow_float {
                    let route = match i.route() {
                        crate::lua::LuaRoute::Float(crate::lua::scalar::ScalarOp::Pow)
                            if modern_binary32 =>
                        {
                            Some(crate::lua::LuaRoute::Float32ModernPow)
                        }
                        crate::lua::LuaRoute::Float(op) => Some(crate::lua::LuaRoute::Float32(op)),
                        crate::lua::LuaRoute::Mixed(crate::lua::scalar::ScalarOp::Pow)
                            if modern_binary32 =>
                        {
                            Some(crate::lua::LuaRoute::MixedFloat32ModernPow)
                        }
                        crate::lua::LuaRoute::Mixed(op) if modern_binary32 => {
                            Some(crate::lua::LuaRoute::MixedFloat32(op))
                        }
                        crate::lua::LuaRoute::ModNegative if modern_binary32 => {
                            Some(crate::lua::LuaRoute::ModNegative32)
                        }
                        crate::lua::LuaRoute::ModDivisorNegative if modern_binary32 => {
                            Some(crate::lua::LuaRoute::ModDivisorNegative32)
                        }
                        crate::lua::LuaRoute::ModDivisorPositive if modern_binary32 => {
                            Some(crate::lua::LuaRoute::ModDivisorPositive32)
                        }
                        crate::lua::LuaRoute::ModAdjust if modern_binary32 => {
                            Some(crate::lua::LuaRoute::ModAdjust32)
                        }
                        crate::lua::LuaRoute::ModFinish if modern_binary32 => {
                            Some(crate::lua::LuaRoute::ModFinish32)
                        }
                        crate::lua::LuaRoute::PowerSquare if modern_binary32 => {
                            Some(crate::lua::LuaRoute::PowerSquare32)
                        }
                        crate::lua::LuaRoute::PowerLibrary if modern_binary32 => {
                            Some(crate::lua::LuaRoute::PowerLibrary32)
                        }
                        crate::lua::LuaRoute::Integer(op) if modern_integer32 => {
                            Some(crate::lua::LuaRoute::Integer32(op))
                        }
                        crate::lua::LuaRoute::IntegerCoerceGuard if modern_integer32 => {
                            Some(crate::lua::LuaRoute::IntegerCoerceGuard32)
                        }
                        crate::lua::LuaRoute::CoercedInteger(op) if modern_integer32 => {
                            Some(crate::lua::LuaRoute::CoercedInteger32(op))
                        }
                        _ => None,
                    };
                    if let Some(route) = route {
                        let mut converted = i.clone();
                        converted.set_route(route, i.operands().to_vec());
                        pc = step(&mut ports, &converted)?;
                        continue;
                    }
                }
                pc = step(&mut ports, i)?;
            }
            if pc != end {
                return Err(EnvironmentError::failure(
                    "Lua numeric ASEM",
                    "private step bound exceeded",
                ));
            }
        }
        let mut bytes = [0; 16];
        for (index, b) in bytes.iter_mut().enumerate() {
            *b = ports
                .local
                .memory_byte(
                    crate::lua::LUA_STATE_SPACE,
                    &BitVector::from_u64(index as u64, 64).unwrap(),
                )
                .ok_or_else(|| {
                    EnvironmentError::failure("Lua numeric ASEM", "missing result byte")
                })?;
        }
        let mut result = u128::from_le_bytes(bytes);
        if dualnum && !convert && result >> 64 == 3 {
            let number = f64::from_bits(result as u64);
            let bitwise = matches!(event, 13..=17 | 19 | 20);
            let integer_arithmetic = matches!(event, 6..=8) && left >> 64 == 2 && right >> 64 == 2
                || event == 18 && left >> 64 == 2 && number.to_bits() != (-0.0f64).to_bits();
            if bitwise || integer_arithmetic {
                if !number.is_finite()
                    || number.fract() != 0.0
                    || number < f64::from(i32::MIN)
                    || number >= 2147483648.0
                {
                    if bitwise {
                        return Err(EnvironmentError::failure(
                            "LuaJIT dual-number arithmetic",
                            "bitwise ASEM returned a non-integer result",
                        ));
                    }
                } else {
                    result = crate::lua::INTEGER_TAG | u128::from((number as i32 as i64) as u64);
                }
            }
        }
        Ok(Some(result))
    }
}

fn loop_function(v: Version) -> Result<crate::lua::LuaFunction, EnvironmentError> {
    let (prep, step) = if v.is_luajit() {
        (
            word(v, Code::LjFori, &[0, 2])?,
            word(v, Code::LjForl, &[0, -2])?,
        )
    } else if v == Version::Lua54 {
        (
            word(v, Code::Forprep, &[0, 1])?,
            word(v, Code::Forloop, &[0, 2])?,
        )
    } else {
        (
            word(v, Code::Forprep, &[0, 1])?,
            word(v, Code::Forloop, &[0, -2])?,
        )
    };
    let mov = word(
        v,
        if v.is_luajit() {
            Code::LjMov
        } else {
            Code::Move
        },
        &[4, 3],
    )?;
    let ret = word(
        v,
        if v.is_luajit() {
            Code::LjRet0
        } else {
            Code::Return
        },
        if v.is_luajit() { &[0, 1] } else { &[0, 1, 0] },
    )?;
    let bytes: Vec<_> = [prep, mov, step, ret]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    crate::lua::LuaFunction::decode_at(v, Endianness::Little, 0x1000, &bytes)
        .map_err(|e| EnvironmentError::failure("Lua loop ASEM", e.to_string()))
}
impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    /// Run numeric loop ASEM using temporary converted inputs. Only stores are
    /// optionally mapped back to guest slots; FP/choice/library bindings remain
    /// the caller's. No numerical loop decision is implemented in Rust.
    pub(super) fn loop_values(
        &mut self,
        route: crate::lua::loops::LoopRoute,
        values: [u128; 4],
        guest: Option<u64>,
        stop: bool,
    ) -> Result<([u128; 4], bool), EnvironmentError> {
        use crate::lua::{loops::LoopRoute as L, LuaRoute};
        let version = self.runtime.module.header().version;
        let key = (u64::from(crate::lua::mode_for_version(version).0) << 32) | 256;
        let f = if let Some(f) = self.numeric_programs.get(&key) {
            Arc::clone(f)
        } else {
            let f = Arc::new(loop_function(version)?);
            self.numeric_programs.insert(key, Arc::clone(&f));
            f
        };
        let first = &f.instructions()[0];
        let target = first.branch_target().unwrap();
        let next = first.next_address();
        let narrow = matches!(
            route,
            L::LimitRangeNarrow | L::IntCoercePrep53Narrow | L::IntCoercePrep54Narrow
        ) || route == L::LimitClip && self.runtime.module.header().integer_size == 4;
        let flags = u64::from(version == Version::Lua54) | 2 | (u64::from(narrow) << 2);
        let commit = if matches!(route, L::IntCoercePrep54 | L::IntCoercePrep54Narrow) {
            f.instructions()
                .iter()
                .find(|i| i.route() == LuaRoute::Loop(L::IntPrep54Commit))
                .map_or(next, InsnView::address)
        } else {
            next
        };
        let mut instruction = first.clone();
        instruction.set_route(
            LuaRoute::Loop(route),
            vec![
                crate::lua::normalize::slot(0),
                crate::lua::normalize::slot(1),
                crate::lua::normalize::slot(2),
                crate::lua::normalize::slot(3),
                crate::lua::normalize::immediate(target),
                crate::lua::normalize::immediate(next),
                crate::lua::normalize::immediate(commit),
                crate::lua::normalize::immediate(u64::from(stop)),
                crate::lua::normalize::immediate(0),
                crate::lua::normalize::immediate(0),
                crate::lua::normalize::immediate(0),
                crate::lua::normalize::immediate(0),
                crate::lua::normalize::immediate(u64::from(narrow) << 2),
            ],
        );
        let value_mode = matches!(route, L::LimitRange | L::LimitRangeNarrow);
        if value_mode {
            let entry = f
                .instructions()
                .iter()
                .find(|i| {
                    i.route()
                        == LuaRoute::Loop(if version == Version::Lua54 {
                            L::IntLimitPrep54
                        } else {
                            L::IntLimitPrep53
                        })
                })
                .unwrap();
            let mut operands = entry.operands().to_vec();
            operands[12] = crate::lua::normalize::immediate(flags);
            instruction = entry.clone();
            instruction.set_route(LuaRoute::Loop(route), operands);
        }
        let mut local = ConcreteEnvironment::new();
        local.write_register(
            crate::lua::LUA_FRAME,
            &BitVector::from_u64(0, 64).unwrap(),
            RegisterWritePolicy::Default,
        )?;
        for (index, value) in values.iter().enumerate() {
            local.initialize_memory_bytes(
                crate::lua::LUA_STATE_SPACE,
                &BitVector::from_u64(index as u64 * 16, 64).unwrap(),
                &value.to_le_bytes(),
            )?;
        }
        let mut ports = Ports {
            local,
            guest_writes: guest,
            external: self,
        };
        let mut pc = step(&mut ports, &instruction)?;
        for _ in 0..8 {
            if pc == target || pc == next {
                break;
            }
            let i = f.instruction_at(pc).ok_or_else(|| {
                EnvironmentError::failure("Lua loop ASEM", "invalid value continuation")
            })?;
            if !i.is_synthetic() || !matches!(i.route(), LuaRoute::Loop(_)) {
                return Err(EnvironmentError::failure(
                    "Lua loop ASEM",
                    "unexpected value continuation",
                ));
            }
            if value_mode {
                let mut copied = i.clone();
                let mut operands = i.operands().to_vec();
                operands[12] = crate::lua::normalize::immediate(flags);
                copied.set_route(i.route(), operands);
                pc = step(&mut ports, &copied)?;
            } else if route == L::IntCoercePrep54Narrow
                && i.route() == LuaRoute::Loop(L::IntPrep54Commit)
            {
                let mut copied = i.clone();
                copied.set_route(
                    LuaRoute::Loop(L::IntPrep54NarrowCommit),
                    i.operands().to_vec(),
                );
                pc = step(&mut ports, &copied)?;
            } else {
                pc = step(&mut ports, i)?;
            }
        }
        if pc != target && pc != next {
            return Err(EnvironmentError::failure(
                "Lua loop ASEM",
                "private step bound exceeded",
            ));
        }
        let mut values = [0u128; 4];
        for (index, value) in values.iter_mut().enumerate() {
            let mut bytes = [0; 16];
            for (offset, b) in bytes.iter_mut().enumerate() {
                *b = ports
                    .local
                    .memory_byte(
                        crate::lua::LUA_STATE_SPACE,
                        &BitVector::from_u64(index as u64 * 16 + offset as u64, 64).unwrap(),
                    )
                    .unwrap();
            }
            *value = u128::from_le_bytes(bytes);
        }
        Ok((values, pc == target))
    }
}
