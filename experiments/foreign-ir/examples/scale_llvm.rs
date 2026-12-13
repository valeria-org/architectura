//! Native LLVM 21 builder and refinement workload for a fixed-size sensor bank.
//! Run with cargo run --release --locked --features live-llvm --example scale_llvm.
#[path = "../src/meter/mod.rs"]
mod meter;

use bitwright::{
    transform::{self, Config, Mismatch, Shown, Verdict},
    Context,
};
use foreign_ir::{
    live_llvm::{refine, Function, Profile, Witness},
    Budget, Limits, Stop, Work,
};
use llvm_sys::{core::*, prelude::*, LLVMIntPredicate::*};
use std::ffi::CStr;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Form {
    Plain,
    Masked,
    Mutant,
}

struct Bank {
    context: LLVMContextRef,
    module: LLVMModuleRef,
    function: LLVMValueRef,
    form: Form,
    instructions: usize,
}

impl Bank {
    fn new(channels: usize, form: Form, branches: bool) -> Self {
        assert!((1..=8).contains(&channels));
        // SAFETY: all handles are built in one live LLVM 21 context. Arguments
        // and PHI values are i16, comparisons are i1, and all input arrays
        // remain live through the corresponding calls. Verify before use.
        unsafe {
            let context = LLVMContextCreate();
            let module = LLVMModuleCreateWithNameInContext(c"bank".as_ptr(), context);
            let word = LLVMInt16TypeInContext(context);
            let mut params = vec![word; channels + 1];
            let ty = LLVMFunctionType(word, params.as_mut_ptr(), params.len() as u32, 0);
            let function = LLVMAddFunction(module, c"measure".as_ptr(), ty);
            let kind = LLVMGetEnumAttributeKindForName(c"noundef".as_ptr(), 7);
            let noundef = LLVMCreateEnumAttribute(context, kind, 0);
            for index in 1..=params.len() as u32 {
                LLVMAddAttributeAtIndex(function, index, noundef);
            }
            let b = LLVMCreateBuilderInContext(context);
            let block =
                |name: &CStr| LLVMAppendBasicBlockInContext(context, function, name.as_ptr());
            let k = |n| LLVMConstInt(word, n, 0);
            let name = c"".as_ptr();
            LLVMPositionBuilderAtEnd(b, block(c"entry"));
            let (mut sum, mut count) = (k(0), k(0));
            for i in 0..channels {
                // Bias signed input, retain ten high bits, apply a 3/4 gain
                // rounded to nearest, and saturate at the channel ceiling.
                let sample = LLVMGetParam(function, i as u32);
                let biased = LLVMBuildXor(b, sample, k(0x8000), name);
                let hi = LLVMBuildLShr(b, biased, k(6), name);
                let twice = LLVMBuildShl(b, hi, k(1), name);
                let triple = LLVMBuildAdd(b, hi, twice, name);
                let rounded = LLVMBuildAdd(b, triple, k(2), name);
                let reading = LLVMBuildLShr(b, rounded, k(2), name);
                let ceiling = 400 + i as u64 * 8;
                let exceeds = LLVMBuildICmp(b, LLVMIntUGT, reading, k(ceiling), name);
                let saturated = k(ceiling + u64::from(form == Form::Mutant && i + 1 == channels));
                let value;
                if branches {
                    let (clip, keep, join) = (block(c"clip"), block(c"keep"), block(c"join"));
                    LLVMBuildCondBr(b, exceeds, clip, keep);
                    LLVMPositionBuilderAtEnd(b, clip);
                    let more = LLVMBuildAdd(b, count, k(1), name);
                    LLVMBuildBr(b, join);
                    LLVMPositionBuilderAtEnd(b, keep);
                    LLVMBuildBr(b, join);
                    LLVMPositionBuilderAtEnd(b, join);
                    // Reverse one predecessor list to exercise identity-based PHI transfer.
                    let phi = |mut args: [LLVMValueRef; 2], mut edges: [LLVMBasicBlockRef; 2]| {
                        let p = LLVMBuildPhi(b, word, name);
                        LLVMAddIncoming(p, args.as_mut_ptr(), edges.as_mut_ptr(), 2);
                        p
                    };
                    count = phi([more, count], [clip, keep]);
                    value = phi([reading, saturated], [keep, clip]);
                } else {
                    let more = LLVMBuildAdd(b, count, k(1), name);
                    count = LLVMBuildSelect(b, exceeds, more, count, name);
                    value = LLVMBuildSelect(b, exceeds, saturated, reading, name);
                }
                sum = LLVMBuildAdd(b, sum, value, name);
            }
            // The low twelve bits carry a rescaled sum. Four high bits report
            // the number of saturated channels, even when rescaling is masked.
            let shift = LLVMGetParam(function, channels as u32);
            let mut scaled = LLVMBuildLShr(b, sum, shift, name);
            if form != Form::Plain {
                let valid = LLVMBuildICmp(b, LLVMIntULT, shift, k(16), name);
                scaled = LLVMBuildSelect(b, valid, scaled, k(0), name);
            }
            let flags = LLVMBuildShl(b, count, k(12), name);
            LLVMBuildRet(b, LLVMBuildAdd(b, scaled, flags, name));
            LLVMDisposeBuilder(b);

            let mut instructions = 0;
            let mut block = LLVMGetFirstBasicBlock(function);
            while !block.is_null() {
                let mut inst = LLVMGetFirstInstruction(block);
                while !inst.is_null() {
                    instructions += 1;
                    inst = LLVMGetNextInstruction(inst);
                }
                block = LLVMGetNextBasicBlock(block);
            }
            Self {
                context,
                module,
                function,
                form,
                instructions,
            }
        }
    }

    fn borrow(&self) -> Function<'_> {
        // SAFETY: the module is complete, immutable and owned by self.
        unsafe { Function::borrow(self, self.function).unwrap() }
    }

    fn render(&self) -> String {
        // SAFETY: only the text oracle renders the verified live function.
        unsafe {
            let text = LLVMPrintValueToString(self.function);
            let ir = CStr::from_ptr(text).to_string_lossy().into_owned();
            LLVMDisposeMessage(text);
            ir
        }
    }

    // Independent unsigned arithmetic checks the actual sample data reported
    // by each validator. None denotes a poison return.
    fn interpret(&self, inputs: &[u64]) -> Option<u64> {
        let (&shift, samples) = inputs.split_last().unwrap();
        let (mut count, mut sum) = (0, 0);
        for (i, sample) in samples.iter().enumerate() {
            let level = (((sample ^ 32768) / 64) * 3 + 2) / 4;
            let cap = 400 + 8 * i as u64;
            count += u64::from(level > cap);
            sum += level.min(cap);
            if self.form == Form::Mutant && i + 1 == samples.len() && level > cap {
                sum += 1;
            }
        }
        let scaled = match shift {
            0..16 => sum >> shift,
            _ if self.form == Form::Plain => return None,
            _ => 0,
        };
        Some((count << 12) | scaled)
    }
}

impl Drop for Bank {
    fn drop(&mut self) {
        // SAFETY: all borrows ended before the owner can be dropped.
        unsafe {
            LLVMDisposeModule(self.module);
            LLVMContextDispose(self.context);
        }
    }
}

fn budget(cancel: &mut dyn FnMut(&Work) -> bool) -> Budget<'_> {
    Budget {
        limits: Limits {
            steps: 100_000,
            visits: 10_000,
            expressions: 100_000,
            circuit_nodes: 200_000,
            solver_slices: 64,
            ..Limits::default()
        },
        work: Work::default(),
        cancelled: cancel,
    }
}

fn live(
    a: &Function<'_>,
    b: &Function<'_>,
    p: &mut Profile,
) -> (Result<Option<Witness>, Stop>, Work) {
    let mut cx = Context::new();
    let mut cancel = |_: &Work| false;
    let mut budget = budget(&mut cancel);
    cx.set_max_nodes(budget.limits.expressions);
    let answer = refine(a, b, &mut cx, &mut budget, p);
    (answer, budget.work)
}

fn check_witness(a: &Bank, b: &Bank, w: &Witness) {
    let x = a
        .interpret(&w.inputs)
        .expect("a counterexample needs a defined source");
    match w.reason {
        Mismatch::Value => assert_ne!(x, b.interpret(&w.inputs).unwrap()),
        Mismatch::TargetPoison => assert!(b.interpret(&w.inputs).is_none()),
        Mismatch::TargetUb => unreachable!(),
    }
    let mut cancel = |_: &Work| false;
    let mut limits = budget(&mut cancel);
    limits.limits.solver_slices = 0;
    w.replay(
        &a.borrow(),
        &b.borrow(),
        &mut Context::new(),
        &mut limits,
        &mut Profile::default(),
    )
    .unwrap();
}

fn text(a: &Bank, b: &Bank, expected: Option<Mismatch>) -> (u128, u128, u128) {
    let start = Instant::now();
    let (left, right) = (a.render(), b.render());
    let print = start.elapsed().as_nanos();
    let start = Instant::now();
    let pairs = transform::pairs(&left, Some(&right)).unwrap();
    let parse = start.elapsed().as_nanos();
    assert_eq!(pairs.len(), 1);
    let start = Instant::now();
    let answer = transform::verify(&pairs[0], &Config::default().with_minimize(false)).verdict();
    let verify = start.elapsed().as_nanos();
    match answer {
        Verdict::Valid => assert!(expected.is_none()),
        Verdict::Invalid(w) => {
            assert_eq!(Some(w.mismatch), expected);
            let inputs = w
                .inputs
                .iter()
                .map(|(_, _, v)| match v {
                    Shown::Value(n) => n.to_u64().unwrap(),
                    _ => panic!("noundef parameter"),
                })
                .collect();
            check_witness(
                a,
                b,
                &Witness {
                    inputs,
                    target_choices: vec![],
                    reason: w.mismatch,
                },
            );
        }
        other => panic!("unexpected text outcome: {other:?}"),
    }
    (print, parse, verify)
}

fn measure(channels: usize, label: &str, a: &Bank, b: &Bank, expected: Option<Mismatch>) {
    let (f, g) = (a.borrow(), b.borrow());
    let (answer, work) = live(&f, &g, &mut Profile::default());
    let text_verdict = expected.map_or_else(|| "Proved".to_owned(), |why| format!("{why:?}"));
    let verdict = match &answer {
        Ok(w) => {
            assert_eq!(w.as_ref().map(|v| v.reason), expected);
            if let Some(w) = w {
                check_witness(a, b, w);
            }
            text_verdict.clone()
        }
        Err(stop @ (Stop::Search | Stop::Circuit)) if channels > 2 => format!("{stop:?}"),
        Err(stop) => panic!("unexpected live stop: {stop:?}"),
    };
    let inputs = if let Ok(Some(w)) = &answer {
        w.inputs
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        String::new()
    };
    text(a, b, expected);
    let ((), heap) = meter::measure(|| {
        let (result, stats) = live(&f, &g, &mut Profile::default());
        assert_eq!(result, answer);
        assert_eq!(stats, work);
    });
    assert_eq!(heap.live, 0);
    for trial in 0..7 {
        let mut p = Profile::default();
        let start = Instant::now();
        let (result, stats) = live(&f, &g, &mut p);
        let elapsed = start.elapsed().as_nanos();
        assert_eq!(stats, work);
        assert_eq!(result, answer);
        let mut probe = Profile {
            ffi_time: Some(Duration::ZERO),
            ..Profile::default()
        };
        let (timed, charges) = live(&f, &g, &mut probe);
        assert_eq!(timed, answer);
        assert_eq!(charges, work);
        assert_eq!(p.calls, probe.calls);
        let (print, parse, verify) = text(a, b, expected);
        print!(
            "{channels},{label},{trial},{},{},{verdict},{text_verdict}",
            a.instructions, b.instructions
        );
        for n in [
            elapsed,
            p.lowering.as_nanos(),
            p.proof.as_nanos(),
            p.replay.as_nanos(),
            u128::from(p.calls),
            probe.ffi_time.unwrap().as_nanos(),
            heap.calls as u128,
            heap.peak as u128,
            work.steps.into(),
            work.visits.into(),
            work.forks.into(),
            work.expressions as u128,
            work.circuit_nodes as u128,
            work.slices.into(),
            work.conflicts.into(),
            work.propagations.into(),
            print,
            parse,
            verify,
        ] {
            print!(",{n}");
        }
        println!(",{inputs}");
    }
}

fn main() {
    println!("channels,check,trial,source_ops,target_ops,live_result,text_result,live_ns,lower_ns,proof_ns,replay_ns,ffi_calls,instrumented_ffi_ns,allocs,peak_bytes,steps,visits,forks,expressions,aig_nodes,slices,conflicts,propagations,print_ns,parse_ns,text_verify_ns,live_inputs");
    for n in [2, 4, 6, 8] {
        let plain = Bank::new(n, Form::Plain, true);
        let masked = Bank::new(n, Form::Masked, true);
        let mutant = Bank::new(n, Form::Mutant, true);
        let linear = Bank::new(n, Form::Masked, false);
        let linear_plain = Bank::new(n, Form::Plain, false);
        let linear_mutant = Bank::new(n, Form::Mutant, false);
        measure(n, "mask", &plain, &masked, None);
        measure(n, "reverse", &masked, &plain, Some(Mismatch::TargetPoison));
        measure(n, "mutant", &masked, &mutant, Some(Mismatch::Value));
        measure(n, "if_convert", &masked, &linear, None);
        measure(n, "linear_mask", &linear_plain, &linear, None);
        measure(
            n,
            "linear_reverse",
            &linear,
            &linear_plain,
            Some(Mismatch::TargetPoison),
        );
        measure(
            n,
            "linear_mutant",
            &linear,
            &linear_mutant,
            Some(Mismatch::Value),
        );
    }
}

#[test]
fn clipping_paths_agree_and_refutations_replay() {
    let source = Bank::new(2, Form::Plain, true);
    let masked = Bank::new(2, Form::Masked, true);
    let linear = Bank::new(2, Form::Masked, false);
    let mutant = Bank::new(2, Form::Mutant, true);
    for (a, b, expected) in [
        (&source, &masked, None),
        (&masked, &linear, None),
        (&masked, &source, Some(Mismatch::TargetPoison)),
        (&masked, &mutant, Some(Mismatch::Value)),
    ] {
        let (answer, _) = live(&a.borrow(), &b.borrow(), &mut Profile::default());
        let evidence = answer.unwrap();
        assert_eq!(evidence.as_ref().map(|w| w.reason), expected);
        if let Some(w) = evidence {
            check_witness(a, b, &w);
        }
        text(a, b, expected);
    }
}
