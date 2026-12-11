mod afpcr;
mod inputs;
mod model;

use serde_json::{json, Value};
use std::io::{BufWriter, Write};

struct Form {
    name: &'static str,
    word: u32,
    memory: bool,
}
include!(concat!(env!("OUT_DIR"), "/forms.rs"));

fn m5_fp_profile() -> bool {
    static M5: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *M5.get_or_init(|| std::env::var("ARM64_HW_FP_PROFILE").as_deref() == Ok("m5-pro"))
}

pub(crate) fn is_memory(word: u32) -> bool {
    FORMS.iter().any(|form| form.memory && form.word == word)
}

#[cfg(native_worker)]
fn observe(form: &Form, input: &[u64; 12]) -> Result<[u64; 5], String> {
    unsafe extern "C" {
        fn archsem_native(word: u32, input: *const u64, output: *mut u64) -> i32;
        fn archsem_memory(word: u32, input: *const u64, output: *mut u64) -> i32;
    }
    let mut out = [0; 5];
    let adapter = if form.memory {
        archsem_memory
    } else {
        archsem_native
    };
    // Both adapters use fixed-size arrays, synchronously, and dispatch on a catalog word.
    let rc = unsafe { adapter(form.word, input.as_ptr(), out.as_mut_ptr()) };
    if rc == 0 {
        Ok(out)
    } else {
        Err(format!("native adapter returned {rc}"))
    }
}

#[cfg(not(native_worker))]
fn observe(_: &Form, _: &[u64; 12]) -> Result<[u64; 5], String> {
    Err("native comparison requires little-endian AArch64 Linux or macOS".into())
}

fn hex(values: &[u64]) -> Vec<String> {
    values.iter().map(|value| format!("{value:016x}")).collect()
}

// Fixed record: little-endian word, seed, 12 input limbs, 5 observed limbs.
fn capture(form: &Form, first: u64, count: u64, model_only: bool) -> Result<(), String> {
    let model = model_only
        .then(|| model::Model::new(form.word))
        .transpose()?;
    let mut out = BufWriter::new(std::io::stdout().lock());
    for seed in first..=first + (count - 1) {
        let input = inputs::input(form.word, seed);
        let observed = match &model {
            Some(model) => model.run(&input)?,
            None => observe(form, &input)?,
        };
        out.write_all(&form.word.to_le_bytes())
            .map_err(|e| e.to_string())?;
        for limb in std::iter::once(seed).chain(input).chain(observed) {
            out.write_all(&limb.to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
    }
    out.flush().map_err(|e| e.to_string())
}

fn run(form: &Form, first: u64, count: u64, model_only: bool) -> Value {
    let model = match model::Model::new(form.word) {
        Ok(model) => model,
        Err(e) => return json!({"status":"error","tested":0,"seed":first,"detail":e}),
    };
    for tested in 0..count {
        let seed = first + tested;
        let input = inputs::input(form.word, seed);
        let error = |detail: String| {
            json!({"status":"error", "tested":tested,
            "seed":seed, "detail":detail, "word":format!("{:08x}", form.word), "input":hex(&input)})
        };
        let expected = match model.run(&input) {
            Ok(value) => value,
            Err(e) => return error(e),
        };
        if model_only {
            return json!({"status":"model_only","name":form.name,"word":format!("{:08x}", form.word),
                "seed":seed,"input":hex(&input),"model":hex(&expected)});
        }
        let actual = match observe(form, &input) {
            Ok(value) => value,
            Err(e) => return error(e),
        };
        if actual != expected {
            return json!({"status":"mismatch","tested":tested,"seed":seed,"name":form.name,
                "word":format!("{:08x}", form.word),"input":hex(&input),"model":hex(&expected),
                "hardware":hex(&actual)});
        }
    }
    json!({"status":"pass","tested":count})
}

fn cli(args: &[String]) -> Result<(), String> {
    if std::env::var_os("ARM64_HW_FP_PROFILE").is_some() && !m5_fp_profile() {
        return Err("unsupported ARM64_HW_FP_PROFILE (expected m5-pro)".into());
    }
    if args == ["list"] {
        for form in FORMS {
            println!("{}", form.name);
        }
        return Ok(());
    }
    // Export reference-only cases for independent adapter validation off-target.
    if let [cmd, first, count] = args
        && cmd == "corpus"
    {
        let first = first.parse::<u64>().map_err(|e| e.to_string())?;
        let count = count.parse::<u64>().map_err(|e| e.to_string())?;
        if count == 0 || first.checked_add(count - 1).is_none() {
            return Err("empty or overflowing seed range".into());
        }
        for form in FORMS {
            for offset in 0..count {
                let mut record = run(form, first + offset, 1, true);
                record["name"] = json!(form.name);
                println!("{record}");
            }
        }
        return Ok(());
    }
    let (name, seed, count, model_only) =
        match args {
            [cmd, name, seed] if cmd == "case" => (name, seed, 1, true),
            [cmd, name, seed, count] if matches!(cmd.as_str(), "run" | "capture" | "capture-model") => (
                name,
                seed,
                count.parse::<u64>().map_err(|e| e.to_string())?,
                false,
            ),
            _ => return Err(
                "usage: arm64-hw list | case NAME SEED | corpus SEED COUNT | {run|capture|capture-model} NAME SEED COUNT"
                    .into(),
            ),
        };
    let form = FORMS
        .iter()
        .find(|form| form.name == name)
        .ok_or_else(|| format!("unknown form {name}"))?;
    let seed: u64 = seed.parse().map_err(|_| "invalid u64 seed")?;
    if count == 0 || seed.checked_add(count - 1).is_none() {
        return Err("empty or overflowing seed range".into());
    }
    if matches!(args[0].as_str(), "capture" | "capture-model") {
        return capture(form, seed, count, args[0] == "capture-model");
    }
    println!("{}", run(form, seed, count, model_only));
    Ok(())
}

fn main() {
    if let Err(e) = cli(&std::env::args().skip(1).collect::<Vec<_>>()) {
        eprintln!("{e}");
        std::process::exit(2);
    }
}
