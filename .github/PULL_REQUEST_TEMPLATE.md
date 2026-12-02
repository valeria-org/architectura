## Summary

<!-- Briefly describe what this change does and why. -->

## Verification

- [ ] `cargo +1.88.0 fmt --all -- --check`
- [ ] `cargo +1.88.0 clippy --locked --workspace --all-targets --all-features --exclude archsem-llvm -- -D warnings`
- [ ] Relevant crate and `.asem` conformance/parity tests pass (`cargo +1.88.0 test ...`)
- [ ] No hardcoded host-specific undefined behavior, build outputs, or binary samples added

## Contributor License Agreement

- [ ] I have read and agree to the [Valeria Labs Contributor License Agreement](CLA.md).
