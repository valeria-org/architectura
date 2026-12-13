## Summary

<!-- Briefly describe what this change does and why. -->

## Verification

- [ ] `cargo +1.100.0 fmt --all -- --check`
- [ ] `cargo +1.100.0 clippy --locked --workspace --all-targets --features architectura/full,architectura-core/serde,architectura-lang/serde,archsem-capi/symex -- -D warnings`
- [ ] Relevant crate and `.asem` conformance/parity tests pass (`cargo +1.100.0 test ...`)
- [ ] No hardcoded host-specific undefined behavior, build outputs, or binary samples added

## Contributor licence

External contributors keep copyright and grant exclusive worldwide rights for the full copyright term, including commercial use and relicensing. Read the [Valeria Research Institute Exclusive Contributor Licence v3.0](https://github.com/valeria-org/.github/blob/5aaf10f9e70461e5d678f9f4024314bf317696ea/CLA.md). Registration is pending. If you agree, post the bot’s exact statement as a new comment for the current revision. The comment and receipt are public.
