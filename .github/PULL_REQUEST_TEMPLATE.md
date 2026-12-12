## Summary

<!-- Briefly describe what this change does and why. -->

## Verification

- [ ] `cargo +1.100.0 fmt --all -- --check`
- [ ] `cargo +1.100.0 clippy --locked --workspace --all-targets --features architectura/full,architectura-core/serde,architectura-lang/serde,archsem-capi/symex -- -D warnings`
- [ ] Relevant crate and `.asem` conformance/parity tests pass (`cargo +1.100.0 test ...`)
- [ ] No hardcoded host-specific undefined behavior, build outputs, or binary samples added

## Contributor licence

External contributors retain copyright and grant an exclusive worldwide licence for the full copyright term under the [Valeria Research Institute Exclusive Contributor Licence v2.0](https://github.com/valeria-org/.github/blob/464e2dd4a56d4b18e1152f6363aeb16cd93ad9ca/CLA.md). Read the terms before contributing. Follow the bot’s instructions to record acceptance for the current revision. The Institute’s registration is pending. Confirm the recipient and any required paperwork privately before merge. Do not post signed documents or personal information here.
