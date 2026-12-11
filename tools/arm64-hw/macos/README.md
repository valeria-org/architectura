# M5 Pro hardware campaign

Copy the archive to the rented Mac. From an SSH session, extract it and start the 20-hour campaign with the bundled interpreter and native worker.

```sh
tar -xzf arm64-hw-macos-arm64-verified.tar.gz
cd arm64-hw-macos-arm64
nohup ./run.command >>"$HOME/m5-pro-campaign.log" 2>&1 </dev/null &
```

You can disconnect after launch. To watch progress, run `tail -f "$HOME/m5-pro-campaign.log"`. Leave `ARM64_HW_PRSV` and `ARM64_HW_APFLG` unset for the first run unless you independently know the host's effective settings.

The launcher checks integer addition against the hardware, then saves the single- and double-precision `FCSEL` seed-zero comparisons in `~/m5-pro-results/fcsel-seed-0.json`. It runs up to one native worker per logical CPU (15 on the 15-core M5 Pro). Each worker tests a different instruction form, first with a one-case probe and then in batches of 16,384 cases. Use `--jobs` to change concurrency and `--batch-size` to change the batch size.

The scheduler saves counts, skips and first failures per form in `~/m5-pro-results/os-scheduled/report.json`. Rerunning the launch command after an interruption resumes from the checkpoint with the original deadline. The default 20 hours leaves time to collect results before the rental ends.

For a quick smoke test, run `./run.command --output "$HOME/m5-smoke" --cases-per-form 8`. A foreground launch returns 0 when every form reaches its target, 1 on a mismatch or error, and 2 for incomplete coverage. A first-probe illegal instruction records that form as unsupported in the current execution context.

To replay a recorded failure from the full run, replace the example form name as needed:

```sh
./python/bin/python3 -EsB campaign.py --worker ./arm64-hw \
  --output "$HOME/m5-pro-results/os-scheduled" --replay fcsel_eq_s
```

On a fresh run, the launcher reads the Apple CPU brand and selects the corresponding M1 through M5 AMX model. An M5 Pro selects generation 5. To override the selection, set `ARM64_HW_AMX_GENERATION` to a number from 1 through 5 before launching. An unrecognized brand requires an explicit selection. The effective generation is recorded in `identity.profile_environment`. Checkpoint resumes and failure replays use the saved generation. Older reports and direct worker invocations without a setting use generation 2.

The AFPCR access probe uses the modeled M2 user-space access policy. The report records whether macOS permits that register access during the run.

Before the rental ends, download `m5-pro-results` and `m5-pro-campaign.log` from the account's home directory. Retain the matching bundle to replay findings.
