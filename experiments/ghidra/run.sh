#!/usr/bin/env bash
# Run from any directory. The explicit local installation keeps builds offline
# once Cargo dependencies, the Rust toolchain, JDK and Ghidra are installed.
set -euo pipefail
cd "$(dirname "$0")"
: "${GHIDRA_HOME:?Set GHIDRA_HOME to the unpacked Ghidra 12.0.4 PUBLIC directory}"
if ! grep -Fxq 'application.version=12.0.4' "$GHIDRA_HOME/Ghidra/application.properties"; then
    echo 'Expected Ghidra 12.0.4' >&2
    exit 1
fi
if [[ -n ${JAVA_HOME:-} ]]; then
    export PATH="$JAVA_HOME/bin:$PATH"
fi
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
cp="$scratch"
while IFS= read -r -d '' jar; do
    cp="$cp:$jar"
done < <(find "$GHIDRA_HOME/Ghidra" -name '*.jar' -print0)
javac -proc:none -cp "$cp" -d "$scratch" Compare.java
cargo run --quiet --locked --release > "$scratch/fixture.bin"
java -Djava.awt.headless=true -Duser.home="$scratch" -cp "$cp" Compare "$scratch/fixture.bin"
