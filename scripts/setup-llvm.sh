# Optional setup for building the archsem-llvm backend on Linux and macOS.
#
# Source it so the exported variable reaches your shell:
#
#   . scripts/setup-llvm.sh [LLVM_PREFIX]
#
# archsem-llvm is not part of the default workspace build; it needs a local
# LLVM install whose major version matches the llvm-sys dependency in
# archsem-llvm/Cargo.toml. This finds and checks such an install, then exports
# LLVM_SYS_<ver>_PREFIX. The install is taken from the argument, then
# $LLVM_SYS_<ver>_PREFIX, then llvm-config-<major> / llvm-config on PATH, then
# /usr/lib/llvm-<major> (apt.llvm.org) and Homebrew's llvm@<major>.
#
# On Windows use scripts/setup-llvm.ps1 instead.

_archsem_llvm_setup() {
    _repo=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE:-$0}")/.." && pwd) || return 1
    _sys=$(sed -n 's/^llvm-sys *= *{[^}]*version *= *"\([0-9][0-9]*\)".*/\1/p' \
        "$_repo/architectura/Cargo.toml" | head -n 1)
    if [ -z "$_sys" ]; then
        echo "setup-llvm: cannot find the llvm-sys version in architectura/Cargo.toml" >&2
        return 1
    fi
    _major=$((_sys / 10))
    _var="LLVM_SYS_${_sys}_PREFIX"
    echo "==> architectura (llvm feature) uses llvm-sys $_sys (LLVM $_major); prefix variable $_var"

    _candidates=""
    if [ -n "$1" ]; then
        _candidates="$1"
    else
        eval "_from_env=\${$_var:-}"
        [ -n "$_from_env" ] && _candidates="$_from_env"
        for _tool in "llvm-config-$_major" llvm-config; do
            if command -v "$_tool" >/dev/null 2>&1; then
                _candidates="$_candidates $("$_tool" --prefix)"
            fi
        done
        _candidates="$_candidates /usr/lib/llvm-$_major"
        if command -v brew >/dev/null 2>&1; then
            _candidates="$_candidates $(brew --prefix "llvm@$_major" 2>/dev/null)"
        fi
    fi

    _root=""
    for _candidate in $_candidates; do
        [ -x "$_candidate/bin/llvm-config" ] || continue
        _version=$("$_candidate/bin/llvm-config" --version)
        if [ "${_version%%.*}" = "$_major" ]; then
            _root=$_candidate
            break
        fi
        echo "setup-llvm: skipping $_candidate (LLVM $_version, need $_major.x)" >&2
    done
    if [ -z "$_root" ]; then
        echo "setup-llvm: no LLVM $_major install with bin/llvm-config found." >&2
        echo "  Debian/Ubuntu: https://apt.llvm.org (llvm.sh $_major), plus" >&2
        echo "    libpolly-$_major-dev libedit-dev libffi-dev libxml2-dev libzstd-dev zlib1g-dev" >&2
        echo "  macOS: brew install llvm@$_major" >&2
        return 1
    fi
    echo "==> found LLVM $("$_root/bin/llvm-config" --version) at $_root"

    # Check that every system library llvm-config asks for can be linked.
    _cc=${CC:-cc}
    if command -v "$_cc" >/dev/null 2>&1; then
        _missing=""
        for _flag in $("$_root/bin/llvm-config" --system-libs --link-static); do
            case $_flag in
                -l*)
                    printf 'int main(void){return 0;}\n' |
                        "$_cc" -x c - -o /dev/null "$_flag" >/dev/null 2>&1 ||
                        _missing="$_missing ${_flag#-l}"
                    ;;
            esac
        done
        if [ -n "$_missing" ]; then
            echo "setup-llvm: cannot link system libraries LLVM needs:$_missing" >&2
            echo "  Install their development packages (see the list above), then re-run." >&2
            return 1
        fi
    fi

    export "$_var=$_root"
    echo
    echo "  $_var=$_root"
    echo
    echo "Ready in this shell:  cargo +1.88.0 test --locked -p architectura --features llvm,x86,arm64 --test llvm_shared_conformance"
}

_archsem_llvm_setup "$@"
_archsem_llvm_status=$?
unset -f _archsem_llvm_setup
unset _repo _sys _major _var _candidates _from_env _tool _root _candidate _version _cc \
    _missing _flag
# `return` when sourced; `exit` when run directly (which cannot export).
return "$_archsem_llvm_status" 2>/dev/null || exit "$_archsem_llvm_status"
