#!/bin/sh
set -eu
bundle=$(CDPATH= cd -- "$(dirname "$0")" && pwd -P)
/usr/bin/caffeinate -i -w "$$" </dev/null >/dev/null 2>&1 &
exec "$bundle/python/bin/python3" -EsB "$bundle/start.py" "$@"
