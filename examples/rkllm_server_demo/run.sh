#!/bin/sh
# Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
# Use and redistribution are subject to the LICENSE file in the repository root.

set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PIDFILE="$HERE/.rkllm-server.pid"
ARGSFILE="$HERE/.rkllm-server.args"
LOGFILE="$HERE/server.log"
SERVER="$HERE/rkllm-server"

LD_LIBRARY_PATH="$HERE/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_LIBRARY_PATH

usage() {
    cat <<'USAGE'
Usage:
  ./run.sh start [options]   Start in background
  ./run.sh stop              Stop the managed process
  ./run.sh restart [options] Restart; reuse saved options when omitted
  ./run.sh status            Show managed process status
  ./run.sh log [lines]       Show recent server log lines
  ./run.sh [options]         Start in foreground

Server options are passed to rkllm-server, for example:
  ./run.sh start --model /userdata/models/model.rkllm --port 8080
USAGE
}

read_pid() {
    [ -f "$PIDFILE" ] || return 1
    cat "$PIDFILE" 2>/dev/null
}

is_running() {
    pid=$(read_pid) || return 1
    case "$pid" in ""|0|*[!0-9]*) return 1 ;; esac
    kill -0 "$pid" 2>/dev/null || return 1
    exe=$(readlink "/proc/$pid/exe" 2>/dev/null || true)
    [ "$exe" = "$SERVER" ] || [ "$exe" = "$SERVER (deleted)" ]
}

save_args() {
    : > "$ARGSFILE"
    for arg in "$@"; do
        printf '%s\n' "$arg" >> "$ARGSFILE"
    done
}

start_background() {
    if is_running; then
        echo "rkllm-server already running, pid $(read_pid)"
        return 0
    fi
    rm -f "$PIDFILE"
    [ "$#" -gt 0 ] || {
        echo "No server arguments supplied and no saved arguments found." >&2
        usage >&2
        return 2
    }
    save_args "$@"
    cd "$HERE"
    nohup "$SERVER" "$@" >> "$LOGFILE" 2>&1 </dev/null &
    pid=$!
    echo "$pid" > "$PIDFILE"
    sleep 1
    if ! kill -0 "$pid" 2>/dev/null; then
        rm -f "$PIDFILE"
        echo "rkllm-server failed to start; see $LOGFILE" >&2
        tail -n 20 "$LOGFILE" >&2 || true
        return 1
    fi
    echo "rkllm-server started, pid $pid, log $LOGFILE"
}

stop_background() {
    if ! is_running; then
        rm -f "$PIDFILE"
        echo "rkllm-server is not running"
        return 0
    fi
    pid=$(read_pid)
    kill "$pid" 2>/dev/null || true
    count=0
    while is_running && [ "$count" -lt 30 ]; do
        sleep 1
        count=$((count + 1))
    done
    if is_running; then
        echo "rkllm-server did not stop in 30s; sending SIGKILL" >&2
        kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$PIDFILE"
    echo "rkllm-server stopped, pid $pid"
}

run_foreground() {
    if is_running; then
        echo "rkllm-server already running, pid $(read_pid)" >&2
        return 1
    fi
    [ "$#" -gt 0 ] || {
        usage >&2
        return 2
    }
    save_args "$@"
    echo "$$" > "$PIDFILE"
    cd "$HERE"
    exec "$SERVER" "$@"
}

cmd=${1:-}
case "$cmd" in
    start)
        shift
        if [ "$#" -eq 0 ] && [ -s "$ARGSFILE" ]; then
            set --
            while IFS= read -r arg || [ -n "$arg" ]; do
                set -- "$@" "$arg"
            done < "$ARGSFILE"
        fi
        start_background "$@"
        ;;
    stop)
        stop_background
        ;;
    restart)
        shift
        if [ "$#" -gt 0 ]; then
            save_args "$@"
        elif [ -s "$ARGSFILE" ]; then
            set --
            while IFS= read -r arg || [ -n "$arg" ]; do
                set -- "$@" "$arg"
            done < "$ARGSFILE"
        else
            echo "No saved arguments; pass restart options explicitly." >&2
            exit 2
        fi
        stop_background
        start_background "$@"
        ;;
    status)
        if is_running; then
            echo "rkllm-server is running, pid $(read_pid)"
        else
            echo "rkllm-server is not running"
            exit 1
        fi
        ;;
    log)
        shift
        lines=${1:-100}
        tail -n "$lines" "$LOGFILE"
        ;;
    help)
        usage
        ;;
    -h|--help)
        usage
        printf '\n'
        "$SERVER" --help
        ;;
    --version)
        "$SERVER" --version
        ;;
    *)
        run_foreground "$@"
        ;;
esac
