#!/usr/bin/env bash
# Signal exit test - run this and paste the output
cd /home/krsz/Documents/heater
BIN=./target/release/heater
PASS=0; FAIL=0

check() {
    local pid=$1 label=$2
    sleep 2
    if kill -0 "$pid" 2>/dev/null; then
        echo "  FAIL: $label (pid $pid still alive, killing -9)"
        kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
        FAIL=$((FAIL+1))
    else
        echo "  PASS: $label"
        PASS=$((PASS+1))
    fi
}

echo "--- Test 1: headless + SIGTERM ---"
$BIN --no-tui </dev/null >/dev/null 2>/dev/null &
PID=$!; sleep 3; kill -TERM $PID 2>/dev/null; check $PID "headless SIGTERM"

echo "--- Test 2: headless + SIGINT ---"
$BIN --no-tui </dev/null >/dev/null 2>/dev/null &
PID=$!; sleep 3; kill -INT $PID 2>/dev/null; check $PID "headless SIGINT"

echo "--- Test 3: TUI + SIGTERM ---"
$BIN --tui </dev/null >/dev/null 2>/dev/null &
PID=$!; sleep 3; kill -TERM $PID 2>/dev/null; check $PID "TUI SIGTERM"

echo ""
echo "=== Result: $PASS passed, $FAIL failed ==="
