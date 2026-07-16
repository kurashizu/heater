#!/usr/bin/env bash
set -eu
cd /home/krsz/Documents/heater
BIN=./target/release/heater
R=/tmp/heater_results.txt

echo "=== Signal Test Results ===" > "$R"

# Test 1
$BIN --no-tui </dev/null >/dev/null 2>/dev/null &
P1=$!; sleep 3; kill -TERM "$P1" 2>/dev/null; sleep 2
if kill -0 "$P1" 2>/dev/null; then
    echo "FAIL headless-SIGTERM" >> "$R"; kill -9 "$P1" 2>/dev/null; wait "$P1" 2>/dev/null
else
    echo "PASS headless-SIGTERM" >> "$R"
fi

# Test 2
$BIN --no-tui </dev/null >/dev/null 2>/dev/null &
P2=$!; sleep 3; kill -INT "$P2" 2>/dev/null; sleep 2
if kill -0 "$P2" 2>/dev/null; then
    echo "FAIL headless-SIGINT" >> "$R"; kill -9 "$P2" 2>/dev/null; wait "$P2" 2>/dev/null
else
    echo "PASS headless-SIGINT" >> "$R"
fi

# Test 3
$BIN --tui </dev/null >/dev/null 2>/dev/null &
P3=$!; sleep 3; kill -TERM "$P3" 2>/dev/null; sleep 2
if kill -0 "$P3" 2>/dev/null; then
    echo "FAIL tui-SIGTERM" >> "$R"; kill -9 "$P3" 2>/dev/null; wait "$P3" 2>/dev/null
else
    echo "PASS tui-SIGTERM" >> "$R"
fi

echo "DONE" >> "$R"
