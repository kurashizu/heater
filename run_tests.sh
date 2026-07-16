#!/bin/bash
cd /home/krsz/Documents/heater
LOG=/tmp/heater_test_results.txt
> "$LOG"

echo "=== Test 1: headless SIGTERM ===" >> "$LOG"
setsid ./target/release/heater --no-tui </dev/null >/dev/null 2>/dev/null &
PID1=$!
sleep 3
kill -TERM $PID1 2>/dev/null
sleep 2
if [ -d /proc/$PID1 ]; then
    echo "FAIL: still running" >> "$LOG"
    kill -9 $PID1 2>/dev/null
else
    echo "PASS: exited cleanly" >> "$LOG"
fi

echo "=== Test 2: headless SIGINT ===" >> "$LOG"
setsid ./target/release/heater --no-tui </dev/null >/dev/null 2>/dev/null &
PID2=$!
sleep 3
kill -INT $PID2 2>/dev/null
sleep 2
if [ -d /proc/$PID2 ]; then
    echo "FAIL: still running" >> "$LOG"
    kill -9 $PID2 2>/dev/null
else
    echo "PASS: exited cleanly" >> "$LOG"
fi

echo "=== Test 3: TUI SIGTERM ===" >> "$LOG"
setsid ./target/release/heater --tui </dev/null >/dev/null 2>/dev/null &
PID3=$!
sleep 3
kill -TERM $PID3 2>/dev/null
sleep 2
if [ -d /proc/$PID3 ]; then
    echo "FAIL: still running" >> "$LOG"
    kill -9 $PID3 2>/dev/null
else
    echo "PASS: exited cleanly" >> "$LOG"
fi

echo "=== All done ===" >> "$LOG"
