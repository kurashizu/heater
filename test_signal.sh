#!/bin/bash
cd "$(dirname "$0")"

echo "=== Test 1: headless SIGTERM exit ==="
setsid ./target/release/heater --no-tui </dev/null >/dev/null 2>/tmp/heater_err1.log &
PID1=$!
sleep 3
kill -TERM $PID1 2>/dev/null
sleep 2
if [ -d /proc/$PID1 ]; then
    echo "FAIL: still running"
    kill -9 $PID1 2>/dev/null
else
    echo "PASS: exited cleanly"
fi
echo "--- stderr ---"
cat /tmp/heater_err1.log
echo ""

echo "=== Test 2: headless SIGINT exit ==="
setsid ./target/release/heater --no-tui </dev/null >/dev/null 2>/tmp/heater_err2.log &
PID2=$!
sleep 3
kill -INT $PID2 2>/dev/null
sleep 2
if [ -d /proc/$PID2 ]; then
    echo "FAIL: still running"
    kill -9 $PID2 2>/dev/null
else
    echo "PASS: exited cleanly"
fi
echo "--- stderr ---"
cat /tmp/heater_err2.log
echo ""

echo "=== Test 3: TUI SIGTERM exit ==="
setsid ./target/release/heater --tui </dev/null >/dev/null 2>/tmp/heater_err3.log &
PID3=$!
sleep 3
kill -TERM $PID3 2>/dev/null
sleep 2
if [ -d /proc/$PID3 ]; then
    echo "FAIL: still running"
    kill -9 $PID3 2>/dev/null
else
    echo "PASS: exited cleanly"
fi
echo "--- stderr ---"
cat /tmp/heater_err3.log
echo ""

echo "=== Done ==="
