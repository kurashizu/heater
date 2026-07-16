#!/bin/bash
# Minimal test: run heater headless, kill after 3s, report exit
cd /home/krsz/Documents/heater
./target/release/heater --no-tui </dev/null >/dev/null 2>/dev/null &
PID=$!
sleep 3
kill -TERM $PID
wait $PID 2>/dev/null
RC=$?
echo "EXIT_CODE=$RC"
