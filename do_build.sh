#!/bin/bash
cd /home/krsz/Documents/heater
cargo build --release > /tmp/build_out.txt 2>&1
echo "BUILD_EXIT=$?" >> /tmp/build_out.txt
