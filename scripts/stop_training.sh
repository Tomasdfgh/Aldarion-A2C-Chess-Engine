#!/usr/bin/env bash
# Stop all workers. Training resumes from its last candidate (at most 500 steps are lost).
tmux has-session -t aldarion 2>/dev/null || { echo "Not running"; exit 0; }
for window in self opt eval; do tmux send-keys -t "aldarion:$window" C-c; done
sleep 8
tmux kill-session -t aldarion
echo "Stopped"
