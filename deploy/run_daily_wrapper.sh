#!/bin/bash
# Cron entry point (every 15 min during market hours): activates the venv,
# runs the daily pipeline, logs output. flock prevents overlapping runs if a
# fetch ever takes longer than the 15-minute interval -- a stacked-up second
# run would just double resource usage for no benefit.
cd /home/ec2-user/trade-market
mkdir -p logs
exec flock -n /tmp/trade-market-run.lock -c "
  source /home/ec2-user/venv/bin/activate
  [ -f /home/ec2-user/trade-market/.env.secrets ] && source /home/ec2-user/trade-market/.env.secrets
  python archive/run_daily.py >> logs/\$(date +%F).log 2>&1
"
