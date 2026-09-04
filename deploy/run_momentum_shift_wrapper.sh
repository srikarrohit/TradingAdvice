#!/bin/bash
# Cron entry point for the momentum-shift signal (every 5 min, 9:20 AM-3:30 PM
# IST) -- own lock file, independent of the other screeners. First firing of
# the day pays the cost of building today's technical baseline (~2080-ticker
# OHLC fetch); subsequent firings just re-check the last 2 bars, which is fast.
cd /home/ec2-user/trade-market
mkdir -p logs
exec flock -n /tmp/trade-market-momentum-shift-run.lock -c "
  source /home/ec2-user/venv/bin/activate
  [ -f /home/ec2-user/trade-market/.env.secrets ] && source /home/ec2-user/trade-market/.env.secrets
  python archive/run_momentum_shift.py >> logs/momentum_shift_\$(date +%F).log 2>&1
"
