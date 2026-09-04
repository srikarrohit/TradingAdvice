#!/bin/bash
# Cron entry point for the scalp signal (every 5 min, 9:15 AM-3:30 PM IST) --
# own lock file, independent of the other screeners. Shares the once-a-day
# technical baseline cache with momentum-shift (common/technical_baseline.py).
cd /home/ec2-user/trade-market
mkdir -p logs
exec flock -n /tmp/trade-market-scalp-run.lock -c "
  source /home/ec2-user/venv/bin/activate
  [ -f /home/ec2-user/trade-market/.env.secrets ] && source /home/ec2-user/trade-market/.env.secrets
  python archive/run_scalp.py >> logs/scalp_\$(date +%F).log 2>&1
"
