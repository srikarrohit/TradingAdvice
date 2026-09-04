#!/bin/bash
# Cron entry point for the portfolio sell-signal check (every 5 min, 9:15
# AM-3:30 PM IST) -- own lock file, independent of the other screeners. Only
# fetches OHLC for symbols someone actually holds, so it stays cheap even at
# a 5-min cadence.
cd /home/ec2-user/trade-market
mkdir -p logs
exec flock -n /tmp/trade-market-sell-alerts-run.lock -c "
  source /home/ec2-user/venv/bin/activate
  [ -f /home/ec2-user/trade-market/.env.secrets ] && source /home/ec2-user/trade-market/.env.secrets
  python archive/run_sell_alerts.py >> logs/sell_alerts_\$(date +%F).log 2>&1
"
