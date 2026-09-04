#!/bin/bash
# Cron entry point for the pre-market outlook. Own lock file -- independent
# of the other two screeners (equity pipeline uses yfinance, F&O uses Kite
# historical data, this uses Kite quotes + fresh news -- no shared resource
# contention between them, but each still needs its own overlap protection).
cd /home/ec2-user/trade-market
mkdir -p logs
exec flock -n /tmp/trade-market-premarket-run.lock -c "
  source /home/ec2-user/venv/bin/activate
  [ -f /home/ec2-user/trade-market/.env.secrets ] && source /home/ec2-user/trade-market/.env.secrets
  python archive/run_premarket.py >> logs/premarket_\$(date +%F).log 2>&1
"
