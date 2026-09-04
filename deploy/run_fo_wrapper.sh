#!/bin/bash
# Cron entry point for the F&O/commodities screener. Separate lock file from
# run_daily_wrapper.sh -- they use different data sources (Kite vs yfinance)
# and can safely run concurrently, but each needs its own overlap protection.
cd /home/ec2-user/trade-market
mkdir -p logs
exec flock -n /tmp/trade-market-fo-run.lock -c "
  source /home/ec2-user/venv/bin/activate
  [ -f /home/ec2-user/trade-market/.env.secrets ] && source /home/ec2-user/trade-market/.env.secrets
  python archive/run_fo_commodities.py >> logs/fo_\$(date +%F).log 2>&1
"
