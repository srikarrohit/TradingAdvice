#!/bin/bash
# Cron entry point (weekly): re-runs the Market Pressure Score backtest
# (does a higher score predict a better forward return) against the latest
# 60 days of 5-min bars so /backtest/pressure stays current. Weekly, same
# reasoning as run_backtest_intraday_wrapper.sh -- yfinance's 5-min history
# is capped at ~60 calendar days, so the window barely moves day to day.
cd /home/ec2-user/trade-market
mkdir -p logs
exec flock -n /tmp/trade-market-backtest-pressure.lock -c "
  source /home/ec2-user/venv/bin/activate
  [ -f /home/ec2-user/trade-market/.env.secrets ] && source /home/ec2-user/trade-market/.env.secrets
  python -m backtest.pressure_backtest --all-stocks >> logs/backtest_pressure_\$(date +%F).log 2>&1
"
