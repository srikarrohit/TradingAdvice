#!/bin/bash
# Cron entry point (weekly): re-runs the intraday breakout backtest against
# the latest 60 days of 5-min bars so /backtest/intraday stays current as
# the sample grows, rather than showing a stale one-off run forever. Weekly,
# not daily, because yfinance's 5-min history is capped at ~60 calendar days
# -- the backtest window barely moves day to day, so a tighter cadence would
# just burn compute for no new information.
#
# --all-stocks: full NSE universe (~2000+ symbols), not just the most liquid
# 40 -- runs Saturday 02:00 UTC specifically because markets are closed and
# there's no live-pipeline contention; even on a slower EC2 instance than the
# dev machine this benchmarked on (~35 min of simulation time), there's
# nearly two full days of headroom before Monday's trading-hours cron jobs.
cd /home/ec2-user/trade-market
mkdir -p logs
exec flock -n /tmp/trade-market-backtest-intraday.lock -c "
  source /home/ec2-user/venv/bin/activate
  [ -f /home/ec2-user/trade-market/.env.secrets ] && source /home/ec2-user/trade-market/.env.secrets
  python -m backtest.intraday_backtest --all-stocks >> logs/backtest_intraday_\$(date +%F).log 2>&1
"
