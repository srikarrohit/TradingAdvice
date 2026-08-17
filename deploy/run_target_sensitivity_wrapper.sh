#!/bin/bash
# Cron entry point (weekly): re-runs the target-multiplier sensitivity study
# against the accumulated breakout_trades.csv, so the comparison (1.0R vs
# 1.25R vs 1.5R vs partial-exit) stays current as the sample grows. Runs
# after run_backtest_intraday_wrapper.sh (which grows breakout_trades.csv)
# so this always sees the freshest data.
cd /home/ec2-user/trade-market
mkdir -p logs
exec flock -n /tmp/trade-market-target-sensitivity.lock -c "
  source /home/ec2-user/venv/bin/activate
  [ -f /home/ec2-user/trade-market/.env.secrets ] && source /home/ec2-user/trade-market/.env.secrets
  python -m backtest.target_sensitivity >> logs/target_sensitivity_\$(date +%F).log 2>&1
"
