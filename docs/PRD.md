# PRD: Demand Forecasting

## Problem
A grocery chain (Corporación Favorita, Ecuador: 54 stores × 33 product families = 1,782 series) needs daily sales forecasts 14 days ahead to flag stockout risk and propose order quantities.

## Users
- Replenishment planners: per store/family forecast, order-up-to quantity, stockout probability.
- Recruiters/interviewers reading the portfolio (AI/ML Engineer roadmap, project 01). (unverified: audience inferred from AGENTS.md)

## Goals
1. Leakage-safe 14-day direct forecast that clearly beats naive baselines on a rolling-origin backtest (achieved: WAPE 0.113 vs MA28 0.231).
2. Full lifecycle: data pipeline, tuning, backtest, SHAP, MLflow, FastAPI, PostgreSQL logging, dashboard, online accuracy monitoring.
3. Replenishment output: safety stock, order-up-to quantity, days of cover.

## Non-goals
- SKU-level or intermittent-demand forecasting (data is family-level).
- Optimised inventory policy (no costs, lead times or stock in the data; stock on hand is an API input).
- Scheduled retraining or model registry promotion.
