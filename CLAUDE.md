# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Agentic AI Fraud Detection System built for an AWS hackathon. Multi-layer detection pipeline with autonomous AI agents using the ReAct pattern. Detects three fraud scenarios: coordinated rings (shared devices/IPs), account takeover (behavioral deviation), and synthetic identity (gradual bust-out).

## Commands

```bash
# Setup
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt

# Run full demo (generates data, trains XGBoost, builds graph, runs agent analysis)
python main.py

# Generate synthetic data only
python main.py --generate

# Launch Streamlit dashboard
python main.py --dashboard
# Opens at http://localhost:8501
```

## Architecture

### Detection Stack (bottom-up)

```
Transaction
    |
    v
+-- Detection Layer (scores independently) --+
|  RuleEngine        8 configurable rules     |
|  MLDetector        XGBoost binary classifier |
|  BehavioralProfiler  Per-user stat baselines |
|  GraphAnalyzer     NetworkX + Louvain        |
+-----------+-----------+----------+----------+
            |           |          |
            v           v          v
+-- Agent Layer (ReAct pattern) --------------+
|  TransactionSentinel  rule + ML scoring     |
|  BehavioralAgent      ATO deviation check   |
|  GraphInvestigator    ring membership check  |
+-----------+-----------+----------+----------+
            |           |          |
            v           v          v
      CoordinatorAgent
      (confidence-weighted synthesis, decision)
            |
            v
      Alert (frozen dataclass with case report)
```

### Data Flow

`FraudDetectionPipeline` (`src/pipeline/fraud_pipeline.py`) is the entry point. It:
1. Generates synthetic data (1000 users, 50k transactions)
2. Trains XGBoost on 15 engineered features
3. Builds per-user behavioral baselines (mean/std of amounts, hours, devices, velocity)
4. Constructs entity relationship graph and runs Louvain community detection
5. Wires up all agents and the coordinator

Each transaction flows: `process_transaction()` -> `CoordinatorAgent.analyze()` -> dispatches to all 3 sub-agents -> `_synthesize_scores()` (confidence-weighted average, 1.2x boost if 2+ agents flag) -> decision based on thresholds.

### Decision Thresholds (configurable in `config/config.yaml`)

- `< 0.3` -> APPROVE
- `0.3 - 0.85` -> INVESTIGATE (triggers deep investigation)
- `>= 0.85` -> DECLINE

### Key Design Patterns

- **Immutable data**: All core types (`RiskScore`, `Alert`, `AgentTrace`) are frozen dataclasses in `src/utils/helpers.py`
- **ReAct loop**: `BaseAgent` provides `think()` -> `act()` -> `observe()` with full audit trace
- **Confidence-weighted synthesis**: Coordinator weights scores by each agent's confidence, not equal average
- **Multi-signal boosting**: If 2+ agents score > 0.5, composite boosted by 1.2x

## Configuration

All hyperparameters live in `config/config.yaml`:
- `data_generation.*` - user counts, fraud ratios, ring parameters
- `detection.rule_engine.*` - rule thresholds (amounts, velocity, hours)
- `detection.ml_model.*` - XGBoost hyperparameters
- `detection.behavioral.*` - deviation threshold (default 2.5 std devs)
- `graph.*` - community detection resolution, centrality threshold, min ring size
- `agents.coordinator.decision_thresholds.*` - approve/investigate/decline cutoffs

## ML Features (15 total)

Defined in `config.yaml` under `preprocessing.feature_columns`: `amount`, `hour_of_day`, `day_of_week`, `is_international`, `device_risk_score`, `ip_risk_score`, `session_duration`, `login_frequency`, `transaction_velocity_1h`, `transaction_velocity_24h`, `avg_amount_7d`, `amount_deviation`, `unique_merchants_24h`, `unique_devices_7d`.

## Dashboard

Streamlit app in `dashboard/app.py` with pages: Overview (metrics, feature importance), Live Detection (real-time analysis), Agent Traces (ReAct steps), Graph Analysis (entity relationships), Case Management (alert history).

## Current State

- Tests directory exists but is empty (0% coverage)
- LSTM/Transformer models are configured but not implemented (XGBoost only)
- Dashboard is partially implemented
- No model persistence/loading between runs
