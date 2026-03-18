# Agentic AI Fraud Detection System - Implementation Plan

## Project Overview

Multi-layer fraud detection system with autonomous AI agents, built as a demo
prototype for the AWS hackathon. Detects coordinated fraud rings, account
takeover, and synthetic identity fraud.

## Architecture

```
Transaction Stream
       |
       v
[Data Ingestion] --> [Feature Engineering] --> [Multi-Model Detection]
                                                        |
                            +---------------------------+---------------------------+
                            |                           |                           |
                     [Rule Engine]              [XGBoost ML]              [Behavioral LSTM]
                            |                           |                           |
                            +---------------------------+---------------------------+
                                                        |
                                                        v
                                            [Agentic AI Orchestration]
                                                        |
                    +-----------------------------------+-----------------------------------+
                    |                    |                    |                               |
          [Transaction           [Behavioral          [Graph                        [Coordinator
           Sentinel]              Profiler]         Investigator]                      Agent]
                    |                    |                    |                               |
                    +-----------------------------------+-----------------------------------+
                                                        |
                                                        v
                                                [Case Management]
                                                        |
                                                        v
                                              [Streamlit Dashboard]
```

## Component Breakdown

### Phase 1: Foundation
1. **Synthetic Data Generator** (`src/data_generator/`)
   - Generate users, devices, IPs, merchants
   - Normal transaction patterns
   - Fraud ring patterns (15 accounts, shared devices/IPs)
   - Account takeover sequences (behavioral shifts)
   - Synthetic identity patterns (gradual credit building)

2. **Configuration** (`config/config.yaml`)
   - All hyperparameters centralized
   - Detection thresholds, model params, agent settings

### Phase 2: Detection Layer
3. **Rule Engine** (`src/detection/rule_engine.py`)
   - High-amount transactions
   - Velocity checks (1h, 24h windows)
   - International transaction flags
   - New device + high amount
   - Odd-hours activity

4. **ML Detector** (`src/detection/ml_detector.py`)
   - XGBoost binary classifier
   - Feature importance tracking
   - Probability-based scoring

5. **Behavioral Profiler** (`src/detection/behavioral_profiler.py`)
   - Per-user behavioral baselines (statistical)
   - Deviation detection from established patterns
   - Session/device/timing anomalies

### Phase 3: Graph Analysis
6. **Graph Analyzer** (`src/graph/graph_analyzer.py`)
   - NetworkX-based entity relationship graph
   - Community detection (Louvain algorithm)
   - Centrality metrics (betweenness, degree)
   - Fraud ring identification
   - Shared entity analysis

### Phase 4: Agentic AI
7. **Base Agent** (`src/agents/base_agent.py`)
   - Abstract agent interface with tool-use pattern
   - ReAct (Reasoning + Acting) loop
   - Confidence scoring, audit logging

8. **Transaction Sentinel** (`src/agents/transaction_sentinel.py`)
   - Real-time scoring via rule + ML engines
   - Dynamic threshold adjustment
   - Alert generation

9. **Behavioral Agent** (`src/agents/behavioral_agent.py`)
   - Behavioral deviation analysis
   - Account takeover detection
   - Session anomaly flagging

10. **Graph Investigator** (`src/agents/graph_investigator.py`)
    - Graph traversal for flagged entities
    - Community analysis
    - Fraud ring probability assessment

11. **Coordinator Agent** (`src/agents/coordinator.py`)
    - Signal synthesis from all agents
    - Autonomous accept/investigate/decline decisions
    - Case report generation
    - Escalation logic

### Phase 5: Integration
12. **Pipeline** (`src/pipeline/fraud_pipeline.py`)
    - End-to-end orchestration
    - Feature extraction
    - Multi-model scoring cascade
    - Agent coordination

13. **Dashboard** (`dashboard/app.py`)
    - Real-time alerts feed
    - Agent investigation traces
    - Graph visualizations
    - Case management interface
    - System metrics

## Fraud Scenarios (Demo)
1. **Coordinated Ring**: 15 accounts sharing 3 devices and 2 IPs
2. **Account Takeover**: Sudden behavioral deviation in established user
3. **Synthetic Identity**: Gradual credit history building with anomalous patterns

## Tech Stack (Demo/Local)
| Production (AWS)          | Demo (Local)           |
|---------------------------|------------------------|
| Amazon Kinesis            | In-memory queue        |
| Amazon Neptune            | NetworkX               |
| Amazon SageMaker          | scikit-learn / XGBoost |
| Amazon Bedrock Agents     | ReAct pattern (local)  |
| DynamoDB                  | SQLite / dict store    |
| React Dashboard           | Streamlit              |
| CloudWatch                | Python logging         |
