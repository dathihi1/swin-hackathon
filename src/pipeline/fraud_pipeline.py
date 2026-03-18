"""
End-to-end fraud detection pipeline.

Orchestrates data generation, model training, graph building,
agent initialization, and transaction processing. This is the
core engine that ties all components together.
"""

from typing import Dict, List, Optional, Tuple

import pandas as pd
from tqdm import tqdm

from src.data_generator.synthetic_data import (
    generate_users,
    generate_transactions,
    generate_entity_relationships,
    UserProfile,
)
from src.detection.rule_engine import RuleEngine
from src.detection.ml_detector import MLDetector
from src.detection.autoencoder import AutoencoderDetector
from src.detection.lstm_model import LSTMDetector
from src.detection.behavioral_profiler import BehavioralProfiler
from src.graph.graph_analyzer import GraphAnalyzer
from src.agents.transaction_sentinel import TransactionSentinelAgent
from src.agents.behavioral_agent import BehavioralProfilerAgent
from src.agents.graph_investigator import GraphInvestigatorAgent
from src.agents.coordinator import CoordinatorAgent
from src.utils.helpers import Alert, RiskScore, Timer, setup_logging, load_config

logger = setup_logging("pipeline")


class FraudDetectionPipeline:
    """End-to-end fraud detection pipeline with Agentic AI."""

    def __init__(self, config: dict = None):
        if config is None:
            config = load_config()
        self.config = config

        # Detection components
        self.rule_engine = RuleEngine(config)
        self.ml_detector = MLDetector(config)
        self.autoencoder = AutoencoderDetector(config)
        self.lstm_detector = LSTMDetector(config)
        self.behavioral_profiler = BehavioralProfiler(config)
        self.graph_analyzer = GraphAnalyzer(config)

        # Agents
        self.sentinel = TransactionSentinelAgent(
            self.rule_engine, self.ml_detector, self.autoencoder,
        )
        self.behavioral_agent = BehavioralProfilerAgent(
            self.behavioral_profiler, self.lstm_detector,
        )
        self.graph_investigator = GraphInvestigatorAgent(self.graph_analyzer)
        self.coordinator = CoordinatorAgent(
            self.sentinel, self.behavioral_agent, self.graph_investigator, config
        )

        # State
        self.users: List[UserProfile] = []
        self.transactions: Optional[pd.DataFrame] = None
        self.edges: List[dict] = []
        self.is_initialized = False
        self.ml_metrics: dict = {}
        self.ae_metrics: dict = {}
        self.lstm_metrics: dict = {}

    def initialize(self, transactions: pd.DataFrame = None, users: List = None, edges: List = None) -> dict:
        """
        Initialize the pipeline: generate data, train models, build graph.
        Optionally accepts pre-generated data.
        """
        with Timer("Pipeline initialization", logger):
            # Step 1: Generate or use provided data
            if transactions is None:
                logger.info("Generating synthetic data...")
                self.users = generate_users(self.config)
                self.transactions = generate_transactions(self.users, self.config)
                self.edges = generate_entity_relationships(self.users, self.transactions)
            else:
                self.transactions = transactions
                self.users = users or []
                self.edges = edges or []

            # Step 2: Train ML model
            logger.info("Training XGBoost model...")
            self.ml_metrics = self.ml_detector.train(self.transactions)

            # Step 3: Train Autoencoder
            logger.info("Training autoencoder anomaly detector...")
            self.ae_metrics = self.autoencoder.train(self.transactions)

            # Step 4: Train LSTM behavioral model
            logger.info("Training LSTM behavioral model...")
            self.lstm_metrics = self.lstm_detector.train(self.transactions)

            # Step 5: Build behavioral baselines
            logger.info("Building behavioral baselines...")
            self.behavioral_profiler.build_baselines(self.transactions)

            # Step 6: Build entity graph
            logger.info("Building entity relationship graph...")
            self.graph_analyzer.build_graph(self.edges)

            # Step 7: Run graph analytics
            logger.info("Running community detection...")
            self.graph_analyzer.detect_communities()
            self.graph_analyzer.compute_centrality()
            self.graph_analyzer.detect_fraud_rings()

            self.is_initialized = True

        return {
            "transactions_count": len(self.transactions),
            "users_count": len(self.users),
            "ml_metrics": self.ml_metrics,
            "ae_metrics": self.ae_metrics,
            "lstm_metrics": self.lstm_metrics,
            "graph_stats": self.graph_analyzer.get_graph_stats(),
            "behavioral_baselines": len(self.behavioral_profiler.baselines),
            "fraud_rings_detected": len(self.graph_analyzer.fraud_rings),
        }

    def process_transaction(self, transaction: dict) -> dict:
        """Process a single transaction through the full pipeline."""
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")

        context = {"transaction": transaction}
        result = self.coordinator.analyze(context)

        return {
            "transaction_id": transaction.get("transaction_id"),
            "user_id": transaction.get("user_id"),
            "amount": transaction.get("amount"),
            "composite_score": result.score,
            "decision": result.details.get("decision"),
            "agent_scores": result.details.get("agent_scores", {}),
            "alert_id": result.details.get("alert_id"),
            "investigation": result.details.get("investigation"),
        }

    def process_batch(
        self, transactions: pd.DataFrame, show_progress: bool = True
    ) -> List[dict]:
        """Process a batch of transactions."""
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")

        results = []
        iterator = transactions.iterrows()
        if show_progress:
            iterator = tqdm(iterator, total=len(transactions), desc="Processing")

        for _, row in iterator:
            result = self.process_transaction(row.to_dict())
            results.append(result)

        return results

    def run_demo_scenarios(self) -> dict:
        """
        Run the three demo fraud scenarios from the proposal:
        1. Coordinated ring (15 accounts, shared devices/IPs)
        2. Account takeover (sudden behavioral deviation)
        3. Synthetic identity (gradual credit building)
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")

        logger.info("Running demo fraud scenarios...")
        scenarios = {}

        # Scenario 1: Fraud Ring Detection
        ring_txns = self.transactions[self.transactions["fraud_type"] == "fraud_ring"]
        if len(ring_txns) > 0:
            sample = ring_txns.head(5)
            ring_results = self.process_batch(sample, show_progress=False)
            scenarios["fraud_ring"] = {
                "description": "Coordinated ring of 15 accounts sharing 3 devices and 2 IPs",
                "sample_size": len(ring_results),
                "results": ring_results,
                "detected_rings": [
                    {
                        "ring_id": r["ring_id"],
                        "size": r["size"],
                        "risk_score": r["risk_score"],
                    }
                    for r in self.graph_analyzer.fraud_rings
                ],
                "avg_score": sum(r["composite_score"] for r in ring_results) / max(1, len(ring_results)),
            }

        # Scenario 2: Account Takeover
        ato_txns = self.transactions[self.transactions["fraud_type"] == "account_takeover"]
        if len(ato_txns) > 0:
            sample = ato_txns.head(5)
            ato_results = self.process_batch(sample, show_progress=False)
            scenarios["account_takeover"] = {
                "description": "Account takeover with sudden behavioral deviation",
                "sample_size": len(ato_results),
                "results": ato_results,
                "avg_score": sum(r["composite_score"] for r in ato_results) / max(1, len(ato_results)),
            }

        # Scenario 3: Synthetic Identity
        synth_txns = self.transactions[self.transactions["fraud_type"] == "synthetic_identity"]
        if len(synth_txns) > 0:
            # Get late-stage (bust-out) transactions
            sample = synth_txns.tail(5)
            synth_results = self.process_batch(sample, show_progress=False)
            scenarios["synthetic_identity"] = {
                "description": "Synthetic identity gradually building credit history",
                "sample_size": len(synth_results),
                "results": synth_results,
                "avg_score": sum(r["composite_score"] for r in synth_results) / max(1, len(synth_results)),
            }

        # Normal transactions for comparison
        normal_txns = self.transactions[self.transactions["fraud_type"] == "normal"]
        if len(normal_txns) > 0:
            sample = normal_txns.sample(min(10, len(normal_txns)), random_state=42)
            normal_results = self.process_batch(sample, show_progress=False)
            scenarios["normal"] = {
                "description": "Normal legitimate transactions (baseline)",
                "sample_size": len(normal_results),
                "results": normal_results,
                "avg_score": sum(r["composite_score"] for r in normal_results) / max(1, len(normal_results)),
            }

        return scenarios

    def get_dashboard_data(self) -> dict:
        """Get all data needed for the Streamlit dashboard."""
        return {
            "pipeline_stats": {
                "is_initialized": self.is_initialized,
                "total_transactions": len(self.transactions) if self.transactions is not None else 0,
                "total_users": len(self.users),
                "ml_metrics": self.ml_metrics,
                "ae_metrics": self.ae_metrics,
                "lstm_metrics": self.lstm_metrics,
            },
            "agent_stats": self.coordinator.get_stats(),
            "recent_cases": self.coordinator.get_recent_cases(limit=100),
            "graph_stats": self.graph_analyzer.get_graph_stats(),
            "fraud_rings": [
                {
                    "ring_id": r["ring_id"],
                    "size": r["size"],
                    "risk_score": r["risk_score"],
                    "shared_devices": len(r["shared_devices"]),
                    "shared_ips": len(r["shared_ips"]),
                    "users": r["users"],
                }
                for r in self.graph_analyzer.fraud_rings
            ],
            "feature_importance": self.ml_detector.get_feature_importance(),
        }
