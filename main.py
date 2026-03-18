"""
Main entry point for the Agentic AI Fraud Detection System.

Usage:
    python main.py              # Run full demo
    python main.py --generate   # Generate data only
    python main.py --dashboard  # Launch Streamlit dashboard
"""

import argparse
import json
import sys

from src.pipeline.fraud_pipeline import FraudDetectionPipeline
from src.data_generator.synthetic_data import save_generated_data
from src.utils.helpers import setup_logging

logger = setup_logging("main")


def run_demo():
    """Run the full fraud detection demo."""
    logger.info("Agentic AI Fraud Detection System - Demo")
    logger.info("=" * 50)

    # Initialize pipeline
    pipeline = FraudDetectionPipeline()
    init_results = pipeline.initialize()

    logger.info("\n--- Initialization Results ---")
    logger.info(f"Transactions: {init_results['transactions_count']}")
    logger.info(f"Users: {init_results['users_count']}")
    logger.info(f"Behavioral baselines: {init_results['behavioral_baselines']}")
    logger.info(f"Graph stats: {init_results['graph_stats']}")
    logger.info(f"ML AUC-ROC: {init_results['ml_metrics'].get('auc_roc', 0):.4f}")
    logger.info(f"Fraud rings detected: {init_results['fraud_rings_detected']}")

    # Run demo scenarios
    logger.info("\n--- Running Demo Fraud Scenarios ---")
    scenarios = pipeline.run_demo_scenarios()

    for scenario_name, data in scenarios.items():
        logger.info(f"\n[{scenario_name.upper()}]")
        logger.info(f"  Description: {data['description']}")
        logger.info(f"  Samples analyzed: {data['sample_size']}")
        logger.info(f"  Average risk score: {data['avg_score']:.3f}")

        if "detected_rings" in data:
            for ring in data["detected_rings"]:
                logger.info(
                    f"  Ring {ring['ring_id']}: {ring['size']} members, "
                    f"risk {ring['risk_score']:.3f}"
                )

        for result in data["results"][:3]:
            logger.info(
                f"  Transaction {result['transaction_id'][:8]}... "
                f"-> {result['decision'].upper()} "
                f"(score: {result['composite_score']:.3f})"
            )

    # Print agent stats
    stats = pipeline.coordinator.get_stats()
    logger.info("\n--- Agent Processing Stats ---")
    logger.info(f"Total processed: {stats['total_processed']}")
    logger.info(f"Approved: {stats['approved']}")
    logger.info(f"Investigated: {stats['investigated']}")
    logger.info(f"Declined: {stats['declined']}")

    # Print a sample case report
    cases = pipeline.coordinator.get_recent_cases(limit=1)
    if cases:
        logger.info("\n--- Sample Case Report ---")
        logger.info(cases[0].get("case_report", "No report"))

    return pipeline


def main():
    parser = argparse.ArgumentParser(description="Agentic AI Fraud Detection System")
    parser.add_argument("--generate", action="store_true", help="Generate synthetic data only")
    parser.add_argument("--dashboard", action="store_true", help="Launch Streamlit dashboard")
    args = parser.parse_args()

    if args.generate:
        logger.info("Generating synthetic data...")
        save_generated_data()
        logger.info("Data generation complete.")
        return

    if args.dashboard:
        import subprocess
        subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            "dashboard/app.py",
            "--server.port", "8501",
        ])
        return

    run_demo()


if __name__ == "__main__":
    main()
