"""Standalone single-instance CLI runner for workload-aware ticket dispatch."""
import time
from src.batch.batch_assigner import run_batch_assignment
from src.config.config import BATCH_INTERVAL_SECONDS


def main() -> None:
    print(f"Starting standalone batch assigner (interval={BATCH_INTERVAL_SECONDS}s)...")
    while True:
        run_batch_assignment()
        time.sleep(BATCH_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()