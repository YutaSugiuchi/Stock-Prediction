from __future__ import annotations

import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import schedule

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.swing.config import load_config


def run_job() -> None:
    now = datetime.now()
    if now.weekday() >= 5:
        logging.info("Weekend (%s); skipping paper trading run.", now.strftime("%Y-%m-%d"))
        return
    logging.info("=== Starting scheduled daily paper trading job (%s) ===", now.strftime("%Y-%m-%d %H:%M:%S"))
    py_exe = str(ROOT / "venv2" / "Scripts" / "python.exe")
    script = str(ROOT / "scripts" / "run_daily_paper.py")
    res = subprocess.run([py_exe, script], cwd=str(ROOT))
    logging.info("=== Daily job finished with exit code %d ===", res.returncode)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    cfg = load_config("config/default.yaml")
    run_time = cfg.phase3.daily_run_time
    schedule.every().monday.at(run_time).do(run_job)
    schedule.every().tuesday.at(run_time).do(run_job)
    schedule.every().wednesday.at(run_time).do(run_job)
    schedule.every().thursday.at(run_time).do(run_job)
    schedule.every().friday.at(run_time).do(run_job)

    logging.info("Paper trading scheduler started (Mon-Fri at %s JST). Press Ctrl+C to stop.", run_time)
    while True:
        schedule.run_pending()
        time.sleep(30)


if __name__ == "__main__":
    main()
