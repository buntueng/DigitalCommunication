from __future__ import annotations
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "scripts/01_validate_channel.py",
    "scripts/02_make_training_data.py",
    "scripts/03_train_models.py",
    "scripts/04_run_experiments.py",
    "scripts/05_unseen_condition_experiment.py",
    "scripts/06_complexity.py",
    "scripts/07_ablation.py",
    "scripts/08_multiseed.py",
]

def main() -> None:
    env = os.environ.copy()
    current_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(PROJECT_ROOT)
        if not current_pythonpath
        else str(PROJECT_ROOT) + os.pathsep + current_pythonpath
    )

    for script in SCRIPTS:
        script_path = PROJECT_ROOT / script
        print(f"\n=== Running {script} ===")
        subprocess.run(
            [sys.executable, str(script_path)],
            check=True,
            cwd=str(PROJECT_ROOT),
            env=env
        )

    print("\nAll Version 5 experiments completed.")

if __name__ == "__main__":
    main()
