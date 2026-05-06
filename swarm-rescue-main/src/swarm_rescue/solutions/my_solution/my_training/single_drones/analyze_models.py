"""
Model Comparison Analysis Tool
===============================
Analyzes training results from all 3 models.

Usage:
    python analyze_models.py                    # Analyze all completed runs
    python analyze_models.py --model 1          # Analyze specific model
"""

import os
import csv
import json
from pathlib import Path
from datetime import datetime
import numpy as np


class ModelAnalyzer:
    def __init__(self, base_dir=None):
        if base_dir is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
        self.base_dir = base_dir
        self.models = {
            1: {"name": "Dumb RL", "dir": "model_1_dumb_rl"},
            2: {"name": "Memory RL", "dir": "model_2_memory_rl"},
            3: {"name": "RL+BFS", "dir": "model_3_bfs_rl"},
        }
        self.results = {}

    def analyze_model(self, model_id):
        """Analyze a single model's training runs."""
        model_info = self.models.get(model_id)
        if not model_info:
            print(f"Model {model_id} not found")
            return None

        model_name = model_info["name"]
        model_dir = model_info["dir"]
        model_path = os.path.join(self.base_dir, model_dir)

        if not os.path.exists(model_path):
            print(f"Model directory not found: {model_path}")
            return None

        print(f"\nAnalyzing Model {model_id}: {model_name}")
        print("-" * 70)

        runs_dir = os.path.join(model_path, "training_runs")
        if not os.path.exists(runs_dir):
            # Fallback for older runs created with duplicate model folder nesting
            nested_runs_dir = os.path.join(model_path, model_info["dir"], "training_runs")
            if os.path.exists(nested_runs_dir):
                runs_dir = nested_runs_dir
            else:
                print(f"No training_runs directory found")
                return None

        run_folders = [d for d in os.listdir(runs_dir)
                      if os.path.isdir(os.path.join(runs_dir, d))]

        if not run_folders:
            print(f"No runs found")
            return None

        # Get most recent run
        latest_run = sorted(run_folders)[-1]
        run_path = os.path.join(runs_dir, latest_run)

        # Parse progress.csv
        progress_file = os.path.join(run_path, "progress.csv")
        metrics = self._parse_progress(progress_file, latest_run)
        
        self.results[model_id] = metrics
        return metrics

    def _parse_progress(self, progress_file, run_name):
        """Parse progress.csv to extract key metrics."""
        metrics = {
            "folder": run_name,
            "total_timesteps": 0,
            "final_reward": None,
            "best_reward": None,
            "avg_reward": None,
            "episodes": 0,
            "status": "✗ File not found",
        }

        if not os.path.exists(progress_file):
            return metrics

        try:
            with open(progress_file, 'r') as f:
                reader = csv.DictReader(f)
                rows = list(reader)

                if rows:
                    # Get final metrics
                    last_row = rows[-1]
                    # Look for the timesteps column - try both possible names
                    total_steps_key = "time/total_timesteps"
                    if total_steps_key in last_row and last_row[total_steps_key]:
                        metrics["total_timesteps"] = int(float(last_row[total_steps_key]))

                    # Get reward metrics
                    rewards = []
                    reward_key = "rollout/ep_rew_mean"
                    for row in rows:
                        try:
                            if reward_key in row and row[reward_key] and row[reward_key].strip():
                                reward = float(row[reward_key])
                                rewards.append(reward)
                        except (ValueError, AttributeError):
                            pass

                    if rewards:
                        metrics["final_reward"] = rewards[-1]
                        metrics["best_reward"] = max(rewards)
                        metrics["avg_reward"] = np.mean(rewards)

                    # Episodes estimate
                    try:
                        episodes_key = "rollout/n_episodes"
                        if episodes_key in last_row and last_row[episodes_key]:
                            metrics["episodes"] = int(float(last_row[episodes_key]))
                    except (ValueError, KeyError):
                        pass

                    # Status is complete if we have timesteps > 0
                    metrics["status"] = "✓ Complete" if metrics["total_timesteps"] > 0 else "⚠ Incomplete"

        except Exception as e:
            metrics["status"] = f"✗ Error: {str(e)}"

        return metrics

    def print_summary(self):
        """Print formatted summary of all models."""
        print(f"\n{'='*70}")
        print(f"MODEL COMPARISON SUMMARY")
        print(f"{'='*70}\n")

        for model_id in sorted(self.models.keys()):
            if model_id not in self.results:
                metrics = self.analyze_model(model_id)
            else:
                metrics = self.results[model_id]

            if not metrics:
                continue

            model_name = self.models[model_id]["name"]
            print(f"Model {model_id}: {model_name}")
            print(f"  Run: {metrics['folder']}")
            print(f"  Status: {metrics['status']}")
            print(f"  Steps: {metrics['total_timesteps']:,}")

            if metrics['final_reward'] is not None:
                print(f"  Final Reward: {metrics['final_reward']:.2f}")
            if metrics['best_reward'] is not None:
                print(f"  Best Reward: {metrics['best_reward']:.2f}")
            if metrics['avg_reward'] is not None:
                print(f"  Avg Reward: {metrics['avg_reward']:.2f}")

            print()

        # Print comparisons
        if len(self.results) >= 2:
            print(f"{'='*70}")
            print(f"COMPARISONS")
            print(f"{'='*70}\n")

            completed = {k: v for k, v in self.results.items() if v['final_reward'] is not None}

            if len(completed) >= 2:
                # Best reward
                best_model = max(completed.items(), key=lambda x: x[1]['best_reward'] or -np.inf)
                print(f"Highest Peak Reward: Model {best_model[0]} ({self.models[best_model[0]]['name']})")
                print(f"  Reward: {best_model[1]['best_reward']:.2f}\n")

                # Final reward
                best_final = max(completed.items(), key=lambda x: x[1]['final_reward'] or -np.inf)
                print(f"Best Final Performance: Model {best_final[0]} ({self.models[best_final[0]]['name']})")
                print(f"  Reward: {best_final[1]['final_reward']:.2f}\n")

                # Sample efficiency
                print(f"Sample Efficiency (Final Reward / Steps):")
                for model_id in sorted(completed.keys()):
                    metrics = completed[model_id]
                    if metrics['total_timesteps'] > 0:
                        efficiency = (metrics['final_reward'] or 0) / (metrics['total_timesteps'] / 1_000_000)
                        print(f"  Model {model_id}: {efficiency:.2f} reward per million steps")

                print()

    def generate_json_report(self):
        """Generate JSON report of results."""
        report = {
            "generated_at": datetime.now().isoformat(),
            "models": {
                str(model_id): {
                    "name": info["name"],
                    "metrics": self.results.get(model_id, {})
                }
                for model_id, info in self.models.items()
            }
        }

        report_file = os.path.join(self.base_dir, "comparison_report.json")
        try:
            with open(report_file, 'w') as f:
                json.dump(report, f, indent=2)
            print(f"✓ Report saved to: {report_file}\n")
        except Exception as e:
            print(f"✗ Failed to save report: {e}\n")

        return report


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Analyze 3-model comparison")
    parser.add_argument("--model", type=int, choices=[1, 2, 3], help="Analyze specific model only")
    parser.add_argument("--json", action="store_true", help="Generate JSON report")

    args = parser.parse_args()

    analyzer = ModelAnalyzer()

    if args.model:
        analyzer.analyze_model(args.model)
    else:
        for model_id in [1, 2, 3]:
            analyzer.analyze_model(model_id)

    analyzer.print_summary()

    if args.json:
        analyzer.generate_json_report()

    print(f"{'='*70}")
    print(f"Analysis complete!")
    print(f"\nNext steps:")
    print(f"  1. View TensorBoard: tensorboard --logdir=model_X/training_runs")
    print(f"  2. Check progress.csv in each run folder")
    print(f"  3. Deploy best model: python evaluate_models.py")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
