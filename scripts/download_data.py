#!/usr/bin/env python3
"""
Download and preprocess NT benchmark datasets from HuggingFace.

This script downloads datasets from:
InstaDeepAI/nucleotide_transformer_downstream_tasks_revised

Usage:
    # Download all default tasks
    python scripts/download_data.py
    
    # Download specific task
    python scripts/download_data.py --task promoter_all
    
    # Download multiple tasks
    python scripts/download_data.py --task promoter_all --task enhancers
    
    # Download with custom cache directory
    python scripts/download_data.py --cache-dir ./data/cache
    
    # List available tasks
    python scripts/download_data.py --list-tasks
"""

import argparse
import sys
import os
from pathlib import Path

# Note: Install package with `pip install -e .` from repo root


# Default tasks for benchmarking (as specified in the plan)
DEFAULT_TASKS = [
    "promoter_all",
    "enhancers", 
    "splice_sites_all",
    "H3K27ac",
]


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Download NT benchmark datasets from HuggingFace",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    
    parser.add_argument(
        "--task",
        action="append",
        dest="tasks",
        help="Task(s) to download. Can be specified multiple times. "
             "If not specified, downloads default tasks: " + ", ".join(DEFAULT_TASKS),
    )
    
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all available tasks",
    )
    
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Cache directory for downloaded data (default: HuggingFace cache)",
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/nt_benchmark",
        help="Output directory for processed data (default: data/nt_benchmark)",
    )
    
    parser.add_argument(
        "--save-csv",
        action="store_true",
        help="Also save data as CSV files for inspection",
    )
    
    parser.add_argument(
        "--list-tasks",
        action="store_true",
        help="List available tasks and exit",
    )
    
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify downloaded data integrity",
    )
    
    return parser.parse_args()


def list_available_tasks():
    """Print available tasks and their descriptions."""
    from benchmarks.utils.data_loading import NT_BENCHMARK_TASKS
    
    print("\nAvailable NT Benchmark Tasks:")
    print("=" * 70)
    print(f"{'Task Name':<25} {'Seq Len':<10} {'Classes':<10} {'Description'}")
    print("-" * 70)
    
    for task, info in sorted(NT_BENCHMARK_TASKS.items()):
        print(f"{task:<25} {info['seq_length']:<10} {info['num_classes']:<10} {info['description']}")
    
    print("\n" + "=" * 70)
    print(f"Default tasks: {', '.join(DEFAULT_TASKS)}")
    print("\nDataset: InstaDeepAI/nucleotide_transformer_downstream_tasks_revised")


def download_task(task: str, cache_dir: str = None, output_dir: str = None, save_csv: bool = False):
    """
    Download a single task dataset.
    
    Args:
        task: Task name to download.
        cache_dir: Cache directory for HuggingFace.
        output_dir: Output directory for processed data.
        save_csv: Whether to save as CSV files.
    """
    from benchmarks.utils.data_loading import (
        load_nt_benchmark_dataset,
        get_nt_benchmark_task_info,
    )
    
    print(f"\nDownloading task: {task}")
    print("-" * 50)
    
    task_info = get_nt_benchmark_task_info(task)
    print(f"  Description: {task_info['description']}")
    print(f"  Sequence length: {task_info['seq_length']} bp")
    print(f"  Number of classes: {task_info['num_classes']}")
    print(f"  Task type: {task_info['task_type']}")
    
    # Download train split
    print("  Downloading train split...", end=" ", flush=True)
    train_seqs, train_labels = load_nt_benchmark_dataset(
        task, split="train", cache_dir=cache_dir
    )
    print(f"Done. {len(train_seqs)} sequences")
    
    # Download test split
    print("  Downloading test split...", end=" ", flush=True)
    test_seqs, test_labels = load_nt_benchmark_dataset(
        task, split="test", cache_dir=cache_dir
    )
    print(f"Done. {len(test_seqs)} sequences")
    
    # Optionally save as CSV
    if save_csv and output_dir:
        import pandas as pd
        
        task_dir = Path(output_dir) / task
        task_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"  Saving to {task_dir}...")
        
        # Save train
        train_df = pd.DataFrame({
            "sequence": train_seqs,
            "label": train_labels,
        })
        train_df.to_csv(task_dir / "train.csv", index=False)
        
        # Save test
        test_df = pd.DataFrame({
            "sequence": test_seqs,
            "label": test_labels,
        })
        test_df.to_csv(task_dir / "test.csv", index=False)
        
        print(f"  Saved to {task_dir}/train.csv and {task_dir}/test.csv")
    
    return {
        "task": task,
        "train_size": len(train_seqs),
        "test_size": len(test_seqs),
        "seq_length": task_info["seq_length"],
        "num_classes": task_info["num_classes"],
    }


def verify_data(task: str, cache_dir: str = None):
    """
    Verify downloaded data for a task.
    
    Args:
        task: Task name to verify.
        cache_dir: Cache directory for HuggingFace.
    """
    from benchmarks.utils.data_loading import (
        load_nt_benchmark_dataset,
        get_nt_benchmark_task_info,
    )
    
    print(f"\nVerifying task: {task}")
    print("-" * 50)
    
    task_info = get_nt_benchmark_task_info(task)
    expected_seq_len = task_info["seq_length"]
    num_classes = task_info["num_classes"]
    
    errors = []
    
    for split in ["train", "test"]:
        seqs, labels = load_nt_benchmark_dataset(task, split=split, cache_dir=cache_dir)
        
        # Check sequence lengths
        seq_lens = [len(s) for s in seqs]
        if len(set(seq_lens)) > 1:
            errors.append(f"  {split}: Variable sequence lengths: {min(seq_lens)}-{max(seq_lens)}")
        
        # Check if any sequence length matches expected
        if seq_lens and seq_lens[0] != expected_seq_len:
            print(f"  {split}: Actual seq length {seq_lens[0]}, expected {expected_seq_len}")
        
        # Check label range
        unique_labels = set(labels)
        if max(unique_labels) >= num_classes:
            errors.append(f"  {split}: Labels out of range: {unique_labels}")
        
        # Check for valid DNA bases
        valid_bases = set("ATCGN")
        for i, seq in enumerate(seqs[:100]):  # Check first 100
            if not set(seq.upper()).issubset(valid_bases):
                invalid = set(seq.upper()) - valid_bases
                errors.append(f"  {split}: Invalid bases in sequence {i}: {invalid}")
                break
        
        print(f"  {split}: {len(seqs)} sequences, labels: {sorted(unique_labels)}")
    
    if errors:
        print("\n  Errors found:")
        for error in errors:
            print(f"    {error}")
        return False
    else:
        print("  ✓ Verification passed")
        return True


def main():
    """Main function."""
    args = parse_args()
    
    # Check for datasets library
    try:
        from datasets import load_dataset
    except ImportError:
        print("Error: HuggingFace datasets library is required.")
        print("Install with: pip install datasets")
        sys.exit(1)
    
    # List tasks and exit
    if args.list_tasks:
        list_available_tasks()
        sys.exit(0)
    
    # Determine tasks to download
    if args.all:
        from benchmarks.utils.data_loading import NT_BENCHMARK_TASKS
        tasks = list(NT_BENCHMARK_TASKS.keys())
    elif args.tasks:
        tasks = args.tasks
    else:
        tasks = DEFAULT_TASKS
    
    print("=" * 60)
    print("NT Benchmark Dataset Downloader")
    print("=" * 60)
    print(f"\nDataset: InstaDeepAI/nucleotide_transformer_downstream_tasks_revised")
    print(f"Tasks to download: {', '.join(tasks)}")
    if args.cache_dir:
        print(f"Cache directory: {args.cache_dir}")
    if args.save_csv:
        print(f"Output directory: {args.output_dir}")
    
    # Download tasks
    results = []
    for task in tasks:
        try:
            result = download_task(
                task,
                cache_dir=args.cache_dir,
                output_dir=args.output_dir,
                save_csv=args.save_csv,
            )
            results.append(result)
        except Exception as e:
            print(f"\n  Error downloading {task}: {e}")
            continue
    
    # Verify if requested
    if args.verify:
        print("\n" + "=" * 60)
        print("Verifying downloaded data")
        print("=" * 60)
        
        all_passed = True
        for task in tasks:
            try:
                if not verify_data(task, cache_dir=args.cache_dir):
                    all_passed = False
            except Exception as e:
                print(f"\n  Error verifying {task}: {e}")
                all_passed = False
        
        if not all_passed:
            print("\n⚠ Some verification checks failed")
    
    # Summary
    print("\n" + "=" * 60)
    print("Download Summary")
    print("=" * 60)
    
    if results:
        print(f"\n{'Task':<25} {'Train':<10} {'Test':<10} {'Seq Len':<10} {'Classes'}")
        print("-" * 65)
        for r in results:
            print(f"{r['task']:<25} {r['train_size']:<10} {r['test_size']:<10} {r['seq_length']:<10} {r['num_classes']}")
        
        total_train = sum(r['train_size'] for r in results)
        total_test = sum(r['test_size'] for r in results)
        print("-" * 65)
        print(f"{'Total':<25} {total_train:<10} {total_test:<10}")
    
    print("\n✓ Download complete!")
    
    if args.save_csv:
        print(f"\nData saved to: {args.output_dir}/")
    
    print("\nNext steps:")
    print("  1. Run benchmarks: python -m benchmarks.run_all_experiments")
    print("  2. Or run specific benchmark:")
    print("     python -m benchmarks.run_all_experiments --benchmark quantization_metrics")


if __name__ == "__main__":
    main()
