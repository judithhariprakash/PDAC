"""
Diagnostic script to examine eccDNA data distributions before filtering.
Run this BEFORE applying filters to understand your data.

Usage:
    python diagnose_eccdna.py --input /path/to/combined_eccdna.tsv
    OR
    python diagnose_eccdna.py --input_dir /path/to/bed_files
"""

import os
import argparse
import numpy as np
import pandas as pd

from compute_eccdna_fields import (
    COLUMN_NAMES,
    COLUMN_DTYPES,
    load_all_bed_files,
    compute_derived_fields,
    add_quality_flags,
)


def diagnose_data(df):
    """
    Examine distributions and flag potential issues before filtering.
    """
    print("=" * 70)
    print("DIAGNOSTIC REPORT")
    print("=" * 70)

    # --- Basic counts ---
    n_samples = df["sample_id"].nunique()
    n_eccdna = len(df)
    print(f"\nSamples: {n_samples}")
    print(f"Total eccDNA: {n_eccdna:,}")
    print(f"EccDNA per sample: median={df.groupby('sample_id').size().median():.0f}, "
          f"mean={n_eccdna / n_samples:.0f}")

    # --- Size distribution ---
    print("\n--- SIZE DISTRIBUTION ---")
    df["size"] = df["end"] - df["start"]
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    for p in percentiles:
        val = np.percentile(df["size"], p)
        print(f"  {p:3d}th percentile: {val:>12,.0f} bp")
    print(f"  Fraction < 100 bp:    {(df['size'] < 100).mean():.4f}")
    print(f"  Fraction < 500 bp:    {(df['size'] < 500).mean():.4f}")
    print(f"  Fraction < 1000 bp:   {(df['size'] < 1000).mean():.4f}")
    print(f"  Fraction > 50,000 bp: {(df['size'] > 50000).mean():.4f}")
    print(f"  Fraction > 100,000 bp:{(df['size'] > 100000).mean():.4f}")

    # --- Zero support ---
    print("\n--- READ SUPPORT ---")
    print(f"  Discordants = 0:     {(df['discordants'] == 0).sum():>10,} "
          f"({(df['discordants'] == 0).mean():.1%})")
    print(f"  Split reads = 0:     {(df['split_reads'] == 0).sum():>10,} "
          f"({(df['split_reads'] == 0).mean():.1%})")
    print(f"  Both = 0:            {((df['discordants'] == 0) & (df['split_reads'] == 0)).sum():>10,} "
          f"({((df['discordants'] == 0) & (df['split_reads'] == 0)).mean():.1%})")
    print(f"  Total support >= 2:  {(df['discordants'] + df['split_reads'] >= 2).sum():>10,} "
          f"({(df['discordants'] + df['split_reads'] >= 2).mean():.1%})")
    print(f"  Split reads >= 2:    {(df['split_reads'] >= 2).sum():>10,} "
          f"({(df['split_reads'] >= 2).mean():.1%})")
    print(f"  Split reads >= 5:    {(df['split_reads'] >= 5).sum():>10,} "
          f"({(df['split_reads'] >= 5).mean():.1%})")
    print(f"  Split reads >= 10:   {(df['split_reads'] >= 10).sum():>10,} "
          f"({(df['split_reads'] >= 10).mean():.1%})")

    # --- Score distribution ---
    print("\n--- SCORE DISTRIBUTION ---")
    score_thresholds = [10, 50, 100, 200, 500, 1000]
    for t in score_thresholds:
        n = (df["score"] >= t).sum()
        print(f"  Score >= {t:>5d}:  {n:>10,} ({n / n_eccdna:.1%})")

    # --- Coverage quality ---
    print("\n--- COVERAGE QUALITY ---")
    cont_thresholds = [0, 0.01, 0.05, 0.1, 0.2, 0.5]
    for t in cont_thresholds:
        n = (df["continuity"] <= t).sum()
        pct_covered = (1 - t) * 100
        print(f"  Continuity <= {t:.2f} (>={pct_covered:5.1f}% covered): "
              f"{n:>10,} ({n / n_eccdna:.1%})")

    # --- Breakpoint ratios ---
    print("\n--- BREAKPOINT RATIOS ---")
    print(f"  Start ratio < 0.33:  {(df['start_ratio'] < 0.33).sum():>10,} "
          f"({(df['start_ratio'] < 0.33).mean():.1%})")
    print(f"  End ratio < 0.33:    {(df['end_ratio'] < 0.33).sum():>10,} "
          f"({(df['end_ratio'] < 0.33).mean():.1%})")
    print(f"  Either < 0.33:       "
          f"{((df['start_ratio'] < 0.33) | (df['end_ratio'] < 0.33)).sum():>10,} "
          f"({((df['start_ratio'] < 0.33) | (df['end_ratio'] < 0.33)).mean():.1%})")

    # --- High coverage outliers (potential amplified ecDNA) ---
    print("\n--- POTENTIAL AMPLIFIED ecDNA ---")
    coverage_thresholds = [100, 500, 1000, 5000]
    for t in coverage_thresholds:
        n = (df["mean_coverage"] >= t).sum()
        print(f"  Mean coverage >= {t:>5d}: {n:>10,} ({n / n_eccdna:.1%})")

    # --- Imbalanced support ---
    print("\n--- SUPPORT IMBALANCE ---")
    disc = df["discordants"].clip(lower=1)
    split = df["split_reads"].clip(lower=1)
    ratio = np.maximum(disc, split) / np.minimum(disc, split)
    print(f"  Max/min support > 10x:  {(ratio > 10).sum():>10,} ({(ratio > 10).mean():.1%})")
    print(f"  Max/min support > 50x:  {(ratio > 50).sum():>10,} ({(ratio > 50).mean():.1%})")
    print(f"  Max/min support > 100x: {(ratio > 100).sum():>10,} ({(ratio > 100).mean():.1%})")

    # --- Coverage variability ---
    print("\n--- COVERAGE VARIABILITY ---")
    print(f"  Std > mean (high var): {(df['std_coverage'] > df['mean_coverage']).sum():>10,} "
          f"({(df['std_coverage'] > df['mean_coverage']).mean():.1%})")

    # --- Filter impact simulation ---
    print("\n" + "=" * 70)
    print("FILTER IMPACT SIMULATION")
    print("=" * 70)
    print(f"\n  Starting: {n_eccdna:,} eccDNA")

    filters = {
        "split_reads >= 2": df["split_reads"] >= 2,
        "continuity <= 0.05": df["continuity"] <= 0.05,
        "start_ratio >= 0.33": df["start_ratio"] >= 0.33,
        "end_ratio >= 0.33": df["end_ratio"] >= 0.33,
        "score >= 50": df["score"] >= 50,
        "size >= 50 bp": df["size"] >= 50,
    }

    # Show each filter individually
    print("\n  Individual filter impact:")
    for name, mask in filters.items():
        n_pass = mask.sum()
        print(f"    {name:30s}: {n_pass:>10,} pass ({n_pass / n_eccdna:.1%})")

    # Show cumulative filtering
    print("\n  Cumulative filtering:")
    cumulative_mask = pd.Series(True, index=df.index)
    for name, mask in filters.items():
        cumulative_mask = cumulative_mask & mask
        n_pass = cumulative_mask.sum()
        print(f"    + {name:28s}: {n_pass:>10,} remain ({n_pass / n_eccdna:.1%})")

    # Show per-sample impact of cumulative filter
    print("\n  Per-sample impact of all filters combined:")
    filtered_counts = df[cumulative_mask].groupby("sample_id").size()
    original_counts = df.groupby("sample_id").size()
    retention = filtered_counts / original_counts
    print(f"    Median eccDNA per sample (filtered): {filtered_counts.median():.0f}")
    print(f"    Median retention per sample: {retention.median():.1%}")
    print(f"    Min retention: {retention.min():.1%}")
    print(f"    Max retention: {retention.max():.1%}")

    # Check if any sample loses everything
    all_samples = df["sample_id"].unique()
    samples_with_data = filtered_counts.index
    lost_samples = set(all_samples) - set(samples_with_data)
    if lost_samples:
        print(f"\n    WARNING: {len(lost_samples)} samples lose ALL eccDNA after filtering:")
        for s in sorted(lost_samples):
            print(f"      {s}")

    # --- Batch effect check ---
    print("\n" + "=" * 70)
    print("BATCH EFFECT CHECK")
    print("=" * 70)
    print("\n  Per-sample metrics (check for outliers/batches):")

    sample_stats = df.groupby("sample_id").agg(
        n_eccdna=("size", "count"),
        mean_size=("size", "mean"),
        median_size=("size", "median"),
        mean_score=("score", "mean"),
        mean_coverage=("mean_coverage", "mean"),
    ).round(1)

    print(f"\n  {'Sample':<30s} {'N eccDNA':>10s} {'Mean size':>12s} "
          f"{'Med size':>12s} {'Mean score':>12s} {'Mean cov':>10s}")
    print("  " + "-" * 86)
    for idx, row in sample_stats.iterrows():
        print(f"  {str(idx):<30s} {row['n_eccdna']:>10,.0f} {row['mean_size']:>12,.1f} "
              f"{row['median_size']:>12,.1f} {row['mean_score']:>12,.1f} "
              f"{row['mean_coverage']:>10,.1f}")

    print("\n  Check: Do you see clusters of similar values suggesting batch effects?")
    print("  Check: Do samples with more eccDNA have systematically different sizes?")

    # Correlation between count and size
    corr = sample_stats["n_eccdna"].corr(sample_stats["mean_size"])
    print(f"\n  Correlation (n_eccdna vs mean_size): r = {corr:.3f}")
    corr2 = sample_stats["n_eccdna"].corr(sample_stats["mean_coverage"])
    print(f"  Correlation (n_eccdna vs mean_coverage): r = {corr2:.3f}")

    print("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Diagnostic report for eccDNA data before filtering."
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--input",
        help="Path to a pre-combined TSV file (output of compute_eccdna_fields.py).",
    )
    group.add_argument(
        "--input_dir",
        help="Directory containing Circle-Map bed files.",
    )
    parser.add_argument(
        "--file_extension",
        default=".bed",
        help="File extension for bed files (default: .bed).",
    )

    args = parser.parse_args()

    if args.input:
        print(f"Loading combined file: {args.input}")
        df = pd.read_csv(args.input, sep="\t")
        if "sample_id" not in df.columns:
            df["sample_id"] = "unknown"
    else:
        df = load_all_bed_files(args.input_dir, file_extension=args.file_extension)

    diagnose_data(df)


if __name__ == "__main__":
    main()