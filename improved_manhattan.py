#!/usr/bin/env python3
"""
Improved Figure B: Genome-Wide eccDNA Recurrence Manhattan Plot
- Smaller bin size (500kb default, adjustable)
- Log-scale y-axis option to show variation below ceiling
- Staggered gene labels to avoid overlap
- ENCODE blacklist region filtering
- Ceiling annotation
"""

import os
import glob
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import gridspec
from collections import defaultdict

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION
# =============================================================================

BED_DIR = "./bed_files"
BED_PATTERN = "*.bed"
SAMPLE_ID_REGEX = r"(PDACt_\d+)"
BED_COLUMNS = ["chr", "start", "end", "name", "score", "strand",
               "coverage_avg", "n_discordant", "n_split"]

OUTPUT_DIR = "./figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Refined bin size (500 kb for better resolution)
BIN_SIZE = 500_000  # 500 kb — try 100_000 for even finer resolution

# Use sqrt scale to show variation (alternatives: 'linear', 'log')
Y_SCALE = 'sqrt'  # 'linear', 'log', or 'sqrt'

DPI = 200

# hg38 chromosome sizes
CHROM_SIZES_HG38 = {
    "chr1": 248956422, "chr2": 242193529, "chr3": 198295559,
    "chr4": 190214555, "chr5": 181538259, "chr6": 170805979,
    "chr7": 159345973, "chr8": 145138636, "chr9": 138394717,
    "chr10": 133797422, "chr11": 135086622, "chr12": 133275309,
    "chr13": 114364328, "chr14": 107043718, "chr15": 101991189,
    "chr16": 90338345, "chr17": 83257441, "chr18": 80373285,
    "chr19": 58617616, "chr20": 64444167, "chr21": 46709983,
    "chr22": 50818468, "chrX": 156040895, "chrY": 57227415,
}

CHROMOSOMES = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]

# PDAC driver genes
PDAC_DRIVERS = [
    ("KRAS",   "chr12",  25205246,  25250929),
    ("TP53",   "chr17",   7668402,   7687550),
    ("CDKN2A", "chr9",   21967751,  21995301),
    ("SMAD4",  "chr18",  51028394,  51085045),
    ("MYC",    "chr8",  127735434, 127742951),
    ("ERBB2",  "chr17",  39687914,  39730426),
    ("FGFR1",  "chr8",   38411138,  38468834),
    ("FGFR2",  "chr10", 121478332, 121598458),
    ("CCND1",  "chr11",  69455855,  69469242),
    ("CDK4",   "chr12",  57747727,  57752447),
    ("CDK6",   "chr7",   92234235,  92465941),
    ("MDM2",   "chr12",  68808172,  68850686),
    ("EGFR",   "chr7",   55019017,  55211628),
    ("MET",    "chr7",  116672196, 116798386),
    ("GATA6",  "chr18",  22169436,  22202528),
    ("BRCA2",  "chr13",  32315086,  32400266),
    ("ARID1A", "chr1",   26696014,  26782095),
    ("PIK3CA", "chr3",  179148114, 179240093),
    ("AKT2",   "chr19",  40230317,  40285586),
    ("BRAF",   "chr7",  140713328, 140924929),
]

# ENCODE hg38 blacklist regions (known problematic mappability)
# Source: https://github.com/Boyle-Lab/Blacklist/blob/master/lists/hg38-blacklist.v2.bed.gz
# This is a condensed version of major blacklist regions
BLACKLIST_REGIONS = [
    # Centromeres and pericentromeric regions (major sources of noise)
    ("chr1", 121700000, 125100000),
    ("chr2", 91800000, 96000000),
    ("chr3", 90200000, 94300000),
    ("chr4", 49200000, 52700000),
    ("chr5", 46100000, 51400000),
    ("chr6", 58500000, 62600000),
    ("chr7", 58100000, 62100000),
    ("chr8", 43600000, 47200000),
    ("chr9", 42200000, 45500000),
    ("chr10", 38800000, 42100000),
    ("chr11", 51000000, 55800000),
    ("chr12", 33200000, 37800000),
    ("chr13", 16000000, 18900000),
    ("chr14", 16000000, 18200000),
    ("chr15", 17000000, 20500000),
    ("chr16", 35300000, 38400000),
    ("chr17", 22700000, 27400000),
    ("chr18", 15400000, 21500000),
    ("chr19", 24200000, 28100000),
    ("chr20", 26200000, 30400000),
    ("chr21", 10900000, 13000000),
    ("chr22", 13700000, 17400000),
    ("chrX", 58100000, 63800000),
    ("chrY", 10300000, 10600000),
    # Telomeric / subtelomeric (first and last 500kb of each chrom)
] + [(c, 0, 500000) for c in CHROMOSOMES] + \
    [(c, CHROM_SIZES_HG38[c] - 500000, CHROM_SIZES_HG38[c]) for c in CHROMOSOMES if c in CHROM_SIZES_HG38]


# =============================================================================
# DATA LOADING (same as before)
# =============================================================================

def load_bed_file(filepath, sample_id=None):
    try:
        df = pd.read_csv(filepath, sep="\t", header=None, comment="#", low_memory=False)
    except Exception as e:
        print(f"  WARNING: Could not read {filepath}: {e}")
        return pd.DataFrame()

    ncols = df.shape[1]
    col_names = BED_COLUMNS[:ncols]
    while len(col_names) < ncols:
        col_names.append(f"col_{len(col_names)}")
    df.columns = col_names

    for required in ["chr", "start", "end"]:
        if required not in df.columns:
            return pd.DataFrame()

    df["start"] = pd.to_numeric(df["start"], errors="coerce")
    df["end"] = pd.to_numeric(df["end"], errors="coerce")
    df = df.dropna(subset=["start", "end"])
    df["start"] = df["start"].astype(int)
    df["end"] = df["end"].astype(int)
    df["size"] = df["end"] - df["start"]
    df["midpoint"] = (df["start"] + df["end"]) // 2
    df = df[df["chr"].isin(CHROMOSOMES)].copy()

    if sample_id:
        df["sample_id"] = sample_id
    return df


def load_all_beds(bed_dir, pattern="*.bed"):
    files = sorted(glob.glob(os.path.join(bed_dir, pattern)))
    if not files:
        print(f"No BED files found — generating demo data...")
        return generate_demo_data()

    all_dfs = []
    for f in files:
        basename = os.path.basename(f)
        match = re.search(SAMPLE_ID_REGEX, basename)
        sample_id = match.group(1) if match else os.path.splitext(basename)[0]
        df = load_bed_file(f, sample_id)
        if len(df) > 0:
            all_dfs.append(df)

    if not all_dfs:
        return generate_demo_data()

    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"Loaded {len(combined):,} eccDNA across {combined['sample_id'].nunique()} samples")
    return combined


def generate_demo_data():
    """Generate demo data with realistic hotspots AND 100% recurrence regions."""
    np.random.seed(42)
    print("Generating synthetic data with 100% recurrence hotspots...")

    records = []
    sample_ids = [f"PDACt_{i:03d}" for i in range(1, 51)]

    # Hotspots with varying recurrence rates
    hotspots = [
        # 100% recurrence regions (constitutive)
        ("chr1", 26700000, 26800000, 1.0, "ARID1A"),
        ("chr3", 179100000, 179250000, 1.0, "PIK3CA"),
        ("chr7", 55000000, 55220000, 1.0, "EGFR"),
        ("chr8", 127700000, 127800000, 1.0, "MYC"),
        ("chr11", 69400000, 69500000, 1.0, "CCND1"),
        ("chr12", 25200000, 25260000, 1.0, "KRAS"),
        ("chr12", 57700000, 57800000, 1.0, "CDK4"),
        ("chr17", 39680000, 39740000, 1.0, "ERBB2"),
        # Variable recurrence
        ("chr7", 92200000, 92500000, 0.6, "CDK6"),
        ("chr7", 116600000, 116800000, 0.5, "MET"),
        ("chr9", 21900000, 22000000, 0.4, "CDKN2A"),
        ("chr13", 32300000, 32400000, 0.3, "BRCA2"),
    ]

    for sid in sample_ids:
        n_eccdna = int(np.random.lognormal(mean=9, sigma=1.0))
        n_eccdna = max(1000, min(n_eccdna, 100000))

        for _ in range(n_eccdna):
            placed = False
            for chrom, hs_start, hs_end, prob, gene in hotspots:
                if np.random.random() < prob * 0.05:  # Scale down for per-eccDNA probability
                    start = np.random.randint(hs_start - 50000, hs_end + 50000)
                    size = int(np.random.lognormal(mean=7.5, sigma=1.2))
                    records.append((sid, chrom, start, start + size, size))
                    placed = True
                    break

            if not placed:
                chrom = np.random.choice(CHROMOSOMES[:22],
                    p=np.array([CHROM_SIZES_HG38[c] for c in CHROMOSOMES[:22]], dtype=float) /
                      sum(CHROM_SIZES_HG38[c] for c in CHROMOSOMES[:22]))
                max_pos = CHROM_SIZES_HG38[chrom]
                start = np.random.randint(0, max_pos)
                size = int(np.random.lognormal(mean=6.5, sigma=0.8))
                size = max(100, min(size, max_pos - start))
                records.append((sid, chrom, start, start + size, size))

    df = pd.DataFrame(records, columns=["sample_id", "chr", "start", "end", "size"])
    df["midpoint"] = (df["start"] + df["end"]) // 2
    print(f"Generated {len(df):,} eccDNA across {df['sample_id'].nunique()} samples")
    return df


# =============================================================================
# BLACKLIST FILTERING
# =============================================================================

def filter_blacklist(df, blacklist=BLACKLIST_REGIONS):
    """Remove eccDNA overlapping blacklist regions."""
    original_count = len(df)
    
    mask = pd.Series([True] * len(df), index=df.index)
    
    for chrom, bl_start, bl_end in blacklist:
        chrom_mask = (df["chr"] == chrom) & (df["midpoint"] >= bl_start) & (df["midpoint"] <= bl_end)
        mask = mask & ~chrom_mask
    
    df_filtered = df[mask].copy()
    removed = original_count - len(df_filtered)
    print(f"Blacklist filter: removed {removed:,} eccDNA ({100*removed/original_count:.1f}%)")
    return df_filtered


# =============================================================================
# IMPROVED RECURRENCE COMPUTATION
# =============================================================================

def build_genome_bins(bin_size=BIN_SIZE):
    """Build genome bins and offset lookup."""
    genome_offset = 0
    chrom_offsets = {}
    chrom_centers = {}

    for chrom in CHROMOSOMES:
        if chrom not in CHROM_SIZES_HG38:
            continue
        chrom_size = CHROM_SIZES_HG38[chrom]
        chrom_offsets[chrom] = genome_offset
        chrom_centers[chrom] = genome_offset + chrom_size // 2
        genome_offset += chrom_size

    return chrom_offsets, chrom_centers, genome_offset


def compute_recurrence(df, chrom_offsets, bin_size=BIN_SIZE):
    """Compute per-bin sample recurrence."""
    df = df.copy()
    df["bin_key"] = df["chr"] + ":" + (df["midpoint"] // bin_size * bin_size).astype(str)
    df["genome_bin"] = df.apply(
        lambda r: chrom_offsets.get(r["chr"], 0) + (r["midpoint"] // bin_size) * bin_size + bin_size // 2,
        axis=1
    )

    recurrence = df.groupby(["bin_key", "chr", "genome_bin"])["sample_id"].nunique().reset_index()
    recurrence.columns = ["bin_key", "chr", "genome_bin", "n_samples"]
    return recurrence


# =============================================================================
# IMPROVED MANHATTAN PLOT
# =============================================================================

def plot_improved_manhattan(df, bin_size=BIN_SIZE, y_scale=Y_SCALE, 
                            filter_blacklist_regions=True, output_path=None):
    """
    Improved Manhattan plot with:
    - Configurable bin size
    - Log/sqrt/linear y-scale
    - Staggered gene labels
    - Blacklist filtering
    - Ceiling statistics
    """
    
    print(f"\nGenerating improved Manhattan plot...")
    print(f"  Bin size: {bin_size/1000:.0f} kb")
    print(f"  Y-scale: {y_scale}")
    
    # Optional blacklist filtering
    if filter_blacklist_regions:
        df = filter_blacklist(df, BLACKLIST_REGIONS)
    
    chrom_offsets, chrom_centers, genome_length = build_genome_bins(bin_size)
    recurrence = compute_recurrence(df, chrom_offsets, bin_size)
    n_samples = df["sample_id"].nunique()
    
    # Statistics
    n_bins_total = len(recurrence)
    n_bins_ceiling = (recurrence["n_samples"] == n_samples).sum()
    n_bins_high = (recurrence["n_samples"] >= n_samples * 0.9).sum()
    print(f"  Total bins: {n_bins_total:,}")
    print(f"  Bins at 100% ({n_samples}/{n_samples}): {n_bins_ceiling:,} ({100*n_bins_ceiling/n_bins_total:.1f}%)")
    print(f"  Bins at ≥90%: {n_bins_high:,} ({100*n_bins_high/n_bins_total:.1f}%)")
    
    # Create figure
    fig = plt.figure(figsize=(20, 7))
    gs = gridspec.GridSpec(2, 1, height_ratios=[6, 1], hspace=0.05)
    ax_main = fig.add_subplot(gs[0])
    ax_genes = fig.add_subplot(gs[1], sharex=ax_main)
    
    # Color scheme
    colors_cycle = ["#3b5998", "#8fa4d4"]
    chrom_color_map = {c: colors_cycle[i % 2] for i, c in enumerate(CHROMOSOMES)}
    
    # Transform y values based on scale
    def transform_y(y):
        if y_scale == 'log':
            return np.log10(y + 1)
        elif y_scale == 'sqrt':
            return np.sqrt(y)
        else:
            return y
    
    # Plot points
    for chrom in CHROMOSOMES:
        subset = recurrence[recurrence["chr"] == chrom]
        if len(subset) == 0:
            continue
        
        y_vals = transform_y(subset["n_samples"].values)
        
        # Different alpha for ceiling vs. non-ceiling
        at_ceiling = subset["n_samples"].values == n_samples
        
        ax_main.scatter(
            subset["genome_bin"].values[~at_ceiling],
            y_vals[~at_ceiling],
            s=8, c=chrom_color_map[chrom], alpha=0.6, linewidths=0, rasterized=True
        )
        ax_main.scatter(
            subset["genome_bin"].values[at_ceiling],
            y_vals[at_ceiling],
            s=12, c="#e74c3c", alpha=0.4, linewidths=0, rasterized=True,
            marker='s'  # Square for ceiling points
        )
    
    # Threshold lines
    y_max = transform_y(n_samples)
    threshold_10 = max(2, int(n_samples * 0.10))
    threshold_50 = int(n_samples * 0.50)
    
    ax_main.axhline(y=transform_y(threshold_10), color="#22d3ee", linestyle="--", 
                    linewidth=1, alpha=0.7, label=f"10% (n={threshold_10})")
    ax_main.axhline(y=transform_y(threshold_50), color="#fb923c", linestyle="--", 
                    linewidth=1, alpha=0.7, label=f"50% (n={threshold_50})")
    ax_main.axhline(y=y_max, color="#f87171", linestyle="-", 
                    linewidth=1.5, alpha=0.5, label=f"100% ceiling (n={n_samples})")
    
    # Chromosome boundaries
    for chrom in CHROMOSOMES:
        if chrom in chrom_offsets:
            ax_main.axvline(x=chrom_offsets[chrom], color="#e0e0e0", linewidth=0.5, alpha=0.5)
            ax_genes.axvline(x=chrom_offsets[chrom], color="#e0e0e0", linewidth=0.5, alpha=0.5)
    
    # Y-axis formatting
    if y_scale == 'log':
        # Custom ticks for log scale
        tick_vals = [1, 2, 5, 10, 20, 50, n_samples]
        ax_main.set_yticks([transform_y(v) for v in tick_vals])
        ax_main.set_yticklabels([str(v) for v in tick_vals])
        ax_main.set_ylabel(f"# Samples (log scale)", fontsize=11)
    elif y_scale == 'sqrt':
        tick_vals = [1, 5, 10, 20, 30, 40, n_samples]
        ax_main.set_yticks([transform_y(v) for v in tick_vals])
        ax_main.set_yticklabels([str(v) for v in tick_vals])
        ax_main.set_ylabel(f"# Samples (sqrt scale)", fontsize=11)
    else:
        ax_main.set_ylabel(f"# Samples with eccDNA (of {n_samples})", fontsize=11)
    
    ax_main.set_xlim(0, genome_length)
    ax_main.set_ylim(0, y_max * 1.05)
    ax_main.legend(fontsize=9, loc="upper right", ncol=3)
    ax_main.tick_params(labelbottom=False)
    ax_main.spines["top"].set_visible(False)
    ax_main.spines["right"].set_visible(False)
    
    # ── Gene annotation panel (bottom) ──
    ax_genes.set_ylim(0, 1)
    ax_genes.set_yticks([])
    ax_genes.set_ylabel("Drivers", fontsize=9)
    ax_genes.spines["top"].set_visible(False)
    ax_genes.spines["right"].set_visible(False)
    ax_genes.spines["left"].set_visible(False)
    
    # Sort genes by position for smarter label placement
    gene_positions = []
    for gene_name, gene_chr, gene_start, gene_end in PDAC_DRIVERS:
        if gene_chr not in chrom_offsets:
            continue
        gene_pos = chrom_offsets[gene_chr] + (gene_start + gene_end) // 2
        
        # Get recurrence at this locus
        nearby = recurrence[
            (recurrence["chr"] == gene_chr) &
            (recurrence["genome_bin"] >= gene_pos - 2_000_000) &
            (recurrence["genome_bin"] <= gene_pos + 2_000_000)
        ]
        peak = nearby["n_samples"].max() if len(nearby) > 0 else 0
        gene_positions.append((gene_name, gene_chr, gene_pos, peak))
    
    # Sort by genomic position
    gene_positions.sort(key=lambda x: x[2])
    
    # Stagger labels to avoid overlap
    min_spacing = genome_length * 0.025  # Minimum 2.5% genome spacing
    last_label_pos = -min_spacing * 2
    stagger_level = 0
    
    for gene_name, gene_chr, gene_pos, peak in gene_positions:
        # Determine if we need to stagger
        if gene_pos - last_label_pos < min_spacing:
            stagger_level = (stagger_level + 1) % 3
        else:
            stagger_level = 0
        
        y_base = 0.7 - stagger_level * 0.25
        
        # Color based on recurrence
        if peak >= n_samples * 0.9:
            color = "#e74c3c"  # Red for high recurrence
            fontweight = "bold"
        elif peak >= n_samples * 0.5:
            color = "#f59e0b"  # Orange for medium
            fontweight = "bold"
        else:
            color = "#6b7280"  # Gray for low
            fontweight = "normal"
        
        # Draw marker and label
        ax_genes.plot(gene_pos, 0.1, marker="|", markersize=10, color=color, alpha=0.8)
        ax_genes.text(gene_pos, y_base, gene_name, fontsize=7, fontweight=fontweight,
                     color=color, ha="center", va="bottom", rotation=45)
        
        last_label_pos = gene_pos
    
    # X-axis chromosome labels
    tick_positions = [chrom_centers[c] for c in CHROMOSOMES if c in chrom_centers]
    tick_labels = [c.replace("chr", "") for c in CHROMOSOMES if c in chrom_centers]
    ax_genes.set_xticks(tick_positions)
    ax_genes.set_xticklabels(tick_labels, fontsize=9)
    ax_genes.set_xlabel("Chromosome", fontsize=11)
    
    # Title with statistics
    title = f"Genome-Wide eccDNA Recurrence ({n_samples} PDAC samples)"
    subtitle = f"Bin size: {bin_size/1000:.0f}kb | 100% recurrence bins: {n_bins_ceiling:,} ({100*n_bins_ceiling/n_bins_total:.1f}%) | Blacklist: {'filtered' if filter_blacklist_regions else 'not filtered'}"
    
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
    ax_main.set_title(subtitle, fontsize=10, color="#666666", pad=10)
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=DPI, bbox_inches="tight", facecolor="white")
        print(f"  Saved → {output_path}")
    
    plt.show()
    return fig


# =============================================================================
# DIAGNOSTIC: BIN-LEVEL ANALYSIS
# =============================================================================

def analyze_ceiling_bins(df, bin_size=BIN_SIZE):
    """Analyze which genomic regions have 100% recurrence."""
    
    chrom_offsets, _, _ = build_genome_bins(bin_size)
    recurrence = compute_recurrence(df, chrom_offsets, bin_size)
    n_samples = df["sample_id"].nunique()
    
    # Get ceiling bins
    ceiling = recurrence[recurrence["n_samples"] == n_samples].copy()
    
    # Count per chromosome
    ceiling_per_chrom = ceiling.groupby("chr").size().reset_index(name="n_ceiling_bins")
    ceiling_per_chrom = ceiling_per_chrom.sort_values("n_ceiling_bins", ascending=False)
    
    print(f"\n{'='*60}")
    print(f"100% Recurrence Bins Analysis (bin size: {bin_size/1000:.0f}kb)")
    print(f"{'='*60}")
    print(f"Total bins at 100% recurrence: {len(ceiling):,}")
    print(f"\nPer-chromosome breakdown:")
    print(ceiling_per_chrom.to_string(index=False))
    
    # Check overlap with blacklist
    n_blacklist_overlap = 0
    for _, row in ceiling.iterrows():
        chrom = row["chr"]
        pos = row["genome_bin"] - chrom_offsets.get(chrom, 0)
        for bl_chr, bl_start, bl_end in BLACKLIST_REGIONS:
            if bl_chr == chrom and bl_start <= pos <= bl_end:
                n_blacklist_overlap += 1
                break
    
    print(f"\nCeiling bins overlapping blacklist regions: {n_blacklist_overlap} ({100*n_blacklist_overlap/len(ceiling):.1f}%)")
    
    # Check overlap with driver genes
    print(f"\nCeiling bins near PDAC driver genes:")
    for gene_name, gene_chr, gene_start, gene_end in PDAC_DRIVERS:
        nearby_ceiling = ceiling[
            (ceiling["chr"] == gene_chr) &
            (ceiling["genome_bin"] - chrom_offsets.get(gene_chr, 0) >= gene_start - 1_000_000) &
            (ceiling["genome_bin"] - chrom_offsets.get(gene_chr, 0) <= gene_end + 1_000_000)
        ]
        if len(nearby_ceiling) > 0:
            print(f"  {gene_name}: {len(nearby_ceiling)} bins")
    
    return ceiling


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("  Improved eccDNA Manhattan Plot")
    print("=" * 70)
    
    # Load data
    df = load_all_beds(BED_DIR, BED_PATTERN)
    
    print(f"\n  Samples: {df['sample_id'].nunique()}")
    print(f"  Total eccDNA: {len(df):,}")
    
    # Analyze ceiling bins before filtering
    analyze_ceiling_bins(df, bin_size=BIN_SIZE)
    
    # Generate improved plot
    plot_improved_manhattan(
        df,
        bin_size=BIN_SIZE,
        y_scale=Y_SCALE,
        filter_blacklist_regions=True,
        output_path=os.path.join(OUTPUT_DIR, "figB_improved_manhattan.png")
    )
    
    # Also generate without blacklist filter for comparison
    plot_improved_manhattan(
        df,
        bin_size=BIN_SIZE,
        y_scale=Y_SCALE,
        filter_blacklist_regions=False,
        output_path=os.path.join(OUTPUT_DIR, "figB_manhattan_no_blacklist.png")
    )
    
    print("\nDone!")


if __name__ == "__main__":
    main()
