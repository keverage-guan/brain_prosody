"""
parcel_results.py

Loads parcellation encoding/unique-R results, generates summary tables,
bar plots, glass-brain NIfTI maps, and overlap figures.
"""

import json
import itertools
import os

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import datasets as nilearn_datasets
from nilearn import plotting

try:
    from matplotlib_venn import venn2, venn3
    HAS_VENN = True
except ImportError:
    HAS_VENN = False
    print("matplotlib_venn not found — overlap will be shown as a heatmap.")


# --- Utility Functions ---

def load_json(path):
    """Loads data from a specified JSON file path."""
    with open(path) as f:
        return json.load(f)


def parcels_to_nifti(value_dict, atlas_img):
    """Paint {parcel_id: scalar} onto the Schaefer NIfTI volume."""
    vol = np.asarray(atlas_img.get_fdata(), dtype=int)
    paint = np.zeros(vol.shape, dtype=np.float32)
    
    for pid, val in value_dict.items():
        paint[vol == int(pid)] = val
        
    return nib.Nifti1Image(paint, atlas_img.affine, atlas_img.header)


def plot_unique_r_bars(df, feature_groups, alpha_threshold, output_path):
    """Generates bar plots for mean unique R values across feature groups."""
    fig, axes = plt.subplots(
        1, len(feature_groups),
        figsize=(5 * len(feature_groups), 4),
        sharey=False,
    )
    if len(feature_groups) == 1:
        axes = [axes]

    colors = plt.cm.tab10.colors
    for ax, (g, color) in zip(axes, zip(feature_groups, colors)):
        col = f"{g}_unique_r"
        sig = f"{g}_sig"
        vals = df[col].dropna()

        means = [vals.mean(), df.loc[df[sig], col].mean()]
        labels = ["All in mask", f"Sig (FDR<{alpha_threshold})"]

        for i, (label, mean) in enumerate(zip(labels, means)):
            bar_alpha = 0.4 if i == 0 else 1.0
            bar = ax.bar(label, mean, color=color, alpha=bar_alpha, edgecolor="black")
            ax.text(
                bar[0].get_x() + bar[0].get_width() / 2,
                bar[0].get_height() + 0.001,
                f"{mean:.4f}",
                ha="center", va="bottom", fontsize=10,
            )

        ax.set_title(g, fontsize=13, fontweight="bold")
        ax.set_ylabel("Mean unique R")
        ax.set_ylim(bottom=0)

    plt.suptitle("Mean Unique R by Feature Group", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_overlap(df, feature_groups, output_path):
    """Generates Venn diagrams or heatmap for significant parcel overlap."""
    sig_sets = {g: set(df.loc[df[f"{g}_sig"], "parcel_id"].astype(str))
                for g in feature_groups}

    if HAS_VENN and len(feature_groups) == 2:
        fig, ax = plt.subplots(figsize=(5, 5))
        venn2([sig_sets[g] for g in feature_groups], set_labels=feature_groups, ax=ax)
        plt.tight_layout()
    elif HAS_VENN and len(feature_groups) == 3:
        fig, ax = plt.subplots(figsize=(6, 6))
        venn3([sig_sets[g] for g in feature_groups], set_labels=feature_groups, ax=ax)
        plt.tight_layout()
    else:
        overlap = pd.DataFrame(index=feature_groups, columns=feature_groups, dtype=int)
        for g1, g2 in itertools.product(feature_groups, repeat=2):
            overlap.loc[g1, g2] = len(sig_sets[g1] & sig_sets[g2])
            
        fig, ax = plt.subplots(figsize=(max(5, len(feature_groups)), max(4, len(feature_groups))))
        im = ax.imshow(overlap.values.astype(int), cmap="Blues")
        ax.set_xticks(range(len(feature_groups)))
        ax.set_xticklabels(feature_groups, rotation=45, ha="right")
        ax.set_yticks(range(len(feature_groups)))
        ax.set_yticklabels(feature_groups)
        
        for i in range(len(feature_groups)):
            for j in range(len(feature_groups)):
                ax.text(j, i, overlap.iloc[i, j], ha="center", va="center", fontsize=11)
        
        plt.colorbar(im, ax=ax, label="# shared significant parcels")
        ax.set_title("Overlap of significant parcels")
        plt.tight_layout()

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


# --- Main Logic ---

def main():
    # Configuration
    N_ROIS = 800
    SPACE_TAG = "_voxel"
    RES_SUFFIX = "_resid"
    ALPHA = 0.05
    RESULTS_DIR = "results"
    PARCEL_DATA_DIR = "parcel_data"

    res_tag = f"_s{N_ROIS}{SPACE_TAG}{RES_SUFFIX}"
    out_dir = os.path.join(RESULTS_DIR, "parcel_results", f"s{N_ROIS}{SPACE_TAG}{RES_SUFFIX}".lstrip("_"))
    os.makedirs(out_dir, exist_ok=True)
    parcel_dir = os.path.join(RESULTS_DIR, "parcellation")

    # 1. Load Data
    print(f"Loading parcel results for tag '{res_tag}' ...")
    p_enc_r = load_json(f"{parcel_dir}/parcel_encoding_r{res_tag}.json")
    p_enc_p = load_json(f"{parcel_dir}/parcel_encoding_pvals{res_tag}.json")
    p_enc_base = load_json(f"{parcel_dir}/parcel_encoding_baseline{res_tag}.json")
    p_uni_r = load_json(f"{parcel_dir}/parcel_unique_r{res_tag}.json")
    p_uni_p = load_json(f"{parcel_dir}/parcel_unique_pvals{res_tag}.json")
    p_uni_base = load_json(f"{parcel_dir}/parcel_unique_r_baseline{res_tag}.json")

    feature_groups = list(p_uni_r.keys())
    parcel_ids = sorted(p_enc_r.keys(), key=lambda x: int(x))

    # 2. Build DataFrame
    rows = []
    for pid in parcel_ids:
        row = {
            "parcel_id": int(pid),
            "encoding_r": p_enc_r[pid],
            "encoding_p": p_enc_p[pid],
            "encoding_base": p_enc_base.get(pid, np.nan),
            "encoding_sig": p_enc_p[pid] < ALPHA,
        }
        for g in feature_groups:
            row[f"{g}_unique_r"] = p_uni_r[g].get(pid, np.nan)
            row[f"{g}_unique_p"] = p_uni_p[g].get(pid, np.nan)
            row[f"{g}_unique_base"] = p_uni_base[g].get(pid, np.nan)
            row[f"{g}_sig"] = p_uni_p[g].get(pid, 1.0) < ALPHA
        rows.append(row)

    df = pd.DataFrame(rows)

    # 3. Handle Atlas Mapping
    schaefer_n = min(1000, max(100, (N_ROIS // 100) * 100))
    atlas = nilearn_datasets.fetch_atlas_schaefer_2018(n_rois=schaefer_n, resolution_mm=2, data_dir=PARCEL_DATA_DIR)
    label_names = [l.decode() if isinstance(l, bytes) else l for l in atlas.labels]
    id_to_name = {i + 1: name for i, name in enumerate(label_names)}
    df["parcel_name"] = df["parcel_id"].map(id_to_name)
    atlas_img = nib.load(atlas.maps)

    # 4. Save Summary & Tables
    csv_path = os.path.join(out_dir, "parcel_summary.csv")
    df.sort_values("encoding_p").to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    # 5. Visualizations
    plot_unique_r_bars(df, feature_groups, ALPHA, os.path.join(out_dir, "unique_r_bar.png"))
    plot_overlap(df, feature_groups, os.path.join(out_dir, "sig_overlap.png"))

    # Glass Brain Plotting
    # Full Encoding
    enc_nii = parcels_to_nifti(p_enc_r, atlas_img)
    plotting.plot_glass_brain(enc_nii, colorbar=True, title="Encoding R", cmap="hot", 
                              vmin=0, output_file=os.path.join(out_dir, "enc_r_glass.png"))

    # Significant Encoding
    sig_enc_r = {pid: r for pid, r in p_enc_r.items() if p_enc_p[pid] < ALPHA}
    enc_sig_nii = parcels_to_nifti(sig_enc_r, atlas_img)
    plotting.plot_glass_brain(enc_sig_nii, colorbar=True, title=f"Encoding R (FDR < {ALPHA})", 
                              cmap="hot", vmin=0, output_file=os.path.join(out_dir, "enc_r_sig_glass.png"))

    # Feature Group Specific Glass Brains
    for g in feature_groups:
        unique_nii = parcels_to_nifti(p_uni_r[g], atlas_img)
        plotting.plot_glass_brain(unique_nii, colorbar=True, title=f"Unique R — {g}", 
                                  cmap="cold_hot", symmetric_cbar=False, 
                                  output_file=os.path.join(out_dir, f"unique_r_{g}_glass.png"))

    print(f"\nAll outputs written to: {out_dir}")


if __name__ == "__main__":
    main()