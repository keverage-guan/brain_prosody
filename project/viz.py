"""
viz.py: Modules for data visualization and rendering of SRM and encoding results.
"""

import os
import pickle
import csv
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nibabel as nib
from nilearn import plotting

from utils import get_lang_mask, get_ref_img
from constants import RESULTS_DIR, FEATURES


SRM_DIR = os.path.join(RESULTS_DIR, 'srm')
ENCODING_DIR = os.path.join(RESULTS_DIR, 'encoding')
VIZ_DIR = os.path.join(RESULTS_DIR, 'viz')

os.makedirs(VIZ_DIR, exist_ok=True)


def plot_srm_curve(k_values):
    """Plots ISC vs number of components from the SRM experiment."""
    results, valid_ks = [], []
    for k in k_values:
        path = os.path.join(SRM_DIR, f"results_srm_k{k}.npy")
        if os.path.exists(path):
            results.append(np.load(path))
            valid_ks.append(k)

    if not results:
        print("plot_srm_curve: no SRM result files found, skipping.")
        return

    csv_path = os.path.join(VIZ_DIR, "srm_isc_by_k.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "mean_isc"])
        writer.writerows(zip(valid_ks, results))
    
    print(f"Saved: {csv_path}")

    plt.figure(figsize=(8, 5))
    plt.plot(valid_ks, results, marker='o', color='#2c3e50')
    plt.title("SRM Cross-Validation (Mean ISC)")
    plt.xlabel("k"), plt.ylabel("Mean ISC")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(VIZ_DIR, "srm_curve.png"))
    plt.close()
    
    print(f"Saved: {VIZ_DIR}/srm_curve.png")


def plot_encoding_glass_brain(mask, ref_img, space_tag="_voxel", res_suffix=""):
    """Plots voxel-wise encoding R-values using a glass brain projection."""
    path_rs = os.path.join(ENCODING_DIR, f"results_encoding{space_tag}{res_suffix}.npy")

    if not os.path.exists(path_rs):
        print(f"plot_encoding_glass_brain: {path_rs} not found, skipping.")
        return

    vmap = np.load(path_rs)
    # Define a threshold based on the top 20 percent of absolute R-values.
    thresh = np.percentile(np.abs(vmap), 80)
    vmap_thresh = np.where(np.abs(vmap) >= thresh, vmap, 0)

    vol = np.zeros(ref_img.shape[:3])
    # Map the 1D masked array back into the 3D volume space.
    vol[mask.reshape(ref_img.shape[:3])] = vmap_thresh

    stat_img = nib.Nifti1Image(vol, ref_img.affine)
    plotting.plot_glass_brain(
        stat_img,
        title="Encoding R (Voxel-wise Average)",
        colorbar=True, cmap='plasma', threshold=0.01, plot_abs=False, vmin=0
    )
    
    fname = f"encoding_map{space_tag}{res_suffix}.png"
    plt.savefig(os.path.join(VIZ_DIR, fname))
    plt.close()
    
    print(f"Saved: {VIZ_DIR}/{fname}")


def plot_pca_heatmaps(res_suffix=""):
    """Plots the PCA loadings to see which raw features drive the components."""
    path = os.path.join(ENCODING_DIR, f"pca_models{res_suffix}.pkl")
    if not os.path.exists(path):
        print(f"plot_pca_heatmaps: {path} not found, skipping.")
        return

    with open(path, "rb") as f:
        pca_models = pickle.load(f)

    for group, (pca, indices) in pca_models.items():
        plt.figure(figsize=(12, 6))
        sns.heatmap(pca.components_, cmap='RdBu_r', center=0, xticklabels=FEATURES[group])
        plt.title(f"PCA Loadings: {group}")
        plt.tight_layout()
        
        fname = f"pca_loadings_{group}{res_suffix}.png"
        plt.savefig(os.path.join(VIZ_DIR, fname))
        plt.close()
        
        print(f"Saved: {VIZ_DIR}/{fname}")


def plot_variance_partitioning(mask, ref_img, space_tag="_voxel", res_suffix=""):
    """Plots the unique R contribution of each feature group across the brain."""
    path_vp = os.path.join(ENCODING_DIR, f"group_unique{space_tag}{res_suffix}.npy")
    if not os.path.exists(path_vp):
        print(f"plot_variance_partitioning: {path_vp} not found, skipping.")
        return

    group_unique_rs = np.load(path_vp, allow_pickle=True).item()
    # Check if the current suffix indicates processing on residualized data.
    residual = res_suffix == "_resid"

    fig = plt.figure(figsize=(10, 3 * len(group_unique_rs)))
    for i, (group, vmap) in enumerate(group_unique_rs.items()):
        thresh = np.percentile(vmap, 80)
        vmap_thresh = np.where(vmap >= thresh, vmap, 0)

        vol = np.zeros(ref_img.shape[:3])
        vol[mask.reshape(ref_img.shape[:3])] = vmap_thresh
        stat_img = nib.Nifti1Image(vol, ref_img.affine)

        ax = fig.add_subplot(len(group_unique_rs), 1, i + 1)
        title = f"Unique: {group} (Residual)" if residual else f"Unique: {group}"
        plotting.plot_glass_brain(
            stat_img,
            title=title,
            axes=ax, colorbar=True, cmap='plasma', threshold=0.01
        )

    fname = f"variance_partitioning{space_tag}{res_suffix}.png"
    plt.savefig(os.path.join(VIZ_DIR, fname))
    plt.close()
    
    print(f"Saved: {VIZ_DIR}/{fname}")


if __name__ == "__main__":
    m, ref = get_lang_mask(), get_ref_img()

    plot_srm_curve([3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100])

    # Iterate through all available spatial levels and data types for visualization.
    for space in ["_voxel", "_srm_k30", "_srm_k70", "_srm_k100"]:
        for resid in ["", "_resid"]:
            plot_encoding_glass_brain(m, ref, space_tag=space, res_suffix=resid)
            plot_variance_partitioning(m, ref, space_tag=space, res_suffix=resid)

    plot_pca_heatmaps()
    plot_pca_heatmaps(res_suffix="_resid")