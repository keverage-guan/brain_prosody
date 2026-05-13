"""
story_subjects.py

This script identifies subject overlap across different narrative tasks by scanning BIDS 
directories, saving the results to a JSON file, and generating a visual overlap matrix.
"""

import os
import json
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from pathlib import Path

# Define directory paths for the BIDS dataset and derivative functional files
bids_dir = '/home/NEU480/datasets/narratives'
func_dir = os.path.join(bids_dir, 'derivatives', 'afni-nosmooth')

story_subjects = {}

# Iterate over all subject folders in the functional directory
for subj_folder in sorted(Path(func_dir).iterdir()):
    # Skip any files or folders that do not follow the standard subject naming convention
    if not subj_folder.name.startswith('sub-'):
        continue
    
    subj = subj_folder.name
    func_path = subj_folder / 'func'
    
    # Ensure the functional data subdirectory exists before attempting to scan it
    if not func_path.exists():
        continue

    for f in sorted(func_path.iterdir()):
        name = f.name
        
        # Filter for specific preprocessed BOLD files in MNI space
        if not name.endswith('_space-MNI152NLin2009cAsym_res-native_desc-clean_bold.nii.gz'):
            continue

        # Extract the task name from the BIDS filename components
        parts = name.split('_')
        task_part = next((p for p in parts if p.startswith('task-')), None)
        
        if task_part is None:
            continue
            
        story = task_part.replace('task-', '')

        # Map each unique story to a list of subjects who participated in it
        if story not in story_subjects:
            story_subjects[story] = []
        if subj not in story_subjects[story]:
            story_subjects[story].append(subj)

# Save the resulting dictionary to a formatted JSON file
output_path = 'story_subjects.json'
with open(output_path, 'w') as f:
    json.dump(story_subjects, f, indent=2)

print(f"Found {len(story_subjects)} stories:")
for story, subjects in sorted(story_subjects.items()):
    print(f"    {story}: {len(subjects)} subjects")

# Prepare to build an overlap matrix representing shared subjects between tasks
stories = sorted(story_subjects.keys())
sets = {s: set(story_subjects[s]) for s in stories}
n = len(stories)
matrix = np.zeros((n, n), dtype=int)

# Populate the matrix by calculating the intersection of subject sets for every story pair
for i, s1 in enumerate(stories):
    for j, s2 in enumerate(stories):
        matrix[i, j] = len(sets[s1] & sets[s2])

# Initialize the heatmap plot with dimensions scaled to the number of stories
fig, ax = plt.subplots(figsize=(max(8, n * 0.6), max(6, n * 0.5)))
im = ax.imshow(matrix, cmap='YlOrRd')
plt.colorbar(im, ax=ax, label='Shared subjects')

ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels(stories, rotation=45, ha='right', fontsize=8)
ax.set_yticklabels(stories, fontsize=8)

# Annotate each cell with the raw count of shared subjects
for i in range(n):
    for j in range(n):
        # Switch text color to white for darker cells to ensure sufficient contrast
        text_color = 'black' if matrix[i, j] < matrix.max() * 0.7 else 'white'
        ax.text(j, i, str(matrix[i, j]),
                ha='center', va='center', fontsize=7,
                color=text_color)

ax.set_title('Subject overlap between stories', fontsize=13, pad=12)
fig.tight_layout()

# Save the final visualization to a high-resolution PNG file
img_path = 'story_overlap_matrix.png'
fig.savefig(img_path, dpi=150, bbox_inches='tight')
plt.close(fig)

print(f"\nSaved overlap matrix to {img_path}")