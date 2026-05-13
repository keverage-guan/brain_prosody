# common_subjects.py
# This script identifies and exports a list of subjects who have completed all four specified narrative tasks within a BIDS dataset.

import os
from pathlib import Path

bids_dir = '/home/NEU480/datasets/narratives'
func_dir = os.path.join(bids_dir, 'derivatives', 'afni-nosmooth')

target_stories = {'bronx', 'black', 'forgot', 'piemanpni'}
story_subjects = {story: set() for story in target_stories}

# We iterate through the directory to identify valid subject folders and process their functional data.
for subj_folder in sorted(Path(func_dir).iterdir()):
    if not subj_folder.name.startswith('sub-'):
        continue
        
    subj = subj_folder.name
    func_path = subj_folder / 'func'
    
    # We skip subjects that do not have a functional data subdirectory.
    if not func_path.exists():
        continue

    for f in sorted(func_path.iterdir()):
        name = f.name
        
        # We only consider files that match the specific preprocessing and space suffixes.
        if not name.endswith('_space-MNI152NLin2009cAsym_res-native_desc-clean_bold.nii.gz'):
            continue

        parts = name.split('_')
        task_part = next((p for p in parts if p.startswith('task-')), None)
        
        if task_part is None:
            continue
            
        story = task_part.replace('task-', '')

        # If the task matches one of our target stories, we record this subject as having completed it.
        if story in target_stories:
            story_subjects[story].add(subj)

# We find the intersection of all sets to isolate subjects who appear in every required task category.
all_four = sorted(set.intersection(*story_subjects.values()))

print(f"Subjects with all four stories ({len(all_four)})")

output_path = 'common_subjects.txt'

# The final list of subject IDs is written to a text file for use in subsequent analysis pipelines.
with open(output_path, 'w') as f:
    for subj in all_four:
        f.write(subj + '\n')