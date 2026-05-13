# plot_f0.py
# Extracts and plots the F0 (fundamental frequency) contour for a single
# Narratives dataset story using Parselmouth/Praat pitch tracking.

import os
import numpy as np
import librosa
import parselmouth
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

bids_dir = '/home/NEU480/datasets/narratives'
story = 'piemanpni'

audio_path = os.path.join(bids_dir, 'stimuli', f'{story}_audio.wav')

# Wide initial range so we don't clip anything during exploration.
PITCH_FLOOR = 50
PITCH_CEILING = 600

audio_arr, sr = librosa.load(audio_path, sr=None)
snd = parselmouth.Sound(audio_arr.astype(np.float64), sampling_frequency=sr)
pitch = snd.to_pitch(time_step=0.01, pitch_floor=PITCH_FLOOR,
                     pitch_ceiling=PITCH_CEILING)

times = pitch.xs()
f0_raw = pitch.selected_array['frequency']  # 0 indicates an unvoiced frame
voiced = f0_raw > 0

f0_times = times[voiced]
f0_voiced = f0_raw[voiced]

print(f"Voiced frames  : {voiced.sum()} / {len(times)}")
print(f"F0 min  (voiced): {f0_voiced.min():.1f} Hz")
print(f"F0 max  (voiced): {f0_voiced.max():.1f} Hz")
print(f"F0 mean (voiced): {f0_voiced.mean():.1f} Hz")
print(f"F0 p5           : {np.percentile(f0_voiced, 5):.1f} Hz")
print(f"F0 p95          : {np.percentile(f0_voiced, 95):.1f} Hz")

fig, axes = plt.subplots(2, 1, figsize=(14, 7),
                         gridspec_kw={'height_ratios': [3, 1.5]})
fig.suptitle(f'F0 contour — {story}', fontsize=13, fontweight='bold')

# Top panel: time-domain F0 scatter.
ax = axes[0]
ax.scatter(f0_times, f0_voiced, s=1.5, alpha=0.6, color='steelblue',
           rasterized=True, label='voiced frames')

# Overlay reference percentile lines so outlier frames are easy to spot.
for pct, ls, col in [(5, '--', 'tomato'), (95, '--', 'tomato'),
                     (50, '-', 'orange')]:
    val = np.percentile(f0_voiced, pct)
    ax.axhline(val, linestyle=ls, color=col, linewidth=1,
               label=f'p{pct} = {val:.0f} Hz')

ax.set_xlabel('Time (s)')
ax.set_ylabel('F0 (Hz)')
ax.set_xlim(0, times[-1])
ax.legend(fontsize=8, loc='upper right')
ax.yaxis.set_minor_locator(ticker.MultipleLocator(25))
ax.grid(axis='y', which='both', linewidth=0.4, alpha=0.5)

# Bottom panel: histogram of voiced F0 values.
ax2 = axes[1]
ax2.hist(f0_voiced, bins=120, color='steelblue', alpha=0.75, edgecolor='none')
ax2.set_xlabel('F0 (Hz)')
ax2.set_ylabel('Frame count')
ax2.axvline(np.percentile(f0_voiced, 5), color='tomato', linestyle='--',
            linewidth=1, label='p5 / p95')
ax2.axvline(np.percentile(f0_voiced, 95), color='tomato', linestyle='--',
            linewidth=1)
ax2.axvline(np.percentile(f0_voiced, 50), color='orange', linestyle='-',
            linewidth=1, label='median')
ax2.legend(fontsize=8)
ax2.grid(axis='y', linewidth=0.4, alpha=0.5)

plt.tight_layout()
out_png = f'f0_plots/{story}_f0_plot.png'
plt.savefig(out_png, dpi=150, bbox_inches='tight')
print(f'\nSaved → {out_png}')
plt.show()