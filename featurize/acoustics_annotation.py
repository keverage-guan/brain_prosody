# acoustics_annotation.py
# Extracts per-TR acoustic features (F0 and RMS amplitude) from fMRI+audio BIDS data.

import os
import argparse
import numpy as np
import librosa
import parselmouth
import pandas as pd
from pathlib import Path


def parse_args():
    """Parse command-line arguments for acoustic feature extraction."""
    parser = argparse.ArgumentParser(description='Extract per-TR acoustic features from fMRI+audio BIDS data.')
    parser.add_argument('--pitch-floor',   type=float, default=75.0,  help='Pitch floor in Hz (default: 75)')
    parser.add_argument('--pitch-ceiling', type=float, default=500.0, help='Pitch ceiling in Hz (default: 500)')
    parser.add_argument('--time-step',     type=float, default=0.01,  help='Pitch time step in seconds (default: 0.01)')
    parser.add_argument('--frame-length',  type=float, default=0.025, help='RMS frame length in seconds (default: 0.025)')
    parser.add_argument('--hop-length',    type=float, default=0.010, help='RMS hop length in seconds (default: 0.010)')
    parser.add_argument('--tr',            type=float, default=1.5,   help='TR in seconds (default: 1.5)')
    parser.add_argument('--story',         type=str,   default='pieman')
    return parser.parse_args()


def segment_slope(x_vals, y_vals, idx_pivot):
    """Compute linear slopes for the segments before and after a pivot index."""
    slope_a = None
    slope_b = None

    if idx_pivot > 0:
        x_a = x_vals[:idx_pivot + 1]
        y_a = y_vals[:idx_pivot + 1]
        if len(x_a) >= 2:
            slope_a = float(np.polyfit(x_a, y_a, 1)[0])

    if idx_pivot < len(x_vals) - 1:
        x_b = x_vals[idx_pivot:]
        y_b = y_vals[idx_pivot:]
        if len(x_b) >= 2:
            slope_b = float(np.polyfit(x_b, y_b, 1)[0])

    return slope_a, slope_b


def main():
    """Extract F0 and RMS amplitude features for each TR and save results to JSON."""
    args = parse_args()

    bids_dir = '/home/NEU480/datasets/narratives'
    story = args.story
    audio_path = os.path.join(bids_dir, 'stimuli', f'{story}_audio.wav')

    audio_arr, sr = librosa.load(audio_path, sr=None)
    TR = args.tr
    n_TRs = int(np.ceil(len(audio_arr) / sr / TR))

    print(f"Audio duration  : {len(audio_arr) / sr:.2f} s")
    print(f"TR              : {TR:.3f} s")
    print(f"Number of TRs   : {n_TRs}")
    print(f"\nPitch  floor={args.pitch_floor} Hz  ceiling={args.pitch_ceiling} Hz  time_step={args.time_step} s")
    print(f"RMS    frame={args.frame_length} s  hop={args.hop_length} s\n")

    snd = parselmouth.Sound(audio_arr.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch(
        time_step=args.time_step,
        pitch_floor=args.pitch_floor,
        pitch_ceiling=args.pitch_ceiling,
    )

    frame_len = int(args.frame_length * sr)
    hop_len = int(args.hop_length * sr)
    records = []

    for tr_i in range(n_TRs):
        t_start = tr_i * TR
        t_end = t_start + TR

        # F0 features
        pitch_times = pitch.xs()
        pitch_vals = pitch.selected_array['frequency']
        mask_tr = (pitch_times >= t_start) & (pitch_times < t_end)

        # Unvoiced frames have a frequency of 0, so filter them out before computing statistics.
        f0_voiced = pitch_vals[mask_tr & (pitch_vals > 0)]

        f0_mean = np.mean(f0_voiced) if len(f0_voiced) > 0 else None
        f0_var = np.var(f0_voiced) if len(f0_voiced) > 1 else None
        f0_max = np.max(f0_voiced) if len(f0_voiced) > 0 else None
        f0_min = np.min(f0_voiced) if len(f0_voiced) > 0 else None
        voiced_fraction = len(f0_voiced) / max(mask_tr.sum(), 1)

        f0_max_time = f0_min_time = f0_slope = None
        f0_slope_start_to_max = f0_slope_max_to_end = None
        f0_slope_start_to_min = f0_slope_min_to_end = None

        if len(f0_voiced) > 0:
            pitch_times_voiced = pitch_times[mask_tr & (pitch_vals > 0)]
            idx_max = int(np.argmax(f0_voiced))
            idx_min = int(np.argmin(f0_voiced))
            f0_max_time = float(pitch_times_voiced[idx_max] - t_start)
            f0_min_time = float(pitch_times_voiced[idx_min] - t_start)

            if len(f0_voiced) > 1:
                # Normalize time to [0, 1] so the slope reflects relative pitch trajectory
                # rather than being scaled by absolute timestamp values.
                t_norm = (pitch_times_voiced - pitch_times_voiced[0]) / (
                    pitch_times_voiced[-1] - pitch_times_voiced[0]
                    if pitch_times_voiced[-1] != pitch_times_voiced[0] else 1.0
                )
                f0_slope = float(np.polyfit(t_norm, f0_voiced, 1)[0])
                f0_slope_start_to_max, f0_slope_max_to_end = segment_slope(pitch_times_voiced, f0_voiced, idx_max)
                f0_slope_start_to_min, f0_slope_min_to_end = segment_slope(pitch_times_voiced, f0_voiced, idx_min)

        # Amplitude (RMS) features
        s_start = int(np.round(t_start * sr))
        s_end = int(np.round(t_end * sr))
        chunk = audio_arr[s_start:s_end]
        rms_frames = librosa.feature.rms(y=chunk, frame_length=frame_len, hop_length=hop_len)[0]

        amp_mean = float(np.mean(rms_frames))
        amp_var = float(np.var(rms_frames))
        amp_max = float(np.max(rms_frames)) if len(rms_frames) > 0 else None
        amp_min = float(np.min(rms_frames)) if len(rms_frames) > 0 else None

        amp_max_time = amp_min_time = amp_slope = None
        amp_slope_start_to_max = amp_slope_max_to_end = None
        amp_slope_start_to_min = amp_slope_min_to_end = None

        if len(rms_frames) > 0:
            frame_indices = np.arange(len(rms_frames))
            # Convert frame indices to absolute time so max/min times are comparable to F0 times.
            frame_times_abs = s_start / sr + (frame_indices * hop_len / sr)
            idx_amp_max = int(np.argmax(rms_frames))
            idx_amp_min = int(np.argmin(rms_frames))
            amp_max_time = float(frame_times_abs[idx_amp_max] - t_start)
            amp_min_time = float(frame_times_abs[idx_amp_min] - t_start)

            if len(rms_frames) > 1:
                amp_slope = float(np.polyfit(frame_indices, rms_frames, 1)[0])
                amp_slope_start_to_max, amp_slope_max_to_end = segment_slope(frame_times_abs, rms_frames, idx_amp_max)
                amp_slope_start_to_min, amp_slope_min_to_end = segment_slope(frame_times_abs, rms_frames, idx_amp_min)

        records.append({
            'tr': tr_i,
            't_start': t_start,
            't_end': t_end,
            'f0_mean_hz': f0_mean,
            'f0_var_hz2': f0_var,
            'f0_max_hz': f0_max,
            'f0_max_time_s': f0_max_time,
            'f0_min_hz': f0_min,
            'f0_min_time_s': f0_min_time,
            'f0_slope': f0_slope,
            'f0_slope_start_to_max': f0_slope_start_to_max,
            'f0_slope_max_to_end': f0_slope_max_to_end,
            'f0_slope_start_to_min': f0_slope_start_to_min,
            'f0_slope_min_to_end': f0_slope_min_to_end,
            'voiced_fraction': voiced_fraction,
            'amp_mean_rms': amp_mean,
            'amp_var_rms': amp_var,
            'amp_max_rms': amp_max,
            'amp_max_time_s': amp_max_time,
            'amp_min_rms': amp_min,
            'amp_min_time_s': amp_min_time,
            'amp_slope': amp_slope,
            'amp_slope_start_to_max': amp_slope_start_to_max,
            'amp_slope_max_to_end': amp_slope_max_to_end,
            'amp_slope_start_to_min': amp_slope_start_to_min,
            'amp_slope_min_to_end': amp_slope_min_to_end,
        })

    df = pd.DataFrame(records)
    print(df.head(10).to_string(index=False))

    out_dir = Path(f'outputs/{story}')
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = str(out_dir / f'{story}_acoustics.json')
    df.to_json(out_path, orient='records', indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == '__main__':
    main()