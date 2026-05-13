# sentence_stress_annotation.py
# Annotates sentence-level prosodic stress for audio narratives using forced alignment
# and the WhiStress model. Outputs per-word stress labels with timing information.

import os
import sys
import json
import re

import numpy as np
import librosa
import torch
import argparse

sys.path.insert(0, '/scratch/network/kg8941/brain_prosody/featurize/WhiStress')
from whistress import WhiStressInferenceClient


def tokenize(text: str) -> list[str]:
    """Normalize and split text into a list of lowercase word tokens."""
    text = text.replace('-', ' ').replace('—', ' ').replace('–', ' ')
    return re.sub(r"[^\w\s']", '', text.lower()).split()


def split_transcript_sentences(transcript: str) -> list[str]:
    """Split a transcript string into individual sentences on sentence-ending punctuation."""
    sentences = re.split(r'(?<=[.!?])\s+', transcript.strip())
    return [s.strip() for s in sentences if s.strip()]


def segment_sentences(aligned_words: list[dict], transcript: str) -> list[dict]:
    """Match transcript sentences to aligned word entries and return timing-annotated sentence records."""
    sentences = split_transcript_sentences(transcript)

    # Strip punctuation from aligned words so tokens match the normalized transcript tokens.
    all_tokens = [
        re.sub(r"[^\w']", '', w['word'].lower().replace('-', ' '))
        for w in aligned_words
    ]

    results = []
    cursor = 0

    for sent_idx, sentence in enumerate(sentences):
        sent_tokens = tokenize(sentence)
        if not sent_tokens:
            continue

        match_start = None
        for i in range(cursor, len(all_tokens) - len(sent_tokens) + 1):
            if all_tokens[i:i + len(sent_tokens)] == sent_tokens:
                match_start = i
                break

        if match_start is None:
            print(f"Sentence {sent_idx} not matched, skipping: {sentence[:60]}")
            continue

        match_end = match_start + len(sent_tokens)
        matched_all = aligned_words[match_start:match_end]

        # Timing boundaries come only from words that aligned successfully;
        # words with other statuses lack reliable timestamps.
        success_in_span = [w for w in matched_all if w.get('case') == 'success']
        if not success_in_span:
            print(f"Sentence {sent_idx} matched but no success words, skipping: {sentence[:60]}")
            cursor = match_end
            continue

        results.append({
            "sentence_idx": sent_idx,
            "words":        matched_all,
            "start":        success_in_span[0]['start'],
            "end":          success_in_span[-1]['end'],
            "text":         sentence,
        })
        cursor = match_end

    return results


def slice_audio(audio_arr: np.ndarray, sr: int, start: float, end: float) -> dict:
    """Return a dict with the audio slice and its sample rate, ready for WhiStress input."""
    s, e = int(start * sr), int(end * sr)
    return {"array": audio_arr[s:e].astype(np.float32), "sampling_rate": sr}


def align_stress_to_sentence(pairs: list[tuple], sentence: dict) -> list[dict]:
    """Map WhiStress word-stress pairs back onto aligned word entries, filling in any missing timing by interpolation."""
    aligned_words = [w for w in sentence['words'] if w.get('case') == 'success']
    results = []

    for i, (ws_word, stress) in enumerate(pairs):
        entry = {
            "word":            ws_word,
            "sentence_stress": bool(stress),
            "sentence_idx":    sentence['sentence_idx'],
        }
        if i < len(aligned_words):
            entry["start"] = aligned_words[i]['start']
            entry["end"]   = aligned_words[i]['end']
        results.append(entry)

    # WhiStress may produce more tokens than the aligner, leaving some without timestamps.
    # Interpolate between the nearest timed neighbours so every entry has a usable interval.
    for i, entry in enumerate(results):
        if "start" not in entry or "end" not in entry:
            prev_end = None
            for j in range(i - 1, -1, -1):
                if "end" in results[j]:
                    prev_end = results[j]["end"]
                    break

            next_start = None
            for j in range(i + 1, len(results)):
                if "start" in results[j]:
                    next_start = results[j]["start"]
                    break

            if prev_end is None:
                prev_end = sentence["start"]
            if next_start is None:
                next_start = sentence["end"]

            entry["start"] = prev_end
            entry["end"]   = next_start

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--story', default='pieman')
    args = parser.parse_args()
    story = args.story

    bids_dir = "/home/NEU480/datasets/narratives"
    device   = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    aligned_path    = os.path.join(bids_dir, 'stimuli', 'gentle', story, 'align.json')
    audio_path      = os.path.join(bids_dir, 'stimuli', f"{story}_audio.wav")
    transcript_path = os.path.join(bids_dir, 'stimuli', 'transcripts', f"{story}_transcript.txt")
    output_path     = f"outputs/{story}/{story}_sentence_stress.json"
    os.makedirs(f"outputs/{story}", exist_ok=True)

    print("Loading align.json...")
    with open(aligned_path) as f:
        aligned = json.load(f)

    print("Loading transcript...")
    with open(transcript_path, encoding='utf-8') as f:
        transcript = f.read()

    print("Segmenting sentences...")
    sentences = segment_sentences(aligned['words'], transcript)
    print(f"  {len(sentences)} sentences matched.")

    print("Loading audio...")
    audio_arr, sr = librosa.load(audio_path, sr=16000, mono=True)

    print("Loading WhiStress model...")
    client = WhiStressInferenceClient(device=device)

    all_results = []
    for sent in sentences:
        idx = sent['sentence_idx']
        print(f"  Sentence {idx:>4d}/{len(sentences)-1}  [{sent['start']:.1f}-{sent['end']:.1f}s]  {sent['text'][:60]}")
        chunk = slice_audio(audio_arr, sr, sent['start'], sent['end'])
        try:
            pairs = client.predict(audio=chunk, transcription=sent['text'], return_pairs=True)
            print(f"    pairs type={type(pairs).__name__}, count={len(pairs) if pairs is not None else 'None'}")
            all_results.extend(align_stress_to_sentence(pairs, sent))
        except Exception as e:
            import traceback; traceback.print_exc()

    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(all_results)} tokens to {output_path}")

    stressed   = [r['word'] for r in all_results if r['sentence_stress']]
    unstressed = [r['word'] for r in all_results if not r['sentence_stress']]
    print(f"Stressed ({len(stressed)}):   {' '.join(stressed[:20])}")
    print(f"Unstressed ({len(unstressed)}): {' '.join(unstressed[:20])}")