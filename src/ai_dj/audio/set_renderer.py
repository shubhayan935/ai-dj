"""Continuous-timeline multi-track DJ set renderer.

Eliminates splice jumps between solo bodies and transitions by:
1. Time-stretching each track once across its entire playable stretch onto a unified
   master BPM grid (no tempo step before/after overlaps).
2. Normalizing each track's full playable body once to target LUFS.
3. Carrying each transition's exact sample-level kick phase correction forward into
   Track B's continuous solo body so waveforms join seamlessly on-sample.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from ai_dj.audio.analyzer import AudioTrackCard
from ai_dj.audio.renderer import (
    RenderSpec,
    _time_stretch_wsola,
    normalize_lufs,
    render_transition,
)
from ai_dj.audio.verifier import TransitionQAReport, verify_transition


@dataclass(frozen=True)
class SetTransitionStep:
    """One planned transition between track_a and track_b in a continuous set."""

    card_a: AudioTrackCard
    card_b: AudioTrackCard
    spec: RenderSpec


@dataclass
class ContinuousSetResult:
    """Output of continuous-timeline set rendering."""

    audio: np.ndarray  # (2, N) float32
    sample_rate: int
    master_bpm: float
    duration_sec: float
    timeline: list[dict]
    qa_reports: list[dict]


def enforce_song_arc_cue_out(
    card: AudioTrackCard,
    cue_in_beat: int,
    proposed_cue_out: int,
    overlap_beats: int,
    min_solo_beats: int = 80,
    max_solo_beats: int = 240,
) -> int:
    """Ensure a track plays its buildup + first full drop/chorus before mixing out.

    - Never cuts a track before its first full drop/chorus finishes.
    - Allows exiting on a 2nd/3rd drop or post-drop breakdown/outro.
    """
    n_beats = len(card.beat_times)
    max_legal = max(cue_in_beat + 32, n_beats - overlap_beats - 4)

    # Identify drop/peak sections after cue_in_beat
    drops = [
        s for s in card.sections
        if s.label in ("drop", "chorus", "peak") and s.end_beat > cue_in_beat + 16
    ]
    min_after_first_drop = cue_in_beat + min_solo_beats
    if drops:
        first_drop = drops[0]
        # Let the first drop play out completely before starting the exit overlap
        min_after_first_drop = max(min_after_first_drop, first_drop.end_beat)

    min_legal = min(min_after_first_drop, max_legal)
    hi_legal = min(max_legal, max(min_legal + 32, cue_in_beat + max_solo_beats))

    if min_legal <= proposed_cue_out <= hi_legal:
        return proposed_cue_out

    # Prefer the end of the first drop or start of the 2nd drop / breakdown within [min_legal, hi_legal]
    candidates: list[int] = []
    if drops:
        candidates.append(drops[0].end_beat)
    if len(drops) >= 2:
        candidates.append(drops[1].start_beat)
        candidates.append(drops[1].end_beat)
    for s in card.sections:
        if s.label in ("breakdown", "outro", "bridge") and min_legal <= s.start_beat <= hi_legal:
            candidates.append(s.start_beat)
    valid = [c for c in candidates if min_legal <= c <= hi_legal]
    if valid:
        return min(valid, key=lambda c: abs(c - proposed_cue_out))

    # Fallback: bar-aligned beat inside [min_legal, hi_legal]
    clamped = max(min_legal, min(proposed_cue_out, hi_legal))
    return max(min_legal, min((clamped // 16) * 16, max_legal))


def enforce_song_arc_cue_in(
    card: AudioTrackCard,
    proposed_cue_in: int,
    overlap_beats: int,
) -> int:
    """Prefer entering Track B on an intro/verse/buildup/breakdown before its first drop.

    Prevents cold-entering directly onto a mid-song drop with no tension/buildup.
    """
    n_beats = len(card.beat_times)
    max_in = max(0, n_beats - overlap_beats - 96)
    cue = max(0, min(proposed_cue_in, max_in))

    # Check which section `cue` lands in
    landing = None
    for s in card.sections:
        if s.start_beat <= cue < s.end_beat:
            landing = s
            break

    # If model cold-entered directly on a drop, back up to the preceding build/breakdown/intro
    if landing is not None and landing.label in ("drop", "chorus", "peak"):
        preceding = [
            s for s in card.sections
            if s.start_beat < landing.start_beat
            and s.label in ("build", "buildup", "breakdown", "intro", "verse")
            and s.start_beat <= max_in
        ]
        if preceding:
            # Pick the nearest buildup/breakdown/intro before that drop (at least 16 beats of lead-in)
            best = preceding[-1]
            return max(0, min(best.start_beat, max_in))
        return 0
    return cue


def _load_stereo(path: str, sr: int) -> np.ndarray:
    y, _ = librosa.load(path, sr=sr, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y], axis=0)
    elif y.shape[0] > 2:
        y = y[:2]
    return y.astype(np.float32)


def _prepare_master_track(
    card: AudioTrackCard,
    master_bpm: float,
    sr: int,
    target_lufs: float,
    cache_dir: Path,
) -> tuple[AudioTrackCard, np.ndarray]:
    """Stretch track once onto master_bpm and normalize once to target_lufs."""
    y = _load_stereo(card.audio_path, sr)
    rate = master_bpm / max(card.bpm, 60.0)
    if abs(rate - 1.0) > 0.002 and 0.85 <= rate <= 1.18:
        y_master = _time_stretch_wsola(y, sr, rate)
        scale = 1.0 / rate
    else:
        y_master = y
        scale = 1.0

    y_master = normalize_lufs(y_master, sr, target_lufs)
    master_wav = cache_dir / f"{card.track_id}_master_{master_bpm:.2f}.wav"
    sf.write(str(master_wav), y_master.T, sr, subtype="PCM_16")

    new_beats = [float(bt * scale) for bt in card.beat_times]
    master_card = card.model_copy(
        update={
            "audio_path": str(master_wav),
            "bpm": float(master_bpm),
            "beat_times": new_beats,
            "duration_sec": float(y_master.shape[1] / sr),
        }
    )
    return master_card, y_master


def _to_stereo(y: np.ndarray) -> np.ndarray:
    if y.ndim == 1:
        return np.stack([y, y], axis=0).astype(np.float32)
    return y[:2].astype(np.float32)


def _xfade_join(a: np.ndarray, b: np.ndarray, fade_samples: int) -> np.ndarray:
    if a.shape[1] == 0:
        return b
    if b.shape[1] == 0:
        return a
    fn = min(fade_samples, a.shape[1] // 4, b.shape[1] // 4)
    if fn <= 2:
        return np.concatenate([a, b], axis=1)
    t = np.linspace(0.0, 0.5 * np.pi, fn, dtype=np.float32)
    mid = a[:, -fn:] * np.cos(t)[None, :] + b[:, :fn] * np.sin(t)[None, :]
    return np.concatenate([a[:, :-fn], mid, b[:, fn:]], axis=1)


def render_continuous_set(
    steps: list[SetTransitionStep],
    out_dir: Path,
    *,
    sr: int = 44100,
    target_lufs: float = -14.0,
    use_demucs: bool = True,
    master_bpm: float | None = None,
    outro_beats: int = 128,
) -> ContinuousSetResult:
    """Render an entire multi-track DJ set on one continuous master-BPM timeline."""
    if not steps:
        raise ValueError("steps must be non-empty")

    out_dir.mkdir(parents=True, exist_ok=True)
    master_cache = out_dir / "_master_tracks"
    master_cache.mkdir(parents=True, exist_ok=True)

    # Collect ordered unique tracks and pick unified master BPM (median of set)
    ordered_cards: list[AudioTrackCard] = [steps[0].card_a] + [s.card_b for s in steps]
    if master_bpm is None:
        bpms = sorted(c.bpm for c in ordered_cards)
        master_bpm = float(bpms[len(bpms) // 2])

    master_cards: dict[str, AudioTrackCard] = {}
    master_audio: dict[str, np.ndarray] = {}
    for c in ordered_cards:
        if c.track_id not in master_cards:
            mc, ma = _prepare_master_track(c, master_bpm, sr, target_lufs, master_cache)
            master_cards[c.track_id] = mc
            master_audio[c.track_id] = ma

    beat_dur = 60.0 / master_bpm
    fade_n = int(round(0.015 * sr))  # 15ms micro-crossfade on exact beat boundary

    pieces: list[np.ndarray] = []
    timeline: list[dict] = []
    qa_reports: list[dict] = []
    cursor_sec = 0.0

    # Track the exact sample cursor where the current track's solo body begins
    first_card = master_cards[steps[0].card_a.track_id]
    cur_start_sample = max(0, int(round(first_card.beat_times[0] * sr)) - int(0.04 * sr))
    pending_trim_gain = 1.0  # DJ channel-trim carried from previous overlap into Track A's solo

    for i, step in enumerate(steps):
        ma = master_cards[step.card_a.track_id]
        mb = master_cards[step.card_b.track_id]
        audio_a = master_audio[ma.track_id]

        # Exact sample in Track A where the overlap begins
        cue_a_idx = min(max(0, step.spec.cue_out_beat_a), len(ma.beat_times) - 1)
        ov_start_a_sample = int(round(ma.beat_times[cue_a_idx] * sr))

        # Model-controlled incoming channel trim (ramped back to 0 dB over 16 beats of solo body)
        trim_db = float(step.spec.trim_b_db)
        trim_b_gain = float(10.0 ** (trim_db / 20.0)) if abs(trim_db) > 0.05 else 1.0

        # Render transition on master-tempo tracks (rate == 1.0; render_transition applies trim_b_db)
        spec_m = step.spec.model_copy(
            update={"context_beats": 4, "target_lufs": target_lufs, "normalize_segments": False}
        )
        res = render_transition(ma, mb, spec_m, use_demucs=use_demucs, sr=sr)
        qa: TransitionQAReport = verify_transition(res, ma, mb, spec_m)

        # 1. Continuous solo body of Track A up to exact overlap start sample
        if ov_start_a_sample > cur_start_sample:
            solo_a = audio_a[:, cur_start_sample:ov_start_a_sample].copy()
            # Smoothly ride previous transition's channel trim back to 1.0 over first 16 beats
            if abs(pending_trim_gain - 1.0) > 1e-3:
                ramp_n = min(int(round(16 * beat_dur * sr)), solo_a.shape[1])
                if ramp_n > 2:
                    w = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, ramp_n, dtype=np.float32)))
                    curve = pending_trim_gain * (1.0 - w) + 1.0 * w
                    solo_a[:, :ramp_n] *= curve[None, :]
            if i == 0:
                fi = min(int(0.35 * sr), solo_a.shape[1] // 4)
                if fi > 2:
                    solo_a[:, :fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[None, :]
            pieces.append(solo_a)
            timeline.append({
                "track": ma.track_id,
                "type": "solo",
                "start_sec": round(cursor_sec, 1),
                "dur_sec": round(solo_a.shape[1] / sr, 1),
            })
            cursor_sec += solo_a.shape[1] / sr
        pending_trim_gain = trim_b_gain

        # 2. Exact overlap slice from render_transition (no duplicate pre/post!)
        mix_st = _to_stereo(res.mix)
        ov_audio = mix_st[:, res.overlap_start_sample : res.overlap_end_sample].copy()
        pieces.append(ov_audio)
        timeline.append({
            "track": f"{ma.track_id} -> {mb.track_id}",
            "type": "transition",
            "start_sec": round(cursor_sec, 1),
            "dur_sec": round(ov_audio.shape[1] / sr, 1),
            "style": spec_m.transition_style,
            "overlap_beats": spec_m.overlap_beats,
            "loop_a_beats": spec_m.loop_a_beats,
            "tease_b_beats": spec_m.tease_b_beats,
            "hold_a_stem": spec_m.hold_a_stem,
            "exit_fx": spec_m.exit_fx,
            "trim_b_db": spec_m.trim_b_db,
            "blend_curve": spec_m.blend_curve,
        })
        cursor_sec += ov_audio.shape[1] / sr

        qa_reports.append({
            "step": i + 1,
            "from": ma.track_id,
            "to": mb.track_id,
            "beat_drift_ms": qa.beat_drift_ms,
            "lufs_jump_db": qa.lufs_jump_db,
            "qa_score": qa.verifiable_reward,
            "flags": list(qa.defects_detected),
            "phase_correction_ms": res.phase_correction_ms,
        })

        # 3. Compute exact sample in Track B where overlap ended (carrying phase correction!)
        cue_b_idx = min(max(0, spec_m.cue_in_beat_b), len(mb.beat_times) - 1)
        cue_b_sample = int(round(mb.beat_times[cue_b_idx] * sr))
        phase_corr_samples = int(round((res.phase_correction_ms / 1000.0) * sr))
        ov_len_samples = res.overlap_end_sample - res.overlap_start_sample
        # Because Track B was delayed by +phase_corr_samples during overlap, the sample of
        # Track B playing at the end of overlap is cue_b_sample - phase_corr_samples + ov_len_samples.
        cur_start_sample = max(0, cue_b_sample - phase_corr_samples + ov_len_samples)

    # 4. Closing solo outro of final track
    last_mb = master_cards[steps[-1].card_b.track_id]
    last_audio = master_audio[last_mb.track_id]
    outro_len = int(round(outro_beats * beat_dur * sr))
    outro_end = min(last_audio.shape[1], cur_start_sample + outro_len)
    if outro_end > cur_start_sample:
        outro = last_audio[:, cur_start_sample:outro_end].copy()
        if abs(pending_trim_gain - 1.0) > 1e-3:
            ramp_n = min(int(round(16 * beat_dur * sr)), outro.shape[1])
            if ramp_n > 2:
                w = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, ramp_n, dtype=np.float32)))
                curve = pending_trim_gain * (1.0 - w) + 1.0 * w
                outro[:, :ramp_n] *= curve[None, :]
        fo = min(int(4.0 * sr), outro.shape[1] // 3)
        if fo > 2:
            outro[:, -fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[None, :]
        pieces.append(outro)
        timeline.append({
            "track": last_mb.track_id,
            "type": "outro",
            "start_sec": round(cursor_sec, 1),
            "dur_sec": round(outro.shape[1] / sr, 1),
        })
        cursor_sec += outro.shape[1] / sr

    full = pieces[0]
    for seg in pieces[1:]:
        full = _xfade_join(full, seg, fade_n)
    # Gentle transparent master limiter
    peak = float(np.max(np.abs(full))) if full.size else 1.0
    if peak > 0.96:
        full = np.tanh(full * (0.95 / peak)) * 0.96

    return ContinuousSetResult(
        audio=full.astype(np.float32),
        sample_rate=sr,
        master_bpm=master_bpm,
        duration_sec=float(full.shape[1] / sr),
        timeline=timeline,
        qa_reports=qa_reports,
    )


def export_set_mp3(result: ContinuousSetResult, out_mp3: Path, bitrate: str = "192k") -> Path:
    """Write ContinuousSetResult to a 192 kbps MP3 via temporary WAV."""
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_mp3.with_suffix(".wav")
    sf.write(str(tmp_wav), result.audio.T, result.sample_rate, subtype="PCM_16")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(tmp_wav), "-b:a", bitrate, str(out_mp3)],
        check=True,
    )
    return out_mp3
