"""v5 Training Pipeline: Balanced 5-Family Diverse DSL Audio-Native SFT -> Audio-Conditional GRPO.

Fixes v4's pure-GRPO loop collapse by:
1. Supervising on balanced, audio-conditional examples across 5 real-DJ move families:
   - progressive_morph (pure 3-band drum morph, no loop/FX)
   - vocal_bridge (vocal hold + echo-out, no loop)
   - extended_tease (48-beat Deck B early loop tease via composable dsl_program)
   - loop_tighten_fx (Deck A 8-beat loop + tighten + HPF/echo-out on moderate key shifts)
   - drop_swap_cut (16-beat quick_cut / echo-out on clashing keys or large BPM gaps)
2. Enforcing the Song-Arc Rule in every SFT target and GRPO reward:
   - Enter Track B on intro/build/breakdown before its first drop (never cold-drop).
   - Exit Track A after its first full drop/chorus finishes.
3. Upgrading listening clips from 3.0s -> 8.0s (full 4-bar musical phrases) into Inkling-Small.
4. Incorporating real-DJ transitions from both the Jamendo house pool AND the friend's party set.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path

from ai_dj.audio.analyzer import AudioTrackCard, camelot_distance
from ai_dj.audio.cdj_dsl import CDJProgram
from ai_dj.audio.set_renderer import enforce_song_arc_cue_in, enforce_song_arc_cue_out
from ai_dj.rl.audio_native import build_audio_native_messages
from ai_dj.rl.grpo_env import (
    MOVE_FAMILIES,
    AudioTransitionTask,
    _section_at_beat,
    load_electronic_track_cards,
    score_creative_plan,
)
from ai_dj.rl.tinker_grpo import GRPOConfig, run_tinker_grpo
from ai_dj.training.tinker_sft import load_tokenizer_and_renderer

BASE_MODEL = "thinkingmachines/Inkling-Small"


def _pick_song_arc_cues(
    card_a: AudioTrackCard, card_b: AudioTrackCard, overlap_beats: int
) -> tuple[int, int]:
    """Pick bar-1 song-arc compliant (cue_out_a, cue_in_b)."""
    # Track A: exit after first full drop finishes (post-drop breakdown, outro, or 2nd drop)
    drops_a = [s for s in card_a.sections if s.label == "drop"]
    default_out = (
        drops_a[0].end_beat
        if drops_a
        else max(64, int(len(card_a.beat_times) * 0.65))
    )
    cue_out_a = enforce_song_arc_cue_out(
        card_a, cue_in_beat=0, proposed_cue_out=default_out, overlap_beats=overlap_beats
    )

    # Track B: enter on intro/build/breakdown before its first drop
    drops_b = [s for s in card_b.sections if s.label == "drop"]
    proposed_in = 0
    if drops_b:
        first_drop_start = drops_b[0].start_beat
        pre_secs = [
            s
            for s in card_b.sections
            if s.start_beat < first_drop_start
            and s.label in ("build", "buildup", "breakdown", "intro", "groove")
        ]
        if pre_secs:
            # Prefer a buildup/breakdown whose length is near overlap_beats so overlap lands on drop!
            best = min(
                pre_secs,
                key=lambda s: abs((first_drop_start - s.start_beat) - overlap_beats),
            )
            proposed_in = best.start_beat
    cue_in_b = enforce_song_arc_cue_in(card_b, proposed_in, overlap_beats)
    return cue_out_a, cue_in_b


def _build_plan_for_family(
    family: str,
    card_a: AudioTrackCard,
    card_b: AudioTrackCard,
) -> dict:
    """Construct a valid CreativeMixPlan JSON dict for the chosen move family."""
    if family == "drop_swap_cut":
        ov = 16
        cue_out_a, cue_in_b = _pick_song_arc_cues(card_a, card_b, ov)
        return {
            "next_track_id": card_b.track_id,
            "transition_style": "quick_cut",
            "overlap_beats": ov,
            "cue_out_beat_prev": cue_out_a,
            "cue_in_beat_next": cue_in_b,
            "bass_swap_beat_frac": 0.50,
            "hat_morph_end_frac": 0.45,
            "harmony_strip_a_end_frac": 0.40,
            "harmony_entry_b_start_frac": 0.50,
            "vocal_entry_b_start_frac": 0.50,
            "loop_a_beats": 0,
            "loop_a_tighten": False,
            "hold_a_stem": "none",
            "exit_fx": "echo_out",
        }

    if family == "vocal_bridge":
        ov = 32
        cue_out_a, cue_in_b = _pick_song_arc_cues(card_a, card_b, ov)
        return {
            "next_track_id": card_b.track_id,
            "transition_style": "stem_strip_blend",
            "overlap_beats": ov,
            "cue_out_beat_prev": cue_out_a,
            "cue_in_beat_next": cue_in_b,
            "bass_swap_beat_frac": 0.50,
            "hat_morph_end_frac": 0.40,
            "harmony_strip_a_end_frac": 0.35,
            "harmony_entry_b_start_frac": 0.25,
            "vocal_entry_b_start_frac": 0.75,
            "loop_a_beats": 0,
            "loop_a_tighten": False,
            "hold_a_stem": "vocals",
            "exit_fx": "echo_out",
        }

    if family == "extended_tease":
        ov = 48
        cue_out_a, cue_in_b = _pick_song_arc_cues(card_a, card_b, ov)
        return {
            "next_track_id": card_b.track_id,
            "transition_style": "stem_strip_blend",
            "overlap_beats": ov,
            "cue_out_beat_prev": cue_out_a,
            "cue_in_beat_next": cue_in_b,
            "bass_swap_beat_frac": 0.65,
            "hat_morph_end_frac": 0.50,
            "harmony_strip_a_end_frac": 0.55,
            "harmony_entry_b_start_frac": 0.15,
            "vocal_entry_b_start_frac": 0.70,
            "loop_a_beats": 0,
            "loop_a_tighten": False,
            "hold_a_stem": "none",
            "exit_fx": "none",
            "dsl_program": CDJProgram.model_validate({
                "name": "extended_tease",
                "overlap_beats": ov,
                "deck_a": {
                    "drums_low": [{"beat": 0, "gain": 1.0}, {"beat": 31, "gain": 1.0}, {"beat": 32, "gain": 0.0}, {"beat": ov, "gain": 0.0}],
                    "drums_mid": [{"beat": 0, "gain": 1.0}, {"beat": 24, "gain": 0.85}, {"beat": 32, "gain": 0.0}, {"beat": ov, "gain": 0.0}],
                    "drums_high": [{"beat": 0, "gain": 1.0}, {"beat": 20, "gain": 0.5}, {"beat": 32, "gain": 0.0}, {"beat": ov, "gain": 0.0}],
                    "bass": [{"beat": 0, "gain": 1.0}, {"beat": 31, "gain": 1.0}, {"beat": 32, "gain": 0.0}, {"beat": ov, "gain": 0.0}],
                    "other": [{"beat": 0, "gain": 1.0}, {"beat": 28, "gain": 0.0}, {"beat": ov, "gain": 0.0}],
                    "vocals": [{"beat": 0, "gain": 1.0}, {"beat": 20, "gain": 0.0}, {"beat": ov, "gain": 0.0}],
                },
                "deck_b": {
                    "drums_low": [{"beat": 0, "gain": 0.0}, {"beat": 31, "gain": 0.0}, {"beat": 32, "gain": 1.0}, {"beat": ov, "gain": 1.0}],
                    "drums_mid": [{"beat": 0, "gain": 0.0}, {"beat": 16, "gain": 0.45}, {"beat": 32, "gain": 1.0}, {"beat": ov, "gain": 1.0}],
                    "drums_high": [{"beat": 0, "gain": 0.0}, {"beat": 8, "gain": 0.65}, {"beat": 24, "gain": 1.0}, {"beat": ov, "gain": 1.0}],
                    "bass": [{"beat": 0, "gain": 0.0}, {"beat": 31, "gain": 0.0}, {"beat": 32, "gain": 1.0}, {"beat": ov, "gain": 1.0}],
                    "other": [{"beat": 0, "gain": 0.0}, {"beat": 8, "gain": 0.50}, {"beat": 28, "gain": 1.0}, {"beat": ov, "gain": 1.0}],
                    "vocals": [{"beat": 0, "gain": 0.0}, {"beat": 32, "gain": 0.0}, {"beat": 36, "gain": 1.0}, {"beat": ov, "gain": 1.0}],
                    "loop": {
                        "start_beat": 0,
                        "end_beat": 24,
                        "length_beats": 8,
                        "tighten": False,
                    },
                },
                "fx": [
                    {
                        "deck": "a",
                        "stem": "other",
                        "fx_type": "hpf_sweep",
                        "start_beat": 16,
                        "end_beat": 28,
                        "start_hz": 180.0,
                        "end_hz": 2400.0,
                    }
                ],
            }).model_dump(),
        }

    if family == "loop_tighten_fx":
        ov = 32
        cue_out_a, cue_in_b = _pick_song_arc_cues(card_a, card_b, ov)
        return {
            "next_track_id": card_b.track_id,
            "transition_style": "stem_strip_blend",
            "overlap_beats": ov,
            "cue_out_beat_prev": cue_out_a,
            "cue_in_beat_next": cue_in_b,
            "bass_swap_beat_frac": 0.55,
            "hat_morph_end_frac": 0.45,
            "harmony_strip_a_end_frac": 0.40,
            "harmony_entry_b_start_frac": 0.20,
            "vocal_entry_b_start_frac": 0.60,
            "loop_a_beats": 8,
            "loop_a_tighten": True,
            "hold_a_stem": "loop_all",
            "exit_fx": "hpf_echo_out",
        }

    # Default: progressive_morph (pure 3-band progressive drum morph, NO loop, NO FX)
    ov = 32
    cue_out_a, cue_in_b = _pick_song_arc_cues(card_a, card_b, ov)
    return {
        "next_track_id": card_b.track_id,
        "transition_style": "stem_strip_blend",
        "overlap_beats": ov,
        "cue_out_beat_prev": cue_out_a,
        "cue_in_beat_next": cue_in_b,
        "bass_swap_beat_frac": 0.50,
        "hat_morph_end_frac": 0.45,
        "harmony_strip_a_end_frac": 0.40,
        "harmony_entry_b_start_frac": 0.20,
        "vocal_entry_b_start_frac": 0.60,
        "loop_a_beats": 0,
        "loop_a_tighten": False,
        "hold_a_stem": "none",
        "exit_fx": "none",
    }


def _select_family_for_pair(
    card_a: AudioTrackCard,
    card_b: AudioTrackCard,
    counts: Counter[str],
    rng: random.Random,
) -> str:
    """Choose the audio-appropriate move family while keeping class balance."""
    cam = camelot_distance(card_a.camelot, card_b.camelot)
    bpm_gap = abs(card_a.bpm - card_b.bpm) / max(card_a.bpm, 1.0)

    cue_out_a, cue_in_b = _pick_song_arc_cues(card_a, card_b, 32)
    sec_a = _section_at_beat(card_a, cue_out_a)
    sec_b = _section_at_beat(card_b, cue_in_b)
    a_voc = sec_a.vocal_ratio if sec_a is not None else card_a.vocal_ratio
    b_voc = sec_b.vocal_ratio if sec_b is not None else card_b.vocal_ratio

    if a_voc >= 0.18 and b_voc < 0.18:
        return "vocal_bridge"
    if cam >= 3 or bpm_gap > 0.045:
        return "drop_swap_cut"
    if cam <= 1 and bpm_gap <= 0.03:
        # Alternate between pure progressive_morph and extended_tease
        if counts["extended_tease"] < counts["progressive_morph"]:
            return "extended_tease"
        return "progressive_morph"
    # Moderate key shift (cam == 2): balance loop_tighten_fx and extended_tease
    if counts["loop_tighten_fx"] <= counts["extended_tease"]:
        return "loop_tighten_fx"
    return rng.choice(["extended_tease", "progressive_morph"])


def build_v5_sft_dataset(
    jamendo_train_jsonl: Path = Path("data/stage1/house_pool/train_cards.jsonl"),
    user_crate_json: Path = Path("data/user_crate/crate_cards.json"),
    target_examples: int = 100,
    seed: int = 205,
) -> list[tuple[AudioTransitionTask, dict, str]]:
    """Build balanced 5-family SFT examples from Jamendo train + real friend-set pairs."""
    rng = random.Random(seed)
    jam_cards = load_electronic_track_cards(jamendo_train_jsonl, min_local_stability=0.70)

    # Load user's party/friend-set studio tracks (125-135 BPM stable club tracks)
    crate_cards: list[AudioTrackCard] = []
    if user_crate_json.exists():
        raw = json.loads(user_crate_json.read_text())
        for entry in raw.values():
            c = AudioTrackCard.model_validate(entry["card"])
            if 120.0 <= c.bpm <= 135.0 and c.bpm_stability >= 0.90:
                crate_cards.append(c)

    by_id = {c.track_id: c for c in crate_cards}

    # Explicit real-DJ friend-set consecutive pairs (from Shazam scan)
    friend_pairs_ids = [
        ("ariana_grande_break_free_feat_zedd_audio", "zedd_clarity_feat_foxes"),
        ("zedd_clarity_feat_foxes", "zedd_stay_the_night_ft_hayley_williams"),
        ("levels_original_version", "calvin_harris_sweet_nothing_ft_florence_welch"),
        ("calvin_harris_sweet_nothing_ft_florence_welch", "nadia_ali_starkillers_alex_kenji_pressure_alesso"),
        ("nadia_ali_starkillers_alex_kenji_pressure_alesso", "calvin_harris_summer_audio"),
        ("heads_will_roll_a_trak_remix", "peggy_gou_it_goes_like_nanana_official_video"),
        ("peggy_gou_it_goes_like_nanana_official_video", "u_should_be_dancing"),
        ("troye_sivan_rush_lyric_video", "john_summit_guz_what_a_life_ft_stevie_appleton"),
        ("john_summit_guz_what_a_life_ft_stevie_appleton", "john_summit_absolutely_don_t_believe_it"),
        ("john_summit_absolutely_don_t_believe_it", "dom_dolla_miracle_maker_feat_clementine_douglas_"),
        ("dom_dolla_miracle_maker_feat_clementine_douglas_", "fisher_bbyclose_blackberries_extended_mix"),
        ("calvin_harris_alesso_under_control_official_vide", "heroes_we_could_be"),
        ("heroes_we_could_be", "levels_original_version"),
        ("justin_bieber_beauty_and_a_beat_ft_nicki_minaj_o", "ariana_grande_break_free_feat_zedd_audio"),
        ("josh_baker_poppy_baskcomb_my_place", "fisher_bbyclose_blackberries_extended_mix"),
    ]

    examples: list[tuple[AudioTransitionTask, dict, str]] = []
    counts: Counter[str] = Counter()

    # 1. Add real friend-set / crate pairs (with 3 distractor candidates so model learns track selection too!)
    for a_id, b_id in friend_pairs_ids:
        if a_id not in by_id or b_id not in by_id:
            continue
        ca, cb = by_id[a_id], by_id[b_id]
        distractors = [c for c in crate_cards if c.track_id not in (a_id, b_id)]
        rng.shuffle(distractors)
        cands = [cb] + distractors[:3]
        rng.shuffle(cands)
        fam = _select_family_for_pair(ca, cb, counts, rng)
        plan = _build_plan_for_family(fam, ca, cb)
        other_fams = [f for f in MOVE_FAMILIES if f != fam]
        hist_len = len(examples) % 3
        recent = tuple(rng.sample(other_fams, hist_len)) if hist_len > 0 else ()
        task = AudioTransitionTask(
            task_id=f"friend_sft_{len(examples):03d}",
            deck_a=ca,
            candidates=cands,
            set_phase="peak",
            target_genres=("house", "electronic", "dance"),
            recent_moves=recent,
        )
        bd = score_creative_plan(task, json.dumps(plan), render_audio=False)
        if bd.schema_valid:
            examples.append((task, plan, fam))
            counts[fam] += 1

    # 2. Add balanced Jamendo house-pool pairs (strictly train split!) up to target_examples
    per_family_cap = max(18, target_examples // 5 + 4)
    attempts = 0
    while len(examples) < target_examples and attempts < target_examples * 12:
        attempts += 1
        ca = rng.choice(jam_cards)
        pool = [c for c in jam_cards if c.track_id != ca.track_id and abs(c.bpm - ca.bpm) / ca.bpm <= 0.08]
        if len(pool) < 2:
            continue
        cb = rng.choice(pool)
        fam = _select_family_for_pair(ca, cb, counts, rng)
        if counts[fam] >= per_family_cap:
            continue
        # Mix pair-mode (1 candidate) and crate-mode (4 candidates) 50/50 so model masters both!
        if rng.random() < 0.5 and len(pool) >= 4:
            distractors = [c for c in pool if c.track_id != cb.track_id]
            rng.shuffle(distractors)
            cands = [cb] + distractors[:3]
            rng.shuffle(cands)
        else:
            cands = [cb]
        plan = _build_plan_for_family(fam, ca, cb)
        other_fams = [f for f in MOVE_FAMILIES if f != fam]
        hist_len = len(examples) % 3
        recent = tuple(rng.sample(other_fams, hist_len)) if hist_len > 0 else ()
        task = AudioTransitionTask(
            task_id=f"jam_sft_{len(examples):03d}",
            deck_a=ca,
            candidates=cands,
            set_phase=rng.choice(["warmup", "peak", "closing"]),
            target_genres=("house", "electronic"),
            recent_moves=recent,
        )
        bd = score_creative_plan(task, json.dumps(plan), render_audio=False)
        if bd.schema_valid:
            examples.append((task, plan, fam))
            counts[fam] += 1

    rng.shuffle(examples)
    return examples


def run_v5_sft(
    out_dir: Path = Path("data/stage1/runs/base_dj_v5_1_sft"),
    save_name: str = "ai-dj-base-dj-v5-1-sft",
    clip_sec: float = 8.0,
    epochs: int = 2,
    batch_size: int = 8,
    lr: float = 8e-5,
    lora_rank: int = 32,
    target_examples: int = 96,
) -> dict:
    """Run Audio-Native Diverse DSL SFT on Tinker (Inkling-Small, 8.0s clips)."""
    import tinker

    out_dir.mkdir(parents=True, exist_ok=True)
    examples = build_v5_sft_dataset(target_examples=target_examples)
    fam_counts = Counter(fam for _, _, fam in examples)
    print(f"Built {len(examples)} audio-native SFT examples (clip_sec={clip_sec}s): {dict(fam_counts)}", flush=True)

    service_client = tinker.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=BASE_MODEL, rank=lora_rank
    ).result()
    tokenizer, renderer = load_tokenizer_and_renderer(BASE_MODEL, training_client=training_client)

    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    # Pre-build supervised Tinker Datum list (audio chunks + exact JSON target)
    datums = []
    t0 = time.time()
    for idx, (task, plan, _fam) in enumerate(examples):
        messages, _ = build_audio_native_messages(task, clip_sec=clip_sec, sr=16000)
        messages.append({"role": "assistant", "content": json.dumps(plan)})
        ex_datum = renderer.build_supervised_example(messages)
        if isinstance(ex_datum, tuple):
            model_in, weights = ex_datum
            datums.append(datum_from_model_input_weights(model_in, weights))
        else:
            datums.append(ex_datum)
        if (idx + 1) % 24 == 0:
            print(f"  prepared {idx+1}/{len(examples)} audio-native datums ({time.time()-t0:.1f}s)", flush=True)

    adam = tinker.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)
    step = 0
    losses: list[float] = []
    for ep in range(epochs):
        rng = random.Random(100 + ep)
        order = list(range(len(datums)))
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            batch = [datums[j] for j in order[start : start + batch_size]]
            if not batch:
                continue
            step += 1
            fwd = training_client.forward_backward(batch, loss_fn="cross_entropy").result()
            training_client.optim_step(adam).result()
            loss_val = float(fwd.metrics.get("loss:sum", 0.0)) / max(
                1.0, float(fwd.metrics.get("weights:sum", 1.0))
            )
            losses.append(loss_val)
            print(f"SFT ep={ep+1}/{epochs} step={step:02d} | loss={loss_val:.4f}", flush=True)

    state_res = training_client.save_state(name=f"{save_name}-state").result()
    samp_res = training_client.save_weights_for_sampler(name=save_name).result()
    summary = {
        "save_name": save_name,
        "state_checkpoint": state_res.path,
        "sampler_checkpoint": samp_res.path,
        "num_examples": len(examples),
        "family_counts": dict(fam_counts),
        "clip_sec": clip_sec,
        "initial_loss": round(losses[0], 4) if losses else None,
        "final_loss": round(losses[-1], 4) if losses else None,
    }
    (out_dir / "sft_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"SFT DONE: {summary}", flush=True)
    return summary


def run_v5_full() -> dict:
    """Run Stage A (Diverse DSL Audio-Native SFT) -> Stage B (Audio-Conditional GRPO)."""
    sft_summary = run_v5_sft()
    grpo_cfg = GRPOConfig(
        cards_jsonl=Path("data/stage1/house_pool/train_cards.jsonl"),
        out_dir=Path("data/stage1/runs/base_dj_v5_1_grpo"),
        base_model=BASE_MODEL,
        sft_state_checkpoint=sft_summary["state_checkpoint"],
        lora_rank=32,
        num_steps=10,
        prompts_per_step=3,
        group_size=4,
        crate_size=4,
        task_mode="mixed",
        audio_native=True,
        clip_sec=8.0,
        learning_rate=1.0e-5,
        temperature=0.85,
        max_tokens=640,
        render_sr=22050,
        render_workers=6,
        seed=251,
        save_name="ai-dj-base-dj-v5-1",
        min_local_stability=0.70,
    )
    grpo_summary = run_tinker_grpo(grpo_cfg)
    return {"sft": sft_summary, "grpo": grpo_summary}


if __name__ == "__main__":
    run_v5_full()
