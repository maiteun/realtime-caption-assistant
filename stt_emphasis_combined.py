# stt_emphasis_combined.py (상단 일부만 발췌)
import os, json, random, math, re, argparse, time
from pathlib import Path
from typing import List
import numpy as np
import torch
import whisper

from speaker_profile import SpeakerProfile

# ... (생략)

# =======================
# 기본 설정
# =======================
_env_audio = os.getenv("AUDIO_PATH")
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--audio_path", default=_env_audio or "my_audio2_16k.wav")
args, _ = parser.parse_known_args()
AUDIO_PATH = args.audio_path

LANGUAGE   = os.getenv("WHISPER_LANG", "auto")
WHISPER_SZ = os.getenv("WHISPER_MODEL", "small.en")
SR         = 16000
THRESHOLD  = 0.55

WHISPER_DEVICE = os.getenv("WHISPER_DEVICE")
if not WHISPER_DEVICE:
    WHISPER_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Whisper 모델은 전역에서 한 번만 로드(모델/디바이스는 환경변수로 조정 가능)
WHISPER = whisper.load_model(WHISPER_SZ, device=WHISPER_DEVICE)

# (중략: 가중치/상수/유틸 등은 그대로)

OUT_PATH = "stt_emphasis.json"
PROFILE_PATH = Path(__file__).parent / "speaker_profile_state.json"
SPEAKER_PROFILE = SpeakerProfile(persist_path=PROFILE_PATH)

# =======================
# “한 번 처리” 함수로 분리
# =======================
def process_once(audio_path: str, out_path: str = OUT_PATH):
    # === 타이밍 측정 시작 ===
    t_total_start = time.time()

    # 지연 import (경로/스코프 이슈 방지)
    from preprocess import preprocess_audio
    from feature_model import FeatureExtractor
    from outlier import AdaptiveOutlier

    # 오디오 파일 1개를 받아서 STT+강조 계산 후 out_path(JSON)로 저장
    pre_path = str(Path(audio_path).with_suffix("")) + "_pre.wav"

    # [1] 전처리
    t_preprocess_start = time.time()
    preprocess_audio(audio_path, pre_path)
    t_preprocess_end = time.time()
    preprocess_time = (t_preprocess_end - t_preprocess_start) * 1000  # ms

    # Whisper 전역 모델 재사용
    stt_model = WHISPER
    transcription_kwargs = {
        "language": None if LANGUAGE.lower() == "auto" else LANGUAGE,
        "word_timestamps": True,
        "verbose": False,
        "temperature": float(os.getenv("WHISPER_TEMPERATURE", "0.0")),
    }

    # [2] STT (Whisper 추론)
    t_stt_start = time.time()
    result = stt_model.transcribe(pre_path, **transcription_kwargs)
    t_stt_end = time.time()
    stt_time = (t_stt_end - t_stt_start) * 1000  # ms

    # 특성/이상치 초기화
    extractor  = FeatureExtractor(sample_rate=SR)
    outlier    = AdaptiveOutlier(beta=0.05)

    # 이하 네 코드 그대로 진행 ...
    audio = whisper.load_audio(pre_path)
    # (words_raw 생성 → zscore → 결합 → 스무딩 → 저장)

    # [3] 강조 계산 시작
    t_emphasis_start = time.time()




    words_raw = []
    segments = result.get("segments", [])
    for seg in segments:
        for w in seg.get("words", []):
            s, e = float(w["start"]), float(w["end"])
            if e <= s:
                continue
            xs, xe = int(s * SR), int(e * SR)
            chunk = audio[xs:xe]
            feats, rms_chunk, f0 = extractor.extract(chunk)
            z = outlier.update(rms_chunk + 0.001 * (f0 if np.isfinite(f0) else 0.0))
            p_out = 1 / (1 + np.exp(-z))
            duration = e - s
            base_emph = float(p_out * math.log1p(duration))
            speaker_score = SPEAKER_PROFILE.score(rms_chunk, f0, duration, base_emph)
            combined_emph = float(0.65 * base_emph + 0.35 * speaker_score)
            words_raw.append({
                "word": w["word"], "start": s, "end": e,
                "rms": float(rms_chunk),
                "f0": float(f0 if np.isfinite(f0) else 0.0),
                "dur": float(duration),
                "p_out": float(p_out),
                "speaker_score": float(speaker_score),
                "emphasis": combined_emph
            })
            SPEAKER_PROFILE.update(rms_chunk, f0, duration, base_emph, combined_emph)

    t_emphasis_end = time.time()
    emphasis_time = (t_emphasis_end - t_emphasis_start) * 1000  # ms

    if not words_raw:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"words": [], "segments": [], "threshold": THRESHOLD}, f, ensure_ascii=False, indent=2)
        t_total_end = time.time()
        total_time = (t_total_end - t_total_start) * 1000
        print(f"[TIMING] No words | Preprocess: {preprocess_time:.1f}ms | STT: {stt_time:.1f}ms | Emphasis: {emphasis_time:.1f}ms | TOTAL: {total_time:.1f}ms")
        return out_path

    # (중략) —— 네가 작성한 zscore/결합/스무딩/세그먼트 평균 부분 그대로 복붙
    # 마지막 저장만 out_path 사용:
    t_postprocess_start = time.time()
    words_out = [{
        "word": w["word"],
        "start": float(w["start"]),
        "end": float(w["end"]),
        "emphasis": round(float(w["emphasis"]), 3),
        "speaker_score": round(float(w.get("speaker_score", 0.0)), 3),
        "base_score": round(float(w.get("p_out", 0.0)), 3),
    } for w in words_raw]

    adaptive_thr = SPEAKER_PROFILE.adaptive_threshold(THRESHOLD)
    seg_out = []  # (너의 seg_out 계산 결과)

    # [4] JSON 저장
    t_save_start = time.time()
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"words": words_out, "segments": seg_out, "threshold": adaptive_thr},
                  f, ensure_ascii=False, indent=2)
    t_save_end = time.time()
    save_time = (t_save_end - t_save_start) * 1000  # ms

    t_total_end = time.time()
    total_time = (t_total_end - t_total_start) * 1000  # ms

    # === 타이밍 결과 출력 ===
    print(f"\n{'='*80}")
    print(f"[PERFORMANCE TIMING] Audio: {audio_path}")
    print(f"{'='*80}")
    print(f"  [1] Preprocess (librosa):     {preprocess_time:8.1f} ms  ({preprocess_time/total_time*100:5.1f}%)")
    print(f"  [2] STT (Whisper):            {stt_time:8.1f} ms  ({stt_time/total_time*100:5.1f}%) ⚠️")
    print(f"  [3] Emphasis Calculation:     {emphasis_time:8.1f} ms  ({emphasis_time/total_time*100:5.1f}%)")
    print(f"  [4] JSON Save:                {save_time:8.1f} ms  ({save_time/total_time*100:5.1f}%)")
    print(f"  {'─'*76}")
    print(f"  TOTAL:                        {total_time:8.1f} ms")
    print(f"  Words recognized:             {len(words_raw)}")
    print(f"  Device:                       {WHISPER_DEVICE}")
    print(f"  Model:                        {WHISPER_SZ}")
    print(f"{'='*80}\n")

    return out_path

# =======================
# CLI 실행 진입점
# =======================
def main():
    process_once(AUDIO_PATH, OUT_PATH)

if __name__ == "__main__":
    main()
