import os, time, json,  sys, tempfile
import stt_emphasis_combined as sttmod  
import traceback
from pathlib import Path

CHUNK_WAV   = "live_chunk.wav"     # mic_capture가 쓰는 조각
INPUT_JSON  = "stt_emphasis.json"  # stt_emphasis_combined.py 가 매번 생성
OUT_JSON    = "overlay.json"    # 오버레이가 구독할 누적본(새 파일!)
POLL_SEC = 0.25

acc_words = []
acc_offset = 0.0

def atomic_write_json(path, obj):
    txt = json.dumps(obj, ensure_ascii=False)
    dirn = os.path.dirname(path) or "."
    with tempfile.NamedTemporaryFile("w", delete=False, dir=dirn, encoding="utf-8") as tmp:
        tmp.write(txt)
        tmp_path = tmp.name
    os.replace(tmp_path, path)  # 원자 교체

def run_once():
    global acc_words, acc_offset
    t_worker_start = time.time()

    if not os.path.exists(CHUNK_WAV):
        return False

    # [Worker Step 1] STT + Emphasis 처리
    t_process_start = time.time()
    sttmod.process_once(str(CHUNK_WAV), str(INPUT_JSON))
    t_process_end = time.time()
    process_time = (t_process_end - t_process_start) * 1000  # ms



    # [Worker Step 2] JSON 읽기 및 누적
    t_accumulate_start = time.time()

    # STT 단건 결과 읽기
    if not os.path.exists(INPUT_JSON):
        print("[worker] INPUT_JSON not found")
        return False

    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    words = data.get("words", [])
    if not words:
        # 그래도 하트비트로 변경 신호 보냄
        atomic_write_json(OUT_JSON, {"words": acc_words,
                                     "threshold": data.get("threshold", 0.55),
                                     "ts": time.time()})
        t_worker_end = time.time()
        worker_total = (t_worker_end - t_worker_start) * 1000
        print(f"→ 이번 조각: 인식 단어 0개 | Worker overhead: {worker_total - process_time:.1f}ms")
        return True

    chunk_dur = max((float(w.get("end", 0.0)) for w in words), default=0.0)
    for w in words:
        acc_words.append({
            "word": w.get("word",""),
            "start": acc_offset + float(w.get("start", 0.0)),
            "end":   acc_offset + float(w.get("end",   0.0)),
            "emphasis": float(w.get("emphasis", 0.0)),
        })
    acc_offset += chunk_dur

    t_accumulate_end = time.time()
    accumulate_time = (t_accumulate_end - t_accumulate_start) * 1000  # ms

    # [Worker Step 3] JSON 저장
    t_save_start = time.time()
    atomic_write_json(OUT_JSON, {"words": acc_words,
                                 "threshold": data.get("threshold", 0.55),
                                 "ts": time.time()})
    t_save_end = time.time()
    save_time = (t_save_end - t_save_start) * 1000  # ms

    t_worker_end = time.time()
    worker_total = (t_worker_end - t_worker_start) * 1000  # ms

    print(f"→ 이번 조각: 인식 단어 {len(words)}개, chunk≈{chunk_dur:.2f}s, 누적={len(acc_words)}")
    print(f"   [Worker Overhead] Accumulate: {accumulate_time:.1f}ms | Save: {save_time:.1f}ms | Total: {worker_total - process_time:.1f}ms")
    return True

def main():
    print(f"🧠 STT+Emphasis worker watching: {CHUNK_WAV}")
    last_mtime = None
    while True:
        if os.path.exists(CHUNK_WAV):
            m = os.path.getmtime(CHUNK_WAV)
            if m != last_mtime:
                try:
                    if run_once():
                        last_mtime = m
                except Exception as e:
                    print("[worker] error:", e)
                    traceback.print_exc()
                    time.sleep(POLL_SEC)
                    
                    
                finally:
                    last_mtime = m
        time.sleep(0.1)

if __name__ == "__main__":
    main()
