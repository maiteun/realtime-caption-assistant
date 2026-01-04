# mic_capture.py
# -*- coding: utf-8 -*-
import argparse, time, queue, sys
from pathlib import Path
import numpy as np
import sounddevice as sd
import soundfile as sf

SR = 16000
CH = 1
ROLLING_SEC = 2.5             # 마지막 2.5초 유지
WRITE_INTERVAL = 0.10         # 100ms마다 디스크 반영




def list_devices():
    print("=== Devices ===")
    print(sd.query_devices())

# ... 위쪽 동일 (import, 상수, list_devices 등)

def run_stream(device_idx=None, block_ms=40, out_path: Path=None):
    q = queue.Queue(maxsize=50)
    ring = np.zeros((0,), dtype=np.float32)
    last_write = 0.0
    out_path = out_path or (Path(__file__).parent.resolve() / "live_chunk.wav")

    print(f"[mic] SR={SR}, CH={CH}, device={device_idx if device_idx is not None else 'default'}")
    print(f"[mic] rolling={ROLLING_SEC}s, block_ms={block_ms}, out={out_path}")

    def cb(indata, frames, time_info, status):
        if status:
            print(f"[mic] status: {status}", file=sys.stderr, flush=True)
        if indata.dtype != np.float32:
            data = (indata.astype(np.float32) / np.iinfo(indata.dtype).max)[:, 0]
        else:
            data = indata[:, 0].copy()
        try:
            q.put_nowait(data)
        except queue.Full:
            pass

    blocksize = int(SR * (block_ms / 1000.0))

    with sd.InputStream(samplerate=SR, channels=CH, dtype="int16",
                        device=device_idx, blocksize=blocksize, callback=cb):
        while True:
            try:
                data = q.get(timeout=0.5)
                ring = np.concatenate([ring, data])
                max_len = int(ROLLING_SEC * SR)
                if len(ring) > max_len:
                    ring = ring[-max_len:]

                now = time.time()
                if now - last_write >= WRITE_INTERVAL and len(ring) > 0:
                    # ★ 여기만 변경 (바로 덮어쓰기)
                    t_write_start = time.time()
                    sf.write(str(out_path), ring.astype(np.float32, copy=False), SR,
                             format='WAV', subtype='PCM_16')
                    t_write_end = time.time()
                    write_time = (t_write_end - t_write_start) * 1000  # ms
                    last_write = now
                    st = out_path.stat()
                    print(f"[mic] wrote {len(ring)/SR:.2f}s len={st.st_size} at={time.strftime('%H:%M:%S')} (write: {write_time:.1f}ms)",
                          flush=True)
            except queue.Empty:
                pass

def run_file(path: Path, out_path: Path=None):
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SR:
        print(f"[warn] SR mismatch ({sr}!={SR}) → 데모용, 리샘플 생략", file=sys.stderr)
    out_path = out_path or (Path(__file__).parent.resolve() / "live_chunk.wav")
    ring = np.zeros((0,), dtype=np.float32)
    hop = int(SR * 0.08)
    i = 0
    while i < len(data):
        chunk = data[i:i+hop, 0]
        i += hop
        ring = np.concatenate([ring, chunk])
        max_len = int(ROLLING_SEC * SR)
        if len(ring) > max_len:
            ring = ring[-max_len:]
        # ★ 여기만 변경 (바로 덮어쓰기)
        sf.write(str(out_path), ring.astype(np.float32, copy=False), SR,
                 format='WAV', subtype='PCM_16')
        print(f"[file] wrote {len(ring)/SR:.2f}s at {time.strftime('%H:%M:%S')}")
        time.sleep(0.08)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device_idx", type=int, default=None)
    ap.add_argument("--block_ms", type=int, default=40)
    ap.add_argument("--audio_path", default=None, help="디버그용 파일 재생")
    ap.add_argument("--list_devices", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.list_devices:
        list_devices(); sys.exit(0)

    OUT_PATH = Path(args.out) if args.out else (Path(__file__).parent.resolve() / "live_chunk.wav")

    if args.audio_path:
        run_file(Path(args.audio_path), OUT_PATH)
    else:
        run_stream(args.device_idx, args.block_ms, OUT_PATH)
