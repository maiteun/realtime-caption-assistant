# overlay_server.py
# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

from flask import Flask, Response, send_from_directory, jsonify, abort

from summary_manager import SummaryManager
from llm_summary import LLMSummarizer, LLMUnavailableError

try:
    from transformers import pipeline as hf_pipeline
except ImportError:  # optional dependency
    hf_pipeline = None

_HF_PIPE_CACHE = {}

# -----------------------------
# 경로 고정 (절대경로)
# -----------------------------
BASE_DIR   = Path(__file__).parent.resolve()
STATIC_DIR = BASE_DIR / "static"
JSON_PATH  = BASE_DIR / "overlay.json"

# -----------------------------
# Flask 앱
# -----------------------------
app = Flask(__name__, static_url_path="", static_folder=str(STATIC_DIR))
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0


def _format_emphasis(entries):
    lines = []
    for idx, entry in enumerate(entries, 1):
        start = entry.get("start", 0.0)
        end = entry.get("end", 0.0)
        max_e = entry.get("max_emphasis", 0.0)
        avg_e = entry.get("avg_emphasis", 0.0)
        density = entry.get("density_weight", 0.0)
        text = entry.get("text", "")
        lines.append(
            f"[{idx:02d}] {start:7.2f}–{end:7.2f}s | max={max_e:.2f} avg={avg_e:.2f} dens={density:.2f} :: {text}"
        )
    return "\n".join(lines) or "(세션 동안 강조 문장이 없습니다.)"


def _format_text_list(title, items):
    if not items:
        return f"{title}\n  (데이터 없음)"
    lines = [title]
    for idx, item in enumerate(items, 1):
        lines.append(f"  {idx}. {item}")
    return "\n".join(lines)


def _render_session_summary(bundle, session_start, session_end, label):
    duration = session_end - session_start
    emphasis = _format_emphasis(bundle["emphasis"])
    general = _format_text_list("일반 요약", bundle["general"])
    hybrid = _format_text_list("하이브리드 요약", bundle["hybrid"])
    lines = [
        f"=== 세션 요약 ({label}) ===",
        f"시작: {datetime.fromtimestamp(session_start).strftime('%Y-%m-%d %H:%M:%S')}",
        f"종료: {datetime.fromtimestamp(session_end).strftime('%Y-%m-%d %H:%M:%S')} (총 {duration:.1f}s)",
        f"문장 수: {bundle.get('sentence_count', 0)}",
        "",
        ">>> 강조 기반 요약",
        emphasis,
        "",
        ">>> 일반 요약",
        general,
        "",
        ">>> 하이브리드 요약",
        hybrid,
    ]
    return "\n".join(lines).strip()


def _write_summary_report(text, output_dir: Path, explicit_path: Optional[str] = None) -> Path:
    output_path: Path
    if explicit_path:
        output_path = Path(explicit_path).expanduser()
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_dir / f"session_summary_{stamp}.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    return output_path


def _get_hf_pipeline(model_name: str, device: int):
    key = (model_name, device)
    if key in _HF_PIPE_CACHE:
        return _HF_PIPE_CACHE[key]
    if hf_pipeline is None:
        raise RuntimeError("transformers 패키지가 설치되어 있지 않습니다. `pip install transformers sentencepiece` 필요.")
    pipe = hf_pipeline("summarization", model=model_name, device=device)
    _HF_PIPE_CACHE[key] = pipe
    return pipe


def _generate_session_summary(args, session_start: float, session_end: float, start_sentence_idx: int) -> None:
    mgr = SummaryManager(
        state_path=args.summary_state,
        emphasis_threshold=args.summary_threshold,
        density_window_sec=args.summary_density_window,
    )
    sentences = mgr.get_sentences()
    start_sentence_idx = max(0, min(start_sentence_idx, len(sentences)))
    sentences = sentences[start_sentence_idx:]
    if not sentences:
        print("[session] 새로 추가된 문장이 없어 요약을 건너뜁니다.")
        return

    bundle = mgr.build_bundle(limit=args.summary_limit, sentences=sentences)
    label = args.summary_label or f"session@{datetime.fromtimestamp(session_start).strftime('%Y%m%d_%H%M%S')}"
    report = _render_session_summary(bundle, session_start, session_end, label)

    if args.summary_hf_model:
        if hf_pipeline is None:
            report += "\n\n[HF 요약 실패] transformers 패키지가 설치되어 있지 않습니다."
        else:
            if args.summary_hf_source == "full":
                hf_text = bundle.get("full_text", "")
            else:
                raw_list = bundle.get("emphasis_texts_raw") or []
                hf_text = "\n".join(t for t in raw_list if t)
            if not hf_text.strip():
                report += f"\n\n[HF 요약 건너뜀] 입력 텍스트가 비어 있습니다. (source={args.summary_hf_source})"
            else:
                try:
                    hf_pipe = _get_hf_pipeline(args.summary_hf_model, args.summary_hf_device)
                    hf_kwargs = {
                        "max_length": args.summary_hf_max_length,
                        "min_length": args.summary_hf_min_length,
                        "do_sample": False,
                    }
                    hf_res = hf_pipe(hf_text, **hf_kwargs)
                    hf_text_out = hf_res[0]["summary_text"] if hf_res else "(요약 실패)"
                    report += f"\n\n>>> HF 요약 ({args.summary_hf_model}, source={args.summary_hf_source})\n{hf_text_out}"
                except Exception as e:
                    report += f"\n\n[HF 요약 실패] {e}"

    if args.summary_llm_mode:
        try:
            summarizer = LLMSummarizer(
                model=args.summary_llm_model,
                base_url=args.summary_llm_base_url,
                temperature=args.summary_llm_temperature,
            )
            llm_out = summarizer.summarize(
                full_text=bundle.get("full_text", ""),
                emphasis_sentences=bundle.get("emphasis_texts_raw") or bundle.get("emphasis_texts", []),
                mode=args.summary_llm_mode,
                limit=args.summary_limit,
            )
            report += f"\n\n>>> LLM 요약 ({args.summary_llm_mode})\n{llm_out}"
        except LLMUnavailableError as e:
            report += f"\n\n[LLM 요약 실패] {e}"

    output_dir = Path(args.summary_output_dir or (BASE_DIR / "logs" / "session_summaries"))
    path = _write_summary_report(report, output_dir, args.summary_output)
    print(f"[session] 요약 저장 완료: {path}")
    print(report)


# 모든 응답에 캐시 금지 헤더 부착
@app.after_request
def _no_cache(resp):
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    resp.headers["Pragma"]        = "no-cache"
    resp.headers["Expires"]       = "0"
    # OBS/프록시 버퍼링 방지(가능한 경우)
    resp.headers["X-Accel-Buffering"] = "no"
    return resp

# -----------------------------
# 라우팅
# -----------------------------
@app.route("/")
def index():
    """
    메인 페이지: static/index.html
    - 캐시 무효화를 위해 cache_timeout=0
    """
    if not (STATIC_DIR / "index.html").exists():
        abort(404, "static/index.html not found")
    return send_from_directory(str(STATIC_DIR), "index.html")

@app.route("/overlay.json")
def overlay_json():
    """
    overlay.json 직접 제공 (캐시 금지)
    OBS 브라우저 소스가 fetch 폴링으로도 최신을 받도록 보장
    """
    if not JSON_PATH.exists():
        return jsonify(words=[], threshold=0.5)
    try:
        data = JSON_PATH.read_bytes()
    except Exception as e:
        abort(500, f"read error: {e}")
    return Response(data, mimetype="application/json; charset=utf-8")

@app.route("/stream")
def stream():
    """
    SSE 스트림: overlay.json이 바뀔 때만 전송
    - 150ms 간격으로 파일 mtime 체크
    - 내용이 달라졌을 때만 data: <json>\n\n 푸시
    """
    def event_stream() -> Iterator[bytes]:
        last_mtime: float = -1.0
        last_payload: Optional[bytes] = None
        while True:
            try:
                if JSON_PATH.exists():
                    mtime = JSON_PATH.stat().st_mtime
                    if mtime != last_mtime:
                        last_mtime = mtime
                        payload = JSON_PATH.read_bytes()
                        if payload and payload != last_payload:
                            last_payload = payload
                            yield b"data: " + payload + b"\n\n"
                time.sleep(0.15)
            except GeneratorExit:
                # 클라이언트가 연결 종료
                break
            except Exception as e:
                # 에러를 이벤트로 알리고 루프 유지
                msg = f"event: error\ndata: {str(e)}\n\n".encode("utf-8")
                try:
                    yield msg
                except Exception:
                    break
                time.sleep(0.5)

    headers = {
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    return Response(event_stream(), headers=headers)

@app.route("/health")
def health():
    """
    간단 상태 확인:
    - overlay.json 존재/크기/최종수정시각
    """
    exists = JSON_PATH.exists()
    size   = JSON_PATH.stat().st_size if exists else 0
    mtime  = JSON_PATH.stat().st_mtime if exists else 0
    return jsonify(
        ok=exists,
        path=str(JSON_PATH),
        size=size,
        mtime=mtime
    )

# 정적 파일(이미지/JS/CSS)도 캐시 없이 제공되도록 static_url_path=""로 구성되어 있음.
# 필요 시 /static/xxx 경로도 동일하게 동작.

def parse_args():
    parser = argparse.ArgumentParser(description="Overlay server + 세션 요약")
    parser.add_argument("--host", default="127.0.0.1", help="서버 바인딩 호스트 (기본 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="서버 포트")
    parser.add_argument("--session-summary", action="store_true",
                        help="종료 시 세션 요약(로컬/LLM)을 생성")
    parser.add_argument("--summary-state", default=os.getenv("SUMMARY_STATE_PATH", "summary_state.json"),
                        help="SummaryManager 상태 파일 경로")
    parser.add_argument("--summary-threshold", type=float, default=0.8,
                        help="강조 문장 기준 max emphasis")
    parser.add_argument("--summary-density-window", type=float,
                        default=float(os.getenv("SUMMARY_DENSITY_WINDOW_SEC", "12.0")),
                        help="밀도 계산에 사용할 창 (초)")
    parser.add_argument("--summary-limit", type=int, default=5,
                        help="요약에서 보여줄 문장/항목 수")
    parser.add_argument("--summary-output-dir", default=str(BASE_DIR / "logs" / "session_summaries"),
                        help="요약 파일 저장 폴더")
    parser.add_argument("--summary-output", default=None,
                        help="파일 경로를 지정하면 그 위치에 바로 저장")
    parser.add_argument("--summary-label", default=None,
                        help="보고서 제목에 붙일 라벨")
    parser.add_argument("--summary-llm-mode", choices=["general", "emphasis", "hybrid", "combined"],
                        help="지정하면 LLM 요약도 함께 생성")
    parser.add_argument("--summary-llm-model", default=None,
                        help="LLM 요약에 사용할 모델명")
    parser.add_argument("--summary-llm-base-url", default=None,
                        help="OpenAI 호환 서버 base URL")
    parser.add_argument("--summary-llm-temperature", type=float, default=0.2,
                        help="LLM 요약 temperature")
    parser.add_argument("--summary-hf-model", default=None,
                        help="Hugging Face 요약 모델명 (예: facebook/bart-large-cnn)")
    parser.add_argument("--summary-hf-device", type=int, default=-1,
                        help="HF pipeline 장치 (-1=CPU, 0=GPU0 …)")
    parser.add_argument("--summary-hf-source", choices=["full", "emphasis"], default="full",
                        help="HF 요약 입력으로 전체/강조 중 선택")
    parser.add_argument("--summary-hf-max-length", type=int, default=220,
                        help="HF 요약 max_length")
    parser.add_argument("--summary-hf-min-length", type=int, default=60,
                        help="HF 요약 min_length")
    return parser.parse_args()


def main():
    args = parse_args()
    session_start_ts = time.time()
    baseline_sentence_idx = 0
    if args.session_summary:
        baseline_mgr = SummaryManager(
            state_path=args.summary_state,
            emphasis_threshold=args.summary_threshold,
            density_window_sec=args.summary_density_window,
        )
        baseline_sentence_idx = len(baseline_mgr.get_sentences())
        print(f"[session] 요약 기준 문장 시작 인덱스: {baseline_sentence_idx}")

    try:
        # Windows/OBS 호환: 리로더 끄고 스레드 모드
        app.run(host=args.host, port=args.port, debug=False, use_reloader=False, threaded=True)
    except KeyboardInterrupt:
        print("\n[server] Ctrl+C 감지 → 서버 종료 중…")
    finally:
        if args.session_summary:
            session_end_ts = time.time()
            _generate_session_summary(args, session_start_ts, session_end_ts, baseline_sentence_idx)


if __name__ == "__main__":
    main()
