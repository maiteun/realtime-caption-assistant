# Real-time Lecture Subtitle & Emphasis Overlay

강의 중 실시간 음성을 자막으로 표시하고, 중요한 단어를 강조하는 오버레이 시스템입니다.

## 🎯 주요 기능

- **실시간 음성 인식 (STT)**: `faster-whisper` 기반 고속 음성-텍스트 변환
- **문장 강조도 분석**: 음정, 음속, 음량 등을 분석하여 중요한 부분 자동 감지
- **실시간 오버레이**: 웹 기반 오버레이로 화면에 자막 표시
- **LLM 요약**: OpenAI API를 활용한 강의 내용 자동 요약 (선택 사항)

## 📁 프로젝트 구조

```
.
├── mic_capture.py              # 마이크 음성 수집 & 전처리
├── realtime_worker.py          # 실시간 STT 및 강조도 분석 워커
├── overlay_server.py           # 웹 오버레이 서버 (Flask)
├── stt_emphasis_combined.py    # STT와 강조도 통합 처리
├── preprocess.py               # 음성 신호 전처리
├── feature_model.py            # 강조도 특징 추출
├── speaker_profile.py          # 화자 프로필 관리
├── summary_manager.py          # 요약 관리
├── llm_summary.py              # LLM 요약 기능
├── requirements.txt            # Python 의존성
└── static/
    ├── index.html              # 오버레이 HTML
    ├── overlay.js              # 오버레이 JavaScript
    └── style.css               # 오버레이 스타일
```

## 🚀 시작하기

### 1. 환경 설정

```bash
# 가상 환경 생성
python3 -m venv venv_new
source venv_new/bin/activate  # macOS/Linux
# or
# venv_new\Scripts\activate  # Windows

# 의존성 설치
pip install -r requirements.txt

# 추가 의존성 (필요시)
pip install sounddevice flask flask-cors
```

### 2. 서버 실행

**터미널 1: 오버레이 서버 (Flask)**
```bash
source venv_new/bin/activate
python3 overlay_server.py
```
웹 브라우저에서 `http://localhost:5000` 접속

**터미널 2: 실시간 처리 워커**
```bash
source venv_new/bin/activate
python3 realtime_worker.py
```

**터미널 3 (선택): 마이크 수집**
```bash
source venv_new/bin/activate
python3 mic_capture.py
```

## 🔧 주요 파일 설명

### `mic_capture.py`
- 마이크 또는 시스템 오디오 수집
- 음성 신호 전처리 및 청킹

### `realtime_worker.py`
- `faster-whisper`를 이용한 실시간 STT
- 화자 프로필 기반 음성 정규화
- 강조도 지표 실시간 계산

### `overlay_server.py` (Flask)
- REST API: `/api/status` - 현재 상태 조회
- SSE: `/stream` - 실시간 스트림 (선택)
- 정적 파일: `/static/` - HTML/JS/CSS 서빙
- JSON 폴링: `/overlay.json` - 상태 파일 폴링

### `preprocess.py`
- 음성 신호 전처리 (정규화, 필터링)
- 노이즈 제거
- 특징 추출

### `feature_model.py`
- 강조도 관련 특징 추출
- 음정, 음속, 음량 분석

### `stt_emphasis_combined.py`
- STT 결과와 강조도 분석 통합
- 단어 수준의 강조도 점수 계산

## 📊 강조도 시스템

강조도는 3단계로 분류됩니다:

| 레벨 | CSS 클래스 | 특징 |
|-----|----------|------|
| **High** | `.high` | 빨간색, 밑줄, 굵음 (점수 ≥ 0.92) |
| **Mid** | `.mid` | 파란색, 굵음 (0.70 ≤ 점수 < 0.92) |
| **Low** | `.low` | 주황색 (0.50 ≤ 점수 < 0.70) |
| **None** | `.none` | 회색 (점수 < 0.50) |

## 🔐 보안 주의

민감한 파일들은 `.gitignore`에 포함되어 있습니다:
- Google Cloud 인증 파일 (`*-dazzling-ego-*.json` 등)
- 환경 변수 파일 (`.env`)
- 상태 파일 (`speaker_profile_state.json` 등)

## 📦 의존성

주요 라이브러리:

```
torch==2.1.2           # 딥러닝 프레임워크
librosa==0.10.2.post1  # 음성 처리
numpy==1.26.4          # 수치 계산
scipy==1.11.4          # 신호 처리
faster-whisper==1.0.3  # 음성 인식 (빠름)
ctranslate2==4.5.0     # 추론 최적화
openai==1.59.7         # LLM 요약 (선택)
flask==2.x             # 웹 서버
```

## 🛠️ 커스터마이징

### 강조도 임계값 조정

`overlay_server.py`에서:
```python
LOW_THRESHOLD = 0.70    # 낮은 강조도 임계값
HIGH_THRESHOLD = 0.92   # 높은 강조도 임계값
```

### 오버레이 UI 수정

`static/` 폴더의 파일 수정:
- `index.html` - HTML 구조
- `overlay.js` - 동적 기능
- `style.css` - 스타일 및 반응형

## 📝 라이선스

이 프로젝트는 MIT 라이선스를 따릅니다.

## 👥 기여

이슈 및 풀 리퀘스트를 환영합니다!

## 📧 문의

문제가 발생하면 이슈를 등록해주세요.
