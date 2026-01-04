import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
    "your", "yours", "yourself", "yourselves", "he", "him", "his", "himself",
    "she", "her", "hers", "herself", "it", "its", "itself", "they", "them",
    "their", "theirs", "themselves", "what", "which", "who", "whom", "this",
    "that", "these", "those", "am", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "having", "do", "does", "did", "doing",
    "a", "an", "the", "and", "but", "if", "or", "because", "as", "until",
    "while", "of", "at", "by", "for", "with", "about", "against", "between",
    "into", "through", "during", "before", "after", "above", "below", "to",
    "from", "up", "down", "in", "out", "on", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where", "why", "how",
    "all", "any", "both", "each", "few", "more", "most", "other", "some",
    "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too",
    "very", "s", "t", "can", "will", "just", "don", "should", "now"
}

MIN_SENTENCE_CHARS = 12
MIN_ALPHA_RATIO = 0.35
MIN_TOKEN_COUNT = 2
MAX_UNIQUE_RATIO_THRESHOLD = 0.3
REPEAT_CHAR_PATTERN = re.compile(r"(.)\1{3,}")


def _default_state() -> Dict:
    return {
        "sentences": [],
        "full_text": "",
        "last_word_count": 0,
        "pending_words": [],
        "last_updated": 0.0,
    }


_TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣]+" )


@dataclass
class SummarySentence:
    text: str
    start: float
    end: float
    avg_emphasis: float
    max_emphasis: float
    density_weight: float = 0.0
    combined_score: float = 0.0


class SummaryManager:
    """
    Collects STT 단어 배열을 이어 붙여 문장 단위로 저장하고,
    강조 기반/일반/하이브리드 요약을 계산해 준다.
    """

    def __init__(self, state_path: str = "summary_state.json",
                 emphasis_threshold: float = 0.8,
                 density_window_sec: float = 12.0):
        self.state_path = Path(state_path)
        self.emphasis_threshold = emphasis_threshold
        self.density_window_sec = max(1.0, float(density_window_sec))
        self.state: Dict = _default_state()
        self._load()
        self._apply_density_weights()

    # --------------------- Persistence ---------------------
    def _load(self) -> None:
        if self.state_path.exists():
            try:
                self.state = json.loads(self.state_path.read_text("utf-8"))
            except Exception:
                self.state = _default_state()
        else:
            self.state = _default_state()

    def _save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    # --------------------- Update ---------------------
    def update_from_words(self, words: List[Dict]) -> None:
        """새로운 단어까지 반영해 문장 캐시와 전체 텍스트를 갱신한다."""
        if not isinstance(words, list):
            return
        last_count = int(self.state.get("last_word_count", 0))
        if last_count >= len(words):
            return

        pending = list(self.state.get("pending_words") or [])
        new_words = words[last_count:]
        sentences_added = 0

        for w in new_words:
            pending.append(w)
            if self._ends_sentence(w.get("word", "")):
                sent = self._finalize_sentence(pending)
                if sent:
                    if self.state.get("sentences") and self.state["sentences"][-1].get("text") == sent.text:
                        # 직전 문장과 동일하면 중복 저장 방지
                        pass
                    else:
                        self.state.setdefault("sentences", []).append(sent.__dict__)
                        sentences_added += 1
                pending = []

        self.state["pending_words"] = pending
        self.state["last_word_count"] = len(words)
        if sentences_added:
            self._apply_density_weights()
            text_chunks = [s.get("text", "") for s in self.state["sentences"][-sentences_added:]]
            joined = " ".join(t for t in text_chunks if t)
            if joined:
                full_text = self.state.get("full_text", "")
                self.state["full_text"] = (full_text + " " + joined).strip()
        if new_words:
            self.state["last_updated"] = time.time()
            self._save()

    def _ends_sentence(self, token: str) -> bool:
        token = (token or "").strip()
        return bool(token) and token[-1] in ".?!。？！"

    def _finalize_sentence(self, words: List[Dict]) -> Optional[SummarySentence]:
        filtered = [w for w in words if (w.get("word") or "").strip()]
        if not filtered:
            return None
        raw_text = " ".join(str(w.get("word", "")).strip() for w in filtered).strip()
        text = self._clean_sentence(raw_text)
        if not text or not self._is_valid_sentence(text):
            return None
        start = float(filtered[0].get("start", 0.0))
        end = float(filtered[-1].get("end", start))
        emphasis_values = [float(w.get("emphasis", 0.0)) for w in filtered]
        avg_emph = sum(emphasis_values) / max(1, len(emphasis_values))
        max_emph = max(emphasis_values)
        return SummarySentence(text=text, start=start, end=end,
                               avg_emphasis=avg_emph, max_emphasis=max_emph,
                               density_weight=0.0, combined_score=0.0)

    # --------------------- Summaries ---------------------
    def emphasis_summary(self, limit: int = 5, sentences: Optional[List[Dict]] = None) -> List[Dict]:
        sentences = sentences if sentences is not None else self.state.get("sentences", [])
        highlights = [
            s for s in sentences
            if float(s.get("max_emphasis", 0.0)) >= self.emphasis_threshold
        ]
        highlights.sort(key=lambda s: (
            -float(s.get("combined_score", s.get("max_emphasis", 0.0))),
            s.get("start", 0.0)))
        return highlights[:limit]

    def general_summary(self, limit: int = 5, sentences: Optional[List[Dict]] = None) -> List[str]:
        sentences = sentences if sentences is not None else self.state.get("sentences", [])
        return self._frequency_summary(sentences, limit)

    def hybrid_summary(self, limit: int = 5, sentences: Optional[List[Dict]] = None) -> List[str]:
        source_sentences = sentences if sentences is not None else self.state.get("sentences", [])
        highlights = self.emphasis_summary(limit=1000, sentences=source_sentences)
        return self._frequency_summary(highlights, limit)

    def build_bundle(self, limit: int = 5, sentences: Optional[List[Dict]] = None) -> Dict[str, List]:
        sentences = sentences if sentences is not None else self.state.get("sentences", [])
        emphasis_entries = self.emphasis_summary(limit, sentences=sentences)
        return {
            "emphasis": emphasis_entries,
            "general": self.general_summary(limit, sentences=sentences),
            "hybrid": self.hybrid_summary(limit, sentences=sentences),
            "full_text": self._join_text(sentences),
            "emphasis_texts": [self._format_weighted_sentence(s) for s in emphasis_entries],
            "emphasis_texts_raw": [s.get("text", "") for s in emphasis_entries],
            "sentence_count": len(sentences),
        }

    def get_full_text(self) -> str:
        return str(self.state.get("full_text", "")).strip()

    def get_sentences(self) -> List[Dict]:
        return list(self.state.get("sentences", []))

    # --------------------- Helpers ---------------------
    def _frequency_summary(self, sentences: List[Dict], limit: int) -> List[str]:
        if not sentences:
            return []

        processed = []
        freq = Counter()
        for s in sentences:
            text = str(s.get("text", "")).strip()
            if not text:
                continue
            tokens = self._tokenize(text)
            processed.append((text, tokens))
            for token in tokens:
                if token not in STOPWORDS:
                    freq[token] += 1

        if not freq:
            return [text for text, _ in processed[:limit]]

        max_freq = max(freq.values())
        if max_freq <= 0:
            max_freq = 1.0

        scores = []
        for idx, (text, tokens) in enumerate(processed):
            if not tokens:
                continue
            base = sum(freq.get(token, 0) for token in tokens) / (len(tokens) + 1e-6)
            weight = 1.0 + float(sentences[idx].get("density_weight", 0.0))
            score = base * weight
            scores.append((text, score))

        scores.sort(key=lambda item: item[1], reverse=True)
        return [text for text, _ in scores[:limit]]

    def _tokenize(self, text: str) -> List[str]:
        return [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]

    def _format_weighted_sentence(self, sent: Dict) -> str:
        density = float(sent.get("density_weight", 0.0))
        max_e = float(sent.get("max_emphasis", 0.0))
        text = sent.get("text", "")
        return f"[density={density:.2f}, max={max_e:.2f}] {text}"

    def _join_text(self, sentences: List[Dict]) -> str:
        return " ".join(str(s.get("text", "")).strip() for s in sentences if s.get("text")).strip()

    def _clean_sentence(self, text: str) -> str:
        text = REPEAT_CHAR_PATTERN.sub(r"\1\1", text or "")
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _is_valid_sentence(self, text: str) -> bool:
        compact = text.replace(" ", "")
        if len(compact) < MIN_SENTENCE_CHARS:
            return False
        tokens = [t for t in text.split() if t]
        if len(tokens) < MIN_TOKEN_COUNT:
            return False
        alpha_ratio = self._alpha_ratio(compact)
        if alpha_ratio < MIN_ALPHA_RATIO:
            return False
        lower_tokens = [t.lower() for t in tokens]
        unique_ratio = len(set(lower_tokens)) / max(1, len(lower_tokens))
        if unique_ratio < MAX_UNIQUE_RATIO_THRESHOLD:
            return False
        return True

    def _alpha_ratio(self, text: str) -> float:
        letters = 0
        for ch in text:
            if ch.isalpha() or ("가" <= ch <= "힣"):
                letters += 1
        return letters / max(1, len(text))

    def _apply_density_weights(self) -> None:
        sentences = self.state.get("sentences", [])
        if not sentences:
            return
        starts = [float(s.get("start", 0.0)) for s in sentences]
        maxes = [float(s.get("max_emphasis", 0.0)) for s in sentences]
        left = 0
        right = 0
        running = 0.0
        window = self.density_window_sec
        norm = max(1.0, window * 2.0)
        for i, sent in enumerate(sentences):
            start_i = starts[i]
            while right < len(sentences) and starts[right] - start_i <= window:
                running += maxes[right]
                right += 1
            while start_i - starts[left] > window:
                running -= maxes[left]
                left += 1
            density = running / norm
            sent["density_weight"] = density
            sent["combined_score"] = density * max(float(sent.get("max_emphasis", 0.0)), 0.0)
