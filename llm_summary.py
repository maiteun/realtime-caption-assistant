import os
import textwrap
from typing import List, Optional

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional dependency
    OpenAI = None


class LLMUnavailableError(RuntimeError):
    """Raised when LLM summarization cannot run (no package/key)."""


class LLMSummarizer:
    """
    Thin wrapper around OpenAI-compatible chat completions API to summarize
    전체 텍스트 / 강조 문장 / 둘 다 결합한 내용을 요약한다.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.2,
    ):
        if OpenAI is None:
            raise LLMUnavailableError("openai 패키지가 설치되어 있지 않습니다. `pip install openai` 먼저 실행하세요.")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise LLMUnavailableError("OPENAI_API_KEY 환경 변수를 설정해야 합니다.")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL")
        self.model = model or os.getenv("LLM_SUMMARY_MODEL", "gpt-4o-mini")
        self.temperature = temperature
        kwargs = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self.client = OpenAI(**kwargs)

    def summarize(
        self,
        full_text: str,
        emphasis_sentences: Optional[List[str]] = None,
        mode: str = "combined",
        limit: int = 5,
    ) -> str:
        """
        mode:
            - general  : 전체 텍스트 기반 요약
            - emphasis : 강조 문장만 기반
            - hybrid   : 전체 텍스트 + 강조 문장
            - combined : (기본) 위 정보를 비교/결합한 결과
        """
        prompt = self._build_prompt(full_text, emphasis_sentences or [], mode, limit)
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an assistant that writes concise study notes in Korean. "
                        "Return bullet items or short paragraphs, numbered from 1. "
                        "Each bullet should contain a key point and stay under two sentences."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )
        choice = response.choices[0]
        content = (choice.message.content or "").strip()
        return content

    def _build_prompt(
        self,
        full_text: str,
        emphasis_sentences: List[str],
        mode: str,
        limit: int,
    ) -> str:
        highlights = "\n".join(f"- {s}" for s in emphasis_sentences if s.strip())
        full_text = (full_text or "").strip()
        limit = max(1, limit)
        sections = []
        if mode in ("general", "hybrid", "combined") and full_text:
            sections.append(f"[전체 전사]\n{full_text}")
        if mode in ("emphasis", "hybrid", "combined") and highlights:
            sections.append(f"[강조 문장]\n{highlights}")
        if not sections:
            sections.append("[입력] (비어 있음)")
        instructions = {
            "general": "전체 전사를 바탕으로",
            "emphasis": "강조 문장 목록을 바탕으로",
            "hybrid": "전체 전사와 강조 문장 두 가지 정보를 모두 고려하여",
            "combined": "전체 전사와 강조 문장을 비교해 겹치는 핵심만 남기고",
        }.get(mode, "전체 정보를 참고하여")

        return textwrap.dedent(
            f"""
            {sections[0]}
            {sections[1] if len(sections) > 1 else ""}

            위 내용을 요약해서 학습 노트 형태의 bullet {limit}개로 정리해줘.
            요구사항:
            - {instructions} 핵심 메시지를 뽑을 것
            - bullet 앞에 번호를 붙이고, 각 bullet은 2문장을 넘기지 말 것
            - 한국어로 작성
            """
        ).strip()
