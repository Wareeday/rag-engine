"""Verifies our RAGAS integration (dataset format, metrics, embeddings wrapper, score aggregation)
offline, with a scripted fake judge LLM. Guards against ragas API drift."""
import json

import pytest

pytest.importorskip("ragas")
pytest.importorskip("langchain_openai")

from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402


class FakeJudge(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "fake-judge"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        p = "\n".join(str(m.content) for m in messages)
        if "noncommittal" in p:
            out = {"question": "What is the total amount due?", "noncommittal": 0}
        elif "attributed" in p:
            out = {"classifications": [{"statement": "Total is 853.20", "reason": "in context", "attributed": 1}]}
        elif "verdict" in p and '"statements"' in p:
            out = {"statements": [{"statement": "The total is 853.20 USD.", "reason": "stated", "verdict": 1}]}
        elif "verdict" in p:
            out = {"reason": "useful", "verdict": 1}
        else:
            out = {"statements": ["The total is 853.20 USD."]}
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(out)))])


def test_ragas_scores_end_to_end_with_fake_judge(monkeypatch):
    import langchain_openai
    from app.services import evaluation

    monkeypatch.setattr(langchain_openai, "ChatOpenAI", lambda **kw: FakeJudge())
    rows = [{"question": "What is the total amount due?", "answer": "The total is 853.20 USD [S1].",
             "contexts": ["Total Amount Due: 853.20 USD"], "reference": "853.20 USD"}]
    scores = evaluation.ragas_scores(rows)
    assert scores["faithfulness"] == 1.0
    assert scores["context_precision"] == 1.0 and scores["context_recall"] == 1.0
    assert scores["answer_relevancy"] is not None and 0 <= scores["answer_relevancy"] <= 1
    assert scores["ragas_score"] is not None


def test_ragas_without_reference_skips_context_metrics(monkeypatch):
    import langchain_openai
    from app.services import evaluation

    monkeypatch.setattr(langchain_openai, "ChatOpenAI", lambda **kw: FakeJudge())
    scores = evaluation.ragas_scores([{"question": "q?", "answer": "a [S1]", "contexts": ["c"]}])
    assert "context_precision" not in scores and scores["faithfulness"] is not None
