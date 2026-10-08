import pytest

from app.agents.arbiter import assess
from app.agents.retriever import retrieve
from app.llm import _strict_schema
from app.schemas import ClaimResult, ValidationReport


def claim(verdict: str, confidence: float, ident: str = "k1") -> ClaimResult:
    return ClaimResult(
        id=ident,
        text="a claim",
        verdict=verdict,
        confidence=confidence,
        rationale="",
        cited_evidence_ids=[],
        contradicting_evidence_ids=[],
    )


def test_schema_has_no_refs():
    schema = _strict_schema(ValidationReport)
    rendered = repr(schema)
    assert "$ref" not in rendered
    assert "$defs" not in schema
    assert schema["additionalProperties"] is False


def test_abstains_without_evidence():
    assert assess([claim("SUPPORTED", 0.9)], evidence_count=0).abstain


def test_any_contradiction_forces_abstention():
    results = [claim("SUPPORTED", 0.95, "k1"), claim("CONTRADICTED", 0.9, "k2")]
    decision = assess(results, evidence_count=5)
    assert decision.abstain
    assert "contradict" in decision.reason


def test_abstains_when_most_claims_ungrounded():
    results = [claim("SUPPORTED", 0.9, "k1")] + [
        claim("UNSUPPORTED", 0.9, f"k{i}") for i in range(2, 5)
    ]
    assert assess(results, evidence_count=5).abstain


def test_low_confidence_claims_do_not_count_as_grounded():
    results = [claim("SUPPORTED", 0.2, f"k{i}") for i in range(4)]
    decision = assess(results, evidence_count=5)
    assert decision.abstain
    assert decision.confidence == 0.0


def test_answers_when_claims_are_grounded_and_confident():
    results = [claim("SUPPORTED", 0.9, f"k{i}") for i in range(4)]
    decision = assess(results, evidence_count=5)
    assert not decision.abstain
    assert decision.confidence == pytest.approx(0.9)
    assert decision.reason is None


class FakeModels:
    """Stands in for client.models; fails with a status code for listed models."""

    def __init__(self, failures: dict[str, int]):
        self.failures = failures
        self.calls: list[str] = []

    def generate_content(self, *, model, contents, config):
        from types import SimpleNamespace

        from google.genai import errors

        self.calls.append(model)
        if model in self.failures:
            code = self.failures[model]
            raise errors.APIError(code, {"error": {"code": code, "message": "nope"}})
        return SimpleNamespace(text='{"verdicts": []}', candidates=[])


@pytest.fixture
def fake_gemini(monkeypatch):
    from types import SimpleNamespace

    from app import llm
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "fallback_models", ["backup-a", "backup-b"])
    monkeypatch.setattr(llm, "_cooldown_until", {})

    def install(failures: dict[str, int]) -> FakeModels:
        models = FakeModels(failures)
        monkeypatch.setattr(llm, "get_client", lambda: SimpleNamespace(models=models))
        return models

    return install


def call(model: str = "primary"):
    from app.llm import structured_call

    return structured_call(
        model=model, system="s", prompt="p", output_model=ValidationReport
    )


def test_falls_back_when_primary_is_overloaded_or_out_of_quota(fake_gemini):
    models = fake_gemini({"primary": 503, "backup-a": 429})
    assert call().verdicts == []
    assert models.calls == ["primary", "backup-a", "backup-b"]


def test_out_of_quota_model_is_skipped_on_the_next_call(fake_gemini):
    models = fake_gemini({"primary": 429})
    call()
    models.calls.clear()
    call()
    assert models.calls == ["backup-a"]


def test_non_transient_error_is_not_retried(fake_gemini):
    from app.llm import LLMError

    models = fake_gemini({"primary": 400})
    with pytest.raises(LLMError, match="400"):
        call()
    assert models.calls == ["primary"]


def test_exhausted_fallbacks_surface_rate_limit_status(fake_gemini):
    from app.llm import LLMError

    fake_gemini({"primary": 429, "backup-a": 429, "backup-b": 429})
    with pytest.raises(LLMError) as raised:
        call()
    assert raised.value.status_code == 429


def test_retrieval_fusion_ranks_repeated_hits_first(monkeypatch):
    from app.rag import store
    from app.schemas import Evidence

    corpus = {
        "q1": ["shared", "only_a"],
        "q2": ["only_b", "shared"],
    }

    def fake_search(query: str, top_k: int) -> list[Evidence]:
        return [
            Evidence(id=name, text=name, source="s", chunk_index=0, score=1.0)
            for name in corpus[query]
        ]

    monkeypatch.setattr(store, "search", fake_search)
    monkeypatch.setattr("app.agents.retriever.search", fake_search)

    fused = retrieve(["q1", "q2"], top_k=3)
    assert fused[0].id == "shared"
    assert {e.id for e in fused} == {"shared", "only_a", "only_b"}
