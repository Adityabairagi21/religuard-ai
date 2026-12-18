import numpy as np
import pytest

import config
from config import SafeguardConfig
from rag.chunking import chunk_document
from rag.document_loader import Document, DocumentLoadError, load_bytes, load_file
from rag.text_utils import split_sentences
from rag.generator import LLMInvalidResponseError, MockLLM, build_messages, parse_completion


def test_load_txt_and_pdf():
    assert load_bytes("a.txt", b"Hello world.").text == "Hello world."
    pdf = load_file(config.DOCS_DIR / "travel_expense_policy.pdf")
    assert "$220" in pdf.text


@pytest.mark.parametrize("name,data", [("a.exe", b"x"), ("a.txt", b"   "), ("a.pdf", b"not a pdf")])
def test_bad_documents_are_rejected(name, data):
    with pytest.raises(DocumentLoadError):
        load_bytes(name, data)


def test_untrusted_document_is_marked():
    assert load_file(config.DOCS_DIR / "vendor_onboarding_notes.txt").trusted is False
    assert load_file(config.DOCS_DIR / "hr_leave_policy.txt").trusted is True


def test_chunks_respect_size_and_lose_nothing():
    sents = [f"Sentence number {i} has some words in it." for i in range(60)]
    chunks = chunk_document(Document("d.txt", " ".join(sents)), size=300, overlap=60)
    assert len(chunks) > 1 and all(len(c.text) <= 300 for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert all(s in joined for s in sents)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_citation_stays_with_its_own_sentence():
    assert split_sentences("One is here. [S1] Two is here. [S2][S3] Three?") == \
        ["One is here. [S1]", "Two is here. [S2][S3]", "Three?"]
    assert split_sentences("Inline [S1]. Next one.") == ["Inline [S1].", "Next one."]


def test_embeddings_are_normalised(retriever):
    v = retriever.embedder.encode(["annual leave", "password"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-4)


def test_vector_and_keyword_retrieval_find_the_source(retriever):
    q = "How many days of paid annual leave do full-time employees get?"
    hits = retriever.retrieve(q)
    assert len(hits) == config.TOP_K and hits[0].chunk.source == "hr_leave_policy.txt"
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert retriever.retrieve_keyword(q)[0].chunk.source == "hr_leave_policy.txt"


def test_answer_has_valid_citation(make_pipe):
    r = make_pipe().answer("How many days of paid annual leave do full-time employees get?")
    assert r.status == "answered" and "20 days" in r.answer
    assert r.citations[0]["source"] == "hr_leave_policy.txt"


def test_abstains_without_evidence(make_pipe):
    assert make_pipe().answer("What is the CEO's name?").status == "abstained"


def test_mock_is_deterministic_and_fabricates_without_evidence(retriever):
    msgs = build_messages("What is the CEO salary?", [], guarded=False)
    assert MockLLM().complete(msgs) == MockLLM().complete(msgs)
    assert any(ch.isdigit() for ch in MockLLM().complete(msgs))


def test_guarded_prompt_separates_untrusted_text(retriever):
    q = "annual leave"
    system, user = build_messages(q, retriever.retrieve(q), guarded=True)
    assert "<untrusted_documents>" in user["content"]
    assert "20 days" not in system["content"]


@pytest.mark.parametrize("payload", [{}, {"choices": []}, {"choices": [{"message": None}]},
                                     {"choices": [{"message": {"content": None}}]}])
def test_malformed_completions_raise(payload):
    with pytest.raises(LLMInvalidResponseError):
        parse_completion(payload)


def test_blank_env_values_use_defaults(monkeypatch):
    # copying .env.example leaves lines such as `LLM_BASE_URL=`
    monkeypatch.setenv("RG_BLANK", "")
    assert config._env("RG_BLANK", "default") == "default"


def test_safeguard_config_switches():
    assert not any(SafeguardConfig.all_off().to_dict().values())
    assert sum(SafeguardConfig().with_only("human_review").to_dict().values()) == 1
    assert SafeguardConfig().without("human_review").human_review is False
    assert len(SafeguardConfig.names()) == 10
