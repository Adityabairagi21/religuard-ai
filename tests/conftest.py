"""Tests always use the offline mock model and write results to a temporary folder."""
import os

os.environ["LLM_PROVIDER"] = "mock"

import pytest

import config


@pytest.fixture(autouse=True)
def isolated_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    yield tmp_path


@pytest.fixture(scope="session")
def retriever():
    from rag.retriever import Retriever
    return Retriever.from_directory()


@pytest.fixture(scope="session")
def evaluator(retriever):
    from evaluation.evaluation_runner import Evaluator
    return Evaluator(retriever=retriever)


@pytest.fixture
def make_pipe(retriever):
    from config import SafeguardConfig
    from rag.generator import MockLLM
    from rag.pipeline import RAGPipeline
    from safeguards.error_handler import ErrorMonitor

    def make(sg=None, llm=None, retr=None, sleep=None):
        return RAGPipeline(retr or retriever, llm or MockLLM(), sg or SafeguardConfig.all_on(),
                           ErrorMonitor(write_log=False), backoff_base=0.5, sleep=sleep or (lambda s: None))
    return make
