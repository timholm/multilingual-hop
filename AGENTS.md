# multilingual-hop

## Overview

A multilingual multi-hop RAG framework that implements DaPT's dual-path approach. It decomposes complex questions into sub-question graphs in both the source language and English, merges them with cross-lingual dependency links, then uses bilingual retrieval to solve sub-questions sequentially. Supports 10 languages (EN, ZH, JA, KO, DE, FR, ES, AR, HI, PT) and is designed with pluggable components via Python protocols.

## Quick Start

```bash
pip install multilingual-hop
make test
```

## Key Files

- **`multilingual_hop.py`** — Entire library: data classes, protocols, default implementations, graph utilities, core pipeline, and factory function.
- **`test_multilingual_hop.py`** — Pytest suite with 40+ tests covering every component, graph operations, and full pipeline integration.
- **`Makefile`** — `make test` (pytest) and `make lint` (ruff).
- **`SPEC.md`** — Original requirements and design specification based on DaPT (arxiv:2603.19097).
- **`pyproject.toml`** — Project metadata; requires Python >= 3.11, no external dependencies.

## How to Extend

- **New language**: Add a member to the `Language` enum in `multilingual_hop.py`.
- **New retriever**: Implement the `PassageRetriever` protocol — a class with `retrieve(query: str, language: Language, top_k: int = 5) -> list[RetrievedPassage]`. Pass it to `MultilingualHopPipeline`.
- **New decomposer**: Implement the `QuestionDecomposer` protocol — a class with `decompose(question: str, language: Language) -> list[SubQuestion]`.
- **New translator**: Implement the `Translator` protocol — a class with `translate(text: str, src: Language, tgt: Language) -> str`.
- **New answer generator**: Implement the `AnswerGenerator` protocol — a class with `generate(question: str, passages: list[RetrievedPassage], context: dict[str, str]) -> str`.
- **Custom config**: Pass `MultilingualHopConfig(top_k=N, max_hops=M, confidence_threshold=T)` to `create_pipeline()` or `MultilingualHopPipeline`.

All protocols are defined with `typing.Protocol` — no base class inheritance needed, just implement the method signature.

## Testing

- Run all tests: `make test`
- Tests use pytest with fixtures for sample passages and translation tables.
- Tests are organized by component: `TestSubQuestion`, `TestTokenize`, `TestDefaultTranslator`, `TestKeywordDecomposer`, `TestInMemoryRetriever`, `TestExtractiveAnswerGenerator`, `TestMergeGraphs`, `TestTopologicalSort`, `TestMergePassages`, `TestComputeConfidence`, `TestPipelineIntegration`, `TestCreatePipeline`, `TestLanguage`.
- To add a test: Add a method to the relevant test class in `test_multilingual_hop.py`, or create a new test class for new components.
- No external dependencies are needed for testing beyond pytest.
