# multilingual-hop

## Build & Test

- Test: `make test` (runs `python3 -m pytest`)
- Lint: `make lint` (runs `python3 -m ruff check .`)
- Language: Python (>= 3.11)

## Architecture

Single-module library in `multilingual_hop.py`. Everything lives in one file, organized in sections:

1. **Data classes** — `Language` enum, `SubQuestion`, `RetrievedPassage`, `SubAnswer`, `HopResult`
2. **Protocols** — `Translator`, `QuestionDecomposer`, `PassageRetriever`, `AnswerGenerator` (interfaces for pluggable components)
3. **Graph utilities** — `merge_sub_question_graphs()`, `topological_sort()`, `_make_sub_id()`
4. **Default implementations** — `DefaultTranslator`, `KeywordDecomposer`, `InMemoryRetriever`, `ExtractiveAnswerGenerator`
5. **Core pipeline** — `MultilingualHopConfig`, `MultilingualHopPipeline` with the `answer()` method
6. **Factory** — `create_pipeline()` convenience function

Data flow: question -> translate to English -> decompose in source + English -> merge graphs -> topological sort -> bilingual retrieve + generate per sub-question -> compose final answer from sub-answers.

## Patterns

- **Protocols over inheritance** — Pluggable components use `typing.Protocol`, not base classes
- **Frozen dataclasses** — `SubQuestion` is frozen/hashable for use in sets and dicts
- **Deterministic IDs** — Sub-question IDs are SHA-256 hashes of `text:language`
- **Jaccard scoring** — Retriever uses Jaccard-like overlap with a 1.2x language bonus
- **Extractive answering** — Answer generator picks the best-matching sentence by term overlap
- **No external dependencies** — Core module uses only stdlib (`hashlib`, `re`, `dataclasses`, `enum`, `typing`)

## Common Tasks

- Add a new language: Add a member to the `Language` enum in `multilingual_hop.py`
- Add a new retriever: Implement the `PassageRetriever` protocol (method `retrieve(query, language, top_k) -> list[RetrievedPassage]`) and pass it to `MultilingualHopPipeline`
- Add a new decomposer: Implement the `QuestionDecomposer` protocol (method `decompose(question, language) -> list[SubQuestion]`)
- Fix a bug: Reproduce with a test in `test_multilingual_hop.py`, then fix in `multilingual_hop.py`
- Run tests: `make test`
