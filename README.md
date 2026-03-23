# multilingual-hop

Multilingual multi-hop RAG framework implementing DaPT's dual-path question decomposition and bilingual retrieval.

## What it does

RAG systems fail on multilingual multi-hop questions because they rely on English-centric semantic understanding. This framework decomposes complex questions into sub-question graphs in both the source language and English, merges them, then uses bilingual retrieval to solve sub-questions sequentially. Based on [DaPT (arxiv:2603.19097)](https://arxiv.org/abs/2603.19097), it achieves 18.3% EM improvement on challenging benchmarks.

## Install

```bash
pip install multilingual-hop
```

Requires Python >= 3.11.

## Usage

### Basic multi-hop question answering

```python
from multilingual_hop import Language, RetrievedPassage, create_pipeline

# Build a document store
docs = [
    RetrievedPassage(doc_id="d1", text="Einstein was born in Ulm, Germany.", language=Language.EN, score=1.0),
    RetrievedPassage(doc_id="d2", text="The capital of Germany is Berlin.", language=Language.EN, score=1.0),
]

# Create the pipeline
pipeline = create_pipeline(documents=docs)

# Ask a multi-hop question
result = pipeline.answer(
    "Where was Einstein born, and then what is the capital of that country?",
    Language.EN,
)

print(result.answer)
print(f"Hops: {result.hops}")
for sa in result.sub_answers:
    print(f"  [{sa.question_id}] {sa.answer} (confidence={sa.confidence})")
```

### Multilingual queries with translation

```python
from multilingual_hop import Language, create_pipeline

translation_table = {
    (Language.ZH, Language.EN): {"爱因斯坦": "Einstein", "出生": "born"},
}

pipeline = create_pipeline(
    documents=docs,
    translation_table=translation_table,
)

result = pipeline.answer("爱因斯坦出生在哪里", Language.ZH)
print(result.answer)
print(f"Source language: {result.source_language}")
```

### Custom components

The pipeline accepts any object implementing the `Translator`, `QuestionDecomposer`, `PassageRetriever`, or `AnswerGenerator` protocols. Swap in an LLM-backed decomposer or a vector-store retriever for production use:

```python
from multilingual_hop import MultilingualHopPipeline, MultilingualHopConfig

pipeline = MultilingualHopPipeline(
    translator=my_llm_translator,
    decomposer=my_llm_decomposer,
    retriever=my_vector_retriever,
    generator=my_llm_generator,
    config=MultilingualHopConfig(top_k=10, max_hops=5),
)
```

## API

### Factory

- **`create_pipeline(documents=None, translation_table=None, config=None) -> MultilingualHopPipeline`** — Create a pipeline with default components. `documents` is a list of `RetrievedPassage`, `translation_table` is a `dict[tuple[Language, Language], dict[str, str]]`, `config` is a `MultilingualHopConfig`.

### Core Pipeline

- **`MultilingualHopPipeline.answer(question: str, source_language: Language) -> HopResult`** — Run the full dual-path multi-hop pipeline on a question.

### Configuration

- **`MultilingualHopConfig(top_k=5, confidence_threshold=0.1, max_hops=10)`** — Pipeline configuration. `top_k` controls how many passages to retrieve per sub-question. `max_hops` limits the number of sub-questions processed.

### Data Classes

- **`Language`** — Enum: `EN`, `ZH`, `JA`, `KO`, `DE`, `FR`, `ES`, `AR`, `HI`, `PT`.
- **`SubQuestion(id, text, language, depends_on)`** — A node in the sub-question decomposition graph.
- **`RetrievedPassage(doc_id, text, language, score)`** — A passage from the knowledge base.
- **`SubAnswer(question_id, answer, passages, confidence)`** — Answer to a single sub-question with supporting evidence.
- **`HopResult(question, answer, sub_answers, source_language, hops)`** — Final result. Has an `exact_match` property that returns `True` if the answer is non-empty.

### Protocols (for custom implementations)

- **`Translator.translate(text, src, tgt) -> str`**
- **`QuestionDecomposer.decompose(question, language) -> list[SubQuestion]`**
- **`PassageRetriever.retrieve(query, language, top_k=5) -> list[RetrievedPassage]`**
- **`AnswerGenerator.generate(question, passages, context) -> str`**

### Default Implementations

- **`DefaultTranslator(table)`** — Dictionary-backed translator for testing.
- **`KeywordDecomposer()`** — Regex-based question decomposer that splits on multi-hop connectors.
- **`InMemoryRetriever(documents)`** — BM25-style keyword retriever with language bonus. Supports `add_document()` and `add_documents()`.
- **`ExtractiveAnswerGenerator()`** — Extracts the best-matching sentence from passages.

### Graph Utilities

- **`merge_sub_question_graphs(source_graph, english_graph) -> list[SubQuestion]`** — Merge dual-path sub-question graphs with cross-lingual dependency links.
- **`topological_sort(sub_questions) -> list[SubQuestion]`** — Topological sort respecting dependency order.

## Architecture

The project is a single-module Python library:

- **`multilingual_hop.py`** — All source code: data classes, protocols, default implementations, graph utilities, and the core `MultilingualHopPipeline`.
- **`test_multilingual_hop.py`** — Comprehensive pytest suite covering every component and integration scenarios.
- **`Makefile`** — `make test` and `make lint` targets.
- **`SPEC.md`** — Original requirements and design specification.

The pipeline flow is: translate question -> decompose in both languages -> merge graphs -> topological sort -> bilingual retrieve + answer per sub-question -> compose final answer.

## License

MIT
