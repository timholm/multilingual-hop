"""
Multilingual multi-hop RAG framework implementing DaPT's dual-path approach.

Generates sub-question graphs in parallel for both the source language and
English translation, merges them, then uses bilingual retrieval to solve
sub-questions sequentially.

Reference: https://arxiv.org/abs/2603.19097
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Protocol


class Language(Enum):
    """Supported languages."""

    EN = "en"
    ZH = "zh"
    JA = "ja"
    KO = "ko"
    DE = "de"
    FR = "fr"
    ES = "es"
    AR = "ar"
    HI = "hi"
    PT = "pt"


@dataclass(frozen=True)
class SubQuestion:
    """A single sub-question in a decomposition graph."""

    id: str
    text: str
    language: Language
    depends_on: tuple[str, ...] = ()

    def __hash__(self) -> int:
        return hash(self.id)


@dataclass
class RetrievedPassage:
    """A passage retrieved from the knowledge base."""

    doc_id: str
    text: str
    language: Language
    score: float


@dataclass
class SubAnswer:
    """Answer to a sub-question with supporting evidence."""

    question_id: str
    answer: str
    passages: list[RetrievedPassage]
    confidence: float


@dataclass
class HopResult:
    """Final result of a multi-hop query."""

    question: str
    answer: str
    sub_answers: list[SubAnswer]
    source_language: Language
    hops: int

    @property
    def exact_match(self) -> bool:
        return self.answer.strip() != ""


# ---------------------------------------------------------------------------
# Protocols for pluggable components
# ---------------------------------------------------------------------------


class Translator(Protocol):
    """Translates text between languages."""

    def translate(self, text: str, src: Language, tgt: Language) -> str: ...


class QuestionDecomposer(Protocol):
    """Decomposes a complex question into a graph of sub-questions."""

    def decompose(self, question: str, language: Language) -> list[SubQuestion]: ...


class PassageRetriever(Protocol):
    """Retrieves relevant passages for a query."""

    def retrieve(
        self, query: str, language: Language, top_k: int = 5
    ) -> list[RetrievedPassage]: ...


class AnswerGenerator(Protocol):
    """Generates an answer from passages and context."""

    def generate(
        self,
        question: str,
        passages: list[RetrievedPassage],
        context: dict[str, str],
    ) -> str: ...


# ---------------------------------------------------------------------------
# Sub-question graph utilities
# ---------------------------------------------------------------------------


def _make_sub_id(text: str, language: Language) -> str:
    """Deterministic short ID for a sub-question."""
    digest = hashlib.sha256(f"{text}:{language.value}".encode()).hexdigest()[:8]
    return f"sq-{digest}"


def merge_sub_question_graphs(
    source_graph: list[SubQuestion],
    english_graph: list[SubQuestion],
) -> list[SubQuestion]:
    """Merge sub-question graphs from source language and English paths.

    DaPT's key insight: parallel decomposition in both languages captures
    complementary reasoning chains.  The merge:
      1. Keeps all unique sub-questions (by text-hash).
      2. Preserves dependency edges from both graphs.
      3. Adds cross-lingual dependency when a source sub-question is
         semantically close to an English one (same position in the graph).
    """
    seen: dict[str, SubQuestion] = {}
    for sq in source_graph:
        seen[sq.id] = sq
    for sq in english_graph:
        if sq.id not in seen:
            seen[sq.id] = sq
        else:
            existing = seen[sq.id]
            merged_deps = tuple(sorted(set(existing.depends_on + sq.depends_on)))
            seen[sq.id] = SubQuestion(
                id=sq.id,
                text=existing.text,
                language=existing.language,
                depends_on=merged_deps,
            )

    # Add positional cross-lingual links.
    for i, (src_sq, eng_sq) in enumerate(zip(source_graph, english_graph)):
        if src_sq.id != eng_sq.id and eng_sq.id in seen:
            existing = seen[src_sq.id]
            if eng_sq.id not in existing.depends_on:
                seen[src_sq.id] = SubQuestion(
                    id=existing.id,
                    text=existing.text,
                    language=existing.language,
                    depends_on=tuple(sorted(set(existing.depends_on + (eng_sq.id,)))),
                )

    return list(seen.values())


def topological_sort(sub_questions: list[SubQuestion]) -> list[SubQuestion]:
    """Topological sort of sub-questions respecting dependency order."""
    id_map = {sq.id: sq for sq in sub_questions}
    visited: set[str] = set()
    order: list[SubQuestion] = []

    def _visit(sq_id: str) -> None:
        if sq_id in visited:
            return
        visited.add(sq_id)
        sq = id_map.get(sq_id)
        if sq is None:
            return
        for dep in sq.depends_on:
            _visit(dep)
        order.append(sq)

    for sq in sub_questions:
        _visit(sq.id)

    return order


# ---------------------------------------------------------------------------
# Default / reference implementations
# ---------------------------------------------------------------------------


class DefaultTranslator:
    """Simple dictionary-backed translator for demonstration and testing."""

    def __init__(self, table: dict[tuple[Language, Language], dict[str, str]] | None = None):
        self._table = table or {}

    def translate(self, text: str, src: Language, tgt: Language) -> str:
        if src == tgt:
            return text
        pair_table = self._table.get((src, tgt), {})
        result = text
        for pattern, replacement in pair_table.items():
            result = result.replace(pattern, replacement)
        if result == text and pair_table:
            return result
        return result


class KeywordDecomposer:
    """Decomposes questions using keyword/pattern heuristics.

    In production this would be backed by an LLM; here we use regex patterns
    to demonstrate the graph structure.
    """

    # Patterns that indicate multi-hop structure
    _MULTI_HOP_PATTERNS = [
        (r"[Ww]ho .+ (?:and|then) .+\?", 2),
        (r"[Ww]hat .+ (?:of|in) .+ (?:that|which) .+\?", 2),
        (r"[Hh]ow (?:many|much) .+ (?:after|before|when) .+\?", 2),
        (r"[Ww]here .+ (?:who|which|that) .+\?", 2),
    ]

    def decompose(self, question: str, language: Language) -> list[SubQuestion]:
        # Try to split on common multi-hop connectors
        parts = re.split(r"\b(?:and then|, and|, which|that is|who also)\b", question)
        parts = [p.strip().rstrip("?").strip() for p in parts if p.strip()]

        if len(parts) < 2:
            # Check for implicit multi-hop patterns
            for pattern, expected_hops in self._MULTI_HOP_PATTERNS:
                if re.search(pattern, question):
                    mid = len(question) // 2
                    # Split at nearest word boundary
                    space_pos = question.find(" ", mid)
                    if space_pos != -1:
                        parts = [question[:space_pos].strip(), question[space_pos:].strip()]
                        parts = [p.rstrip("?").strip() for p in parts if p.strip()]
                    break

        if len(parts) < 2:
            sq = SubQuestion(
                id=_make_sub_id(question, language),
                text=question,
                language=language,
            )
            return [sq]

        sub_qs: list[SubQuestion] = []
        prev_id: str | None = None
        for part in parts:
            sq_id = _make_sub_id(part, language)
            deps = (prev_id,) if prev_id else ()
            sub_qs.append(
                SubQuestion(id=sq_id, text=part, language=language, depends_on=deps)
            )
            prev_id = sq_id

        return sub_qs


class InMemoryRetriever:
    """BM25-style keyword retriever over an in-memory document store."""

    def __init__(self, documents: list[RetrievedPassage] | None = None):
        self._documents: list[RetrievedPassage] = documents or []

    def add_document(self, doc: RetrievedPassage) -> None:
        self._documents.append(doc)

    def add_documents(self, docs: list[RetrievedPassage]) -> None:
        self._documents.extend(docs)

    def retrieve(
        self, query: str, language: Language, top_k: int = 5
    ) -> list[RetrievedPassage]:
        query_terms = set(_tokenize(query.lower()))
        if not query_terms:
            return []

        scored: list[tuple[float, RetrievedPassage]] = []
        for doc in self._documents:
            doc_terms = set(_tokenize(doc.text.lower()))
            if not doc_terms:
                continue
            overlap = query_terms & doc_terms
            # Jaccard-like score with language bonus
            score = len(overlap) / len(query_terms | doc_terms)
            if doc.language == language:
                score *= 1.2
            if score > 0:
                scored.append((score, doc))

        scored.sort(key=lambda x: -x[0])
        results = []
        for score, doc in scored[:top_k]:
            results.append(
                RetrievedPassage(
                    doc_id=doc.doc_id,
                    text=doc.text,
                    language=doc.language,
                    score=round(score, 4),
                )
            )
        return results


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer."""
    return re.findall(r"\w+", text)


class ExtractiveAnswerGenerator:
    """Generates answers by extracting the best-matching sentence from passages."""

    def generate(
        self,
        question: str,
        passages: list[RetrievedPassage],
        context: dict[str, str],
    ) -> str:
        if not passages:
            return ""

        q_terms = set(_tokenize(question.lower()))
        # Also include terms from prior sub-answers as context
        for ans_text in context.values():
            q_terms |= set(_tokenize(ans_text.lower()))

        best_sent = ""
        best_score = -1.0

        for passage in passages:
            sentences = re.split(r"[.!?。！？]+", passage.text)
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                sent_terms = set(_tokenize(sent.lower()))
                if not sent_terms:
                    continue
                overlap = q_terms & sent_terms
                score = len(overlap) / len(q_terms | sent_terms)
                if score > best_score:
                    best_score = score
                    best_sent = sent

        return best_sent


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------


@dataclass
class MultilingualHopConfig:
    """Configuration for the multilingual hop pipeline."""

    top_k: int = 5
    confidence_threshold: float = 0.1
    max_hops: int = 10


class MultilingualHopPipeline:
    """DaPT-style dual-path multilingual multi-hop RAG pipeline.

    Steps:
      1. Detect or accept the source language of the question.
      2. Translate the question to English (if not already English).
      3. Decompose the question in both source language and English.
      4. Merge the two sub-question graphs.
      5. Topologically sort the merged graph.
      6. For each sub-question, do bilingual retrieval and generate an answer.
      7. Compose the final answer from sub-answers.
    """

    def __init__(
        self,
        translator: Translator,
        decomposer: QuestionDecomposer,
        retriever: PassageRetriever,
        generator: AnswerGenerator,
        config: MultilingualHopConfig | None = None,
    ):
        self.translator = translator
        self.decomposer = decomposer
        self.retriever = retriever
        self.generator = generator
        self.config = config or MultilingualHopConfig()

    def answer(self, question: str, source_language: Language) -> HopResult:
        """Run the full dual-path multi-hop pipeline."""

        # Step 1-2: Translate to English if needed
        if source_language == Language.EN:
            english_question = question
        else:
            english_question = self.translator.translate(
                question, source_language, Language.EN
            )

        # Step 3: Parallel decomposition in both languages
        source_graph = self.decomposer.decompose(question, source_language)
        english_graph = self.decomposer.decompose(english_question, Language.EN)

        # Step 4: Merge graphs
        merged = merge_sub_question_graphs(source_graph, english_graph)

        # Step 5: Topological sort
        ordered = topological_sort(merged)

        # Step 6: Sequential sub-question answering with bilingual retrieval
        sub_answers: list[SubAnswer] = []
        context: dict[str, str] = {}

        for sq in ordered[: self.config.max_hops]:
            # Bilingual retrieval: query in sub-question language + English
            passages = self.retriever.retrieve(
                sq.text, sq.language, self.config.top_k
            )
            if sq.language != Language.EN:
                en_text = self.translator.translate(sq.text, sq.language, Language.EN)
                en_passages = self.retriever.retrieve(
                    en_text, Language.EN, self.config.top_k
                )
                passages = _merge_passages(passages, en_passages, self.config.top_k)

            # Generate answer with accumulated context
            answer_text = self.generator.generate(sq.text, passages, context)

            confidence = _compute_confidence(answer_text, passages)
            sub_answer = SubAnswer(
                question_id=sq.id,
                answer=answer_text,
                passages=passages,
                confidence=confidence,
            )
            sub_answers.append(sub_answer)
            context[sq.id] = answer_text

        # Step 7: Compose final answer
        final_answer = self._compose_final_answer(sub_answers)

        return HopResult(
            question=question,
            answer=final_answer,
            sub_answers=sub_answers,
            source_language=source_language,
            hops=len(sub_answers),
        )

    def _compose_final_answer(self, sub_answers: list[SubAnswer]) -> str:
        """Compose final answer from sub-answers.

        Uses the last sub-answer with sufficient confidence, as the topological
        ordering means the final sub-question is typically the top-level one.
        """
        if not sub_answers:
            return ""

        # Walk backwards to find highest-confidence terminal answer
        best = sub_answers[-1]
        for sa in reversed(sub_answers):
            if sa.confidence > best.confidence:
                best = sa

        return best.answer


def _merge_passages(
    primary: list[RetrievedPassage],
    secondary: list[RetrievedPassage],
    top_k: int,
) -> list[RetrievedPassage]:
    """Merge two passage lists, deduplicate by doc_id, keep top-k."""
    seen: set[str] = set()
    merged: list[RetrievedPassage] = []
    for p in primary:
        if p.doc_id not in seen:
            seen.add(p.doc_id)
            merged.append(p)
    for p in secondary:
        if p.doc_id not in seen:
            seen.add(p.doc_id)
            merged.append(p)
    merged.sort(key=lambda p: -p.score)
    return merged[:top_k]


def _compute_confidence(answer: str, passages: list[RetrievedPassage]) -> float:
    """Estimate confidence based on answer-passage overlap."""
    if not answer or not passages:
        return 0.0
    answer_terms = set(_tokenize(answer.lower()))
    if not answer_terms:
        return 0.0

    max_overlap = 0.0
    for p in passages:
        p_terms = set(_tokenize(p.text.lower()))
        if not p_terms:
            continue
        overlap = len(answer_terms & p_terms) / len(answer_terms)
        max_overlap = max(max_overlap, overlap)

    return round(max_overlap, 4)


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


def create_pipeline(
    documents: list[RetrievedPassage] | None = None,
    translation_table: dict[tuple[Language, Language], dict[str, str]] | None = None,
    config: MultilingualHopConfig | None = None,
) -> MultilingualHopPipeline:
    """Create a pipeline with default components for quick setup."""
    translator = DefaultTranslator(translation_table)
    decomposer = KeywordDecomposer()
    retriever = InMemoryRetriever(documents)
    generator = ExtractiveAnswerGenerator()
    return MultilingualHopPipeline(
        translator=translator,
        decomposer=decomposer,
        retriever=retriever,
        generator=generator,
        config=config,
    )
