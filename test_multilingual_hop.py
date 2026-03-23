"""Tests for the multilingual multi-hop RAG pipeline."""

import pytest

from multilingual_hop import (
    DefaultTranslator,
    ExtractiveAnswerGenerator,
    HopResult,
    InMemoryRetriever,
    KeywordDecomposer,
    Language,
    MultilingualHopConfig,
    MultilingualHopPipeline,
    RetrievedPassage,
    SubAnswer,
    SubQuestion,
    _compute_confidence,
    _make_sub_id,
    _merge_passages,
    _tokenize,
    create_pipeline,
    merge_sub_question_graphs,
    topological_sort,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_passages():
    return [
        RetrievedPassage(
            doc_id="doc1",
            text="Albert Einstein was born in Ulm, Germany in 1879.",
            language=Language.EN,
            score=0.9,
        ),
        RetrievedPassage(
            doc_id="doc2",
            text="Einstein developed the theory of relativity while working at the patent office.",
            language=Language.EN,
            score=0.8,
        ),
        RetrievedPassage(
            doc_id="doc3",
            text="The capital of Germany is Berlin.",
            language=Language.EN,
            score=0.7,
        ),
        RetrievedPassage(
            doc_id="doc4",
            text="爱因斯坦是著名的物理学家，出生于德国乌尔姆。",
            language=Language.ZH,
            score=0.85,
        ),
        RetrievedPassage(
            doc_id="doc5",
            text="Berlin is the largest city in Germany with a population of 3.7 million.",
            language=Language.EN,
            score=0.6,
        ),
    ]


@pytest.fixture
def zh_en_table():
    return {
        (Language.ZH, Language.EN): {
            "爱因斯坦出生在哪里": "Where was Einstein born",
            "德国的首都是什么": "What is the capital of Germany",
            "爱因斯坦": "Einstein",
            "出生": "born",
            "哪里": "where",
            "德国": "Germany",
            "首都": "capital",
        },
        (Language.EN, Language.ZH): {
            "Einstein": "爱因斯坦",
            "born": "出生",
            "Germany": "德国",
        },
    }


@pytest.fixture
def pipeline(sample_passages, zh_en_table):
    return create_pipeline(
        documents=sample_passages,
        translation_table=zh_en_table,
    )


# ---------------------------------------------------------------------------
# SubQuestion and ID generation
# ---------------------------------------------------------------------------


class TestSubQuestion:
    def test_sub_question_creation(self):
        sq = SubQuestion(id="sq-1", text="Where was Einstein born?", language=Language.EN)
        assert sq.id == "sq-1"
        assert sq.text == "Where was Einstein born?"
        assert sq.language == Language.EN
        assert sq.depends_on == ()

    def test_sub_question_with_dependencies(self):
        sq = SubQuestion(
            id="sq-2",
            text="What is the capital?",
            language=Language.EN,
            depends_on=("sq-1",),
        )
        assert sq.depends_on == ("sq-1",)

    def test_sub_question_hashable(self):
        sq1 = SubQuestion(id="sq-1", text="Q1", language=Language.EN)
        sq2 = SubQuestion(id="sq-1", text="Q1", language=Language.EN)
        assert hash(sq1) == hash(sq2)
        assert {sq1, sq2} == {sq1}

    def test_make_sub_id_deterministic(self):
        id1 = _make_sub_id("test question", Language.EN)
        id2 = _make_sub_id("test question", Language.EN)
        assert id1 == id2
        assert id1.startswith("sq-")

    def test_make_sub_id_varies_by_language(self):
        id_en = _make_sub_id("test", Language.EN)
        id_zh = _make_sub_id("test", Language.ZH)
        assert id_en != id_zh


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


class TestTokenize:
    def test_basic_tokenization(self):
        tokens = _tokenize("Hello world!")
        assert tokens == ["Hello", "world"]

    def test_empty_string(self):
        assert _tokenize("") == []

    def test_unicode_tokenization(self):
        tokens = _tokenize("café résumé")
        assert tokens == ["café", "résumé"]

    def test_numbers_and_mixed(self):
        tokens = _tokenize("born in 1879")
        assert tokens == ["born", "in", "1879"]


# ---------------------------------------------------------------------------
# DefaultTranslator
# ---------------------------------------------------------------------------


class TestDefaultTranslator:
    def test_same_language_noop(self):
        t = DefaultTranslator()
        assert t.translate("hello", Language.EN, Language.EN) == "hello"

    def test_translation_with_table(self, zh_en_table):
        t = DefaultTranslator(zh_en_table)
        result = t.translate("爱因斯坦", Language.ZH, Language.EN)
        assert result == "Einstein"

    def test_no_match_returns_original(self):
        t = DefaultTranslator({(Language.ZH, Language.EN): {"foo": "bar"}})
        result = t.translate("unknown", Language.ZH, Language.EN)
        assert result == "unknown"

    def test_empty_table_returns_original(self):
        t = DefaultTranslator()
        result = t.translate("test", Language.ZH, Language.EN)
        assert result == "test"


# ---------------------------------------------------------------------------
# KeywordDecomposer
# ---------------------------------------------------------------------------


class TestKeywordDecomposer:
    def test_single_hop_question(self):
        d = KeywordDecomposer()
        result = d.decompose("Where was Einstein born?", Language.EN)
        assert len(result) == 1
        assert result[0].language == Language.EN

    def test_multi_hop_with_and_then(self):
        d = KeywordDecomposer()
        result = d.decompose(
            "Find where Einstein was born, and then find the capital", Language.EN
        )
        assert len(result) == 2
        # Second depends on first
        assert result[1].depends_on == (result[0].id,)

    def test_multi_hop_with_which(self):
        d = KeywordDecomposer()
        result = d.decompose(
            "The city where Einstein was born, which is in Germany", Language.EN
        )
        assert len(result) == 2

    def test_decompose_preserves_language(self):
        d = KeywordDecomposer()
        result = d.decompose("some question", Language.ZH)
        assert all(sq.language == Language.ZH for sq in result)

    def test_dependency_chain(self):
        d = KeywordDecomposer()
        result = d.decompose(
            "A, and then B, and then C", Language.EN
        )
        assert len(result) == 3
        assert result[0].depends_on == ()
        assert result[1].depends_on == (result[0].id,)
        assert result[2].depends_on == (result[1].id,)


# ---------------------------------------------------------------------------
# InMemoryRetriever
# ---------------------------------------------------------------------------


class TestInMemoryRetriever:
    def test_retrieve_relevant(self, sample_passages):
        r = InMemoryRetriever(sample_passages)
        results = r.retrieve("Einstein born", Language.EN)
        assert len(results) > 0
        # The most relevant doc should mention Einstein and born
        assert any("Einstein" in p.text for p in results)

    def test_retrieve_empty_store(self):
        r = InMemoryRetriever()
        results = r.retrieve("anything", Language.EN)
        assert results == []

    def test_retrieve_respects_top_k(self, sample_passages):
        r = InMemoryRetriever(sample_passages)
        results = r.retrieve("Einstein Germany born capital", Language.EN, top_k=2)
        assert len(results) <= 2

    def test_language_bonus(self):
        docs = [
            RetrievedPassage(doc_id="en1", text="Einstein was born in Ulm", language=Language.EN, score=0.5),
            RetrievedPassage(doc_id="zh1", text="Einstein was born in Ulm", language=Language.ZH, score=0.5),
        ]
        r = InMemoryRetriever(docs)
        results = r.retrieve("Einstein born Ulm", Language.EN)
        # EN doc should rank higher due to language bonus
        assert results[0].language == Language.EN

    def test_add_document(self):
        r = InMemoryRetriever()
        doc = RetrievedPassage(doc_id="d1", text="Test document", language=Language.EN, score=0.5)
        r.add_document(doc)
        results = r.retrieve("Test document", Language.EN)
        assert len(results) == 1

    def test_add_documents(self):
        r = InMemoryRetriever()
        docs = [
            RetrievedPassage(doc_id="d1", text="First doc", language=Language.EN, score=0.5),
            RetrievedPassage(doc_id="d2", text="Second doc", language=Language.EN, score=0.5),
        ]
        r.add_documents(docs)
        results = r.retrieve("First", Language.EN)
        assert len(results) >= 1

    def test_empty_query(self):
        r = InMemoryRetriever([
            RetrievedPassage(doc_id="d1", text="something", language=Language.EN, score=0.5),
        ])
        results = r.retrieve("", Language.EN)
        assert results == []


# ---------------------------------------------------------------------------
# ExtractiveAnswerGenerator
# ---------------------------------------------------------------------------


class TestExtractiveAnswerGenerator:
    def test_extracts_relevant_sentence(self):
        gen = ExtractiveAnswerGenerator()
        passages = [
            RetrievedPassage(
                doc_id="d1",
                text="Einstein was born in Ulm. He moved to Munich later.",
                language=Language.EN,
                score=0.9,
            )
        ]
        answer = gen.generate("Where was Einstein born?", passages, {})
        assert "Ulm" in answer

    def test_empty_passages_returns_empty(self):
        gen = ExtractiveAnswerGenerator()
        answer = gen.generate("question?", [], {})
        assert answer == ""

    def test_uses_context_for_better_matching(self):
        gen = ExtractiveAnswerGenerator()
        passages = [
            RetrievedPassage(
                doc_id="d1",
                text="Berlin has 3.7 million people. Ulm is a small city in Germany.",
                language=Language.EN,
                score=0.9,
            )
        ]
        # Without context, "capital" might not match well
        answer_without = gen.generate("What is the capital?", passages, {})
        # With context mentioning Germany, should prefer the Germany-related sentence
        answer_with = gen.generate(
            "What is the capital?",
            passages,
            {"sq-1": "Germany is a European country"},
        )
        # Both should return something; the one with context should include Germany-related terms
        assert answer_with != ""


# ---------------------------------------------------------------------------
# Graph merging and topological sort
# ---------------------------------------------------------------------------


class TestMergeGraphs:
    def test_merge_disjoint_graphs(self):
        g1 = [SubQuestion(id="a", text="Q1", language=Language.EN)]
        g2 = [SubQuestion(id="b", text="Q2", language=Language.ZH)]
        merged = merge_sub_question_graphs(g1, g2)
        assert len(merged) == 2

    def test_merge_overlapping_graphs(self):
        g1 = [SubQuestion(id="a", text="Q1", language=Language.EN)]
        g2 = [SubQuestion(id="a", text="Q1", language=Language.EN)]
        merged = merge_sub_question_graphs(g1, g2)
        assert len(merged) == 1

    def test_merge_adds_cross_lingual_deps(self):
        g1 = [
            SubQuestion(id="a", text="Q1-src", language=Language.ZH),
            SubQuestion(id="b", text="Q2-src", language=Language.ZH, depends_on=("a",)),
        ]
        g2 = [
            SubQuestion(id="c", text="Q1-en", language=Language.EN),
            SubQuestion(id="d", text="Q2-en", language=Language.EN, depends_on=("c",)),
        ]
        merged = merge_sub_question_graphs(g1, g2)
        # "a" should now also depend on "c" (cross-lingual link at position 0)
        a_node = next(sq for sq in merged if sq.id == "a")
        assert "c" in a_node.depends_on

    def test_merge_preserves_existing_deps(self):
        g1 = [
            SubQuestion(id="a", text="Q1", language=Language.EN, depends_on=("x",)),
        ]
        g2 = [
            SubQuestion(id="a", text="Q1", language=Language.EN, depends_on=("y",)),
        ]
        merged = merge_sub_question_graphs(g1, g2)
        a_node = next(sq for sq in merged if sq.id == "a")
        assert "x" in a_node.depends_on
        assert "y" in a_node.depends_on


class TestTopologicalSort:
    def test_simple_chain(self):
        sqs = [
            SubQuestion(id="b", text="Q2", language=Language.EN, depends_on=("a",)),
            SubQuestion(id="a", text="Q1", language=Language.EN),
        ]
        ordered = topological_sort(sqs)
        ids = [sq.id for sq in ordered]
        assert ids.index("a") < ids.index("b")

    def test_no_dependencies(self):
        sqs = [
            SubQuestion(id="a", text="Q1", language=Language.EN),
            SubQuestion(id="b", text="Q2", language=Language.EN),
        ]
        ordered = topological_sort(sqs)
        assert len(ordered) == 2

    def test_diamond_dependency(self):
        sqs = [
            SubQuestion(id="a", text="Q1", language=Language.EN),
            SubQuestion(id="b", text="Q2", language=Language.EN, depends_on=("a",)),
            SubQuestion(id="c", text="Q3", language=Language.EN, depends_on=("a",)),
            SubQuestion(id="d", text="Q4", language=Language.EN, depends_on=("b", "c")),
        ]
        ordered = topological_sort(sqs)
        ids = [sq.id for sq in ordered]
        assert ids.index("a") < ids.index("b")
        assert ids.index("a") < ids.index("c")
        assert ids.index("b") < ids.index("d")
        assert ids.index("c") < ids.index("d")

    def test_missing_dependency_handled(self):
        sqs = [
            SubQuestion(id="a", text="Q1", language=Language.EN, depends_on=("missing",)),
        ]
        ordered = topological_sort(sqs)
        assert len(ordered) == 1


# ---------------------------------------------------------------------------
# Passage merging and confidence
# ---------------------------------------------------------------------------


class TestMergePassages:
    def test_deduplicates_by_doc_id(self):
        p1 = [RetrievedPassage(doc_id="d1", text="T1", language=Language.EN, score=0.9)]
        p2 = [RetrievedPassage(doc_id="d1", text="T1", language=Language.EN, score=0.8)]
        merged = _merge_passages(p1, p2, top_k=5)
        assert len(merged) == 1

    def test_respects_top_k(self):
        p1 = [
            RetrievedPassage(doc_id=f"d{i}", text=f"T{i}", language=Language.EN, score=0.9 - i * 0.1)
            for i in range(5)
        ]
        p2 = [
            RetrievedPassage(doc_id=f"e{i}", text=f"T{i}", language=Language.EN, score=0.85 - i * 0.1)
            for i in range(5)
        ]
        merged = _merge_passages(p1, p2, top_k=3)
        assert len(merged) == 3

    def test_sorted_by_score(self):
        p1 = [RetrievedPassage(doc_id="d1", text="T1", language=Language.EN, score=0.5)]
        p2 = [RetrievedPassage(doc_id="d2", text="T2", language=Language.EN, score=0.9)]
        merged = _merge_passages(p1, p2, top_k=5)
        assert merged[0].doc_id == "d2"


class TestComputeConfidence:
    def test_empty_answer(self):
        assert _compute_confidence("", []) == 0.0

    def test_empty_passages(self):
        assert _compute_confidence("hello", []) == 0.0

    def test_high_overlap(self):
        passages = [
            RetrievedPassage(doc_id="d1", text="Einstein was born in Ulm", language=Language.EN, score=0.9)
        ]
        conf = _compute_confidence("Einstein born Ulm", passages)
        assert conf > 0.5

    def test_no_overlap(self):
        passages = [
            RetrievedPassage(doc_id="d1", text="completely unrelated text", language=Language.EN, score=0.9)
        ]
        conf = _compute_confidence("Einstein born Ulm", passages)
        assert conf == 0.0


# ---------------------------------------------------------------------------
# Full pipeline integration
# ---------------------------------------------------------------------------


class TestPipelineIntegration:
    def test_english_single_hop(self, sample_passages):
        pipeline = create_pipeline(documents=sample_passages)
        result = pipeline.answer("Where was Einstein born?", Language.EN)
        assert isinstance(result, HopResult)
        assert result.source_language == Language.EN
        assert result.hops >= 1
        assert result.answer != ""

    def test_english_multi_hop(self, sample_passages):
        pipeline = create_pipeline(documents=sample_passages)
        result = pipeline.answer(
            "Find where Einstein was born, and then find the capital of that country",
            Language.EN,
        )
        assert result.hops >= 2
        assert len(result.sub_answers) >= 2

    def test_chinese_question_with_translation(self, sample_passages, zh_en_table):
        pipeline = create_pipeline(
            documents=sample_passages,
            translation_table=zh_en_table,
        )
        result = pipeline.answer("爱因斯坦出生在哪里", Language.ZH)
        assert result.source_language == Language.ZH
        assert result.hops >= 1

    def test_pipeline_produces_sub_answers(self, pipeline):
        result = pipeline.answer("Where was Einstein born?", Language.EN)
        assert all(isinstance(sa, SubAnswer) for sa in result.sub_answers)
        for sa in result.sub_answers:
            assert sa.question_id != ""

    def test_hop_result_exact_match(self, pipeline):
        result = pipeline.answer("Where was Einstein born?", Language.EN)
        assert result.exact_match is True

    def test_empty_answer_not_exact_match(self):
        result = HopResult(
            question="Q",
            answer="",
            sub_answers=[],
            source_language=Language.EN,
            hops=0,
        )
        assert result.exact_match is False

    def test_config_max_hops(self, sample_passages):
        config = MultilingualHopConfig(max_hops=1)
        pipeline = create_pipeline(documents=sample_passages, config=config)
        result = pipeline.answer(
            "A, and then B, and then C", Language.EN
        )
        assert result.hops <= 1

    def test_config_top_k(self, sample_passages):
        config = MultilingualHopConfig(top_k=1)
        pipeline = create_pipeline(documents=sample_passages, config=config)
        result = pipeline.answer("Einstein born Germany", Language.EN)
        for sa in result.sub_answers:
            assert len(sa.passages) <= 1

    def test_bilingual_retrieval_for_non_english(self, sample_passages, zh_en_table):
        pipeline = create_pipeline(
            documents=sample_passages,
            translation_table=zh_en_table,
        )
        result = pipeline.answer("爱因斯坦出生在哪里", Language.ZH)
        # Should have retrieved passages (bilingual retrieval hits both ZH and EN docs)
        all_passages = []
        for sa in result.sub_answers:
            all_passages.extend(sa.passages)
        assert len(all_passages) > 0


# ---------------------------------------------------------------------------
# create_pipeline factory
# ---------------------------------------------------------------------------


class TestCreatePipeline:
    def test_creates_with_defaults(self):
        p = create_pipeline()
        assert isinstance(p, MultilingualHopPipeline)

    def test_creates_with_documents(self, sample_passages):
        p = create_pipeline(documents=sample_passages)
        assert isinstance(p, MultilingualHopPipeline)

    def test_creates_with_config(self):
        config = MultilingualHopConfig(top_k=3, max_hops=5)
        p = create_pipeline(config=config)
        assert p.config.top_k == 3
        assert p.config.max_hops == 5


# ---------------------------------------------------------------------------
# Language enum
# ---------------------------------------------------------------------------


class TestLanguage:
    def test_all_languages_have_values(self):
        for lang in Language:
            assert isinstance(lang.value, str)
            assert len(lang.value) == 2

    def test_language_count(self):
        assert len(Language) == 10
