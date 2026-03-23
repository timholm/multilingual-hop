# multilingual-hop

**Language:** python
**Source:** https://arxiv.org/abs/2603.19097
**Estimated lines:** 280

## Problem

RAG systems fail on multilingual multi-hop questions due to over-reliance on English-centric semantic understanding.

## Solution

A multilingual RAG framework implementing DaPT's dual-path approach: generates sub-question graphs in parallel for both the source language and English translation, merges them, then uses bilingual retrieval to solve sub-questions sequentially. Achieves 18.3% EM improvement on challenging benchmarks. Enterprise teams serving global markets with multilingual knowledge bases buy this.

## Expected Files

["multilingual_hop.py","test_multilingual_hop.py","README.md"]
