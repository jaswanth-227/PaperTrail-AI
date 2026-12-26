# Integrated Research Discovery Pipeline — Test Report

**Status:** SUCCESSFUL  
**Date:** 14 December 2026  
**Module:** `research/unified_search.py`

## 1. Objective

To verify the integrated research discovery pipeline using OpenAlex, Semantic Scholar, arXiv, keyword-based relevance scoring, and Cohere semantic reranking.

## 2. Test Query

`Deep learning based road extraction from satellite imagery`

## 3. Execution Results

| Metric | Result |
|---|---:|
| OpenAlex papers retrieved | 10 |
| Semantic Scholar papers retrieved | 10 |
| arXiv papers retrieved | 10 |
| Total papers retrieved | 30 |
| Unique papers | 26 |
| Duplicates removed | 4 |
| Keyword-relevant papers | 22 |
| Filtered out | 4 |
| Final papers returned | 10 |

**Minimum keyword relevance threshold:** 45.0

**Cohere semantic reranking:** Enabled and successful.

## 4. Top Results

| Rank | Paper | Semantic Score |
|---|---|---:|
| 1 | GeoLinkNet | 0.8746 |
| 2 | Towards Accurate and Scalable Road Extraction | 0.8744 |
| 3 | A Comprehensive Satellite Review | 0.8678 |
| 4 | Satellite Image-Based Road Network Extraction | 0.8675 |
| 5 | DA-RoadNet | 0.8674 |

## 5. Verified Components

- OpenAlex integration
- Semantic Scholar integration
- arXiv integration
- Unified metadata standardization
- Duplicate detection and merging
- Keyword and phrase relevance scoring
- Relevance threshold filtering
- Cohere semantic reranking
- Final ranked-paper output

## 6. Conclusion

The integrated research discovery pipeline executed successfully. It retrieved papers from all three sources, removed duplicate records, filtered papers using keyword relevance, and applied Cohere semantic reranking to return the final 10 papers.

**Overall Result: SUCCESSFUL**

*Note: This report records the observed test output. It does not independently verify the accuracy of every publication's metadata or relevance.*