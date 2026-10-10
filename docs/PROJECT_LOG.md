# Forensic AI R&D - Project Log

This log records the chronological development of the local forensic AI research platform.

The project began as an investigation into local LLM and RAG workflows for forensic evidence and has progressively evolved into an evidence analysis platform combining ingestion, search, entity analysis, relationship discovery, temporal analysis, and timeline reconstruction.

This document was reconstructed from development records and project outputs on 2026-10-10. New work should be recorded as it occurs.

---

## 1. Initial Project Direction

### Goal

Develop a local AI-assisted forensic investigation system capable of:

- ingesting forensic evidence;
- preserving evidence integrity and provenance;
- searching documents semantically and exactly;
- identifying people, organizations, locations, devices, technologies, and other entities;
- discovering associations between entities;
- identifying temporal information;
- creating evidence-backed timelines;
- supporting investigators without presenting unsupported conclusions.

### Core Principle

The AI system assists an investigator. It must not convert uncertain evidence into facts or conclusions.

---

## 2. PST Investigation

Initial work focused on direct PST ingestion.

Implemented:

- PST signature validation;
- SHA-256 hashing;
- root-folder inspection;
- safe folder traversal;
- command-line PST reader.

Environment:

- Python 3.12.10
- libpff-python-windows 20231205

A fake PST test file was correctly rejected because it did not contain a valid PFF signature.

A valid sample PST was later successfully opened and inspected.

PST ingestion was temporarily deprioritized while the broader forensic document analysis pipeline was developed.

---

## 3. Document Ingestion

The project expanded to PDF and DOCX evidence.

Current searchable corpus:

- 91 documents
- 84 PDF
- 7 DOCX

PDF processing:

- 84 / 84 successfully processed
- 2,020 pages
- 1,773 native-text pages
- 247 OCR-routed pages
- 0 failed documents

The ingestion system preserves:

- file name;
- relative path;
- file type;
- SHA-256 hash;
- page or paragraph location;
- extracted text;
- extraction method.

DOCX documents use paragraph/block traceability rather than artificial page numbers.

---

## 4. Search and RAG

A combined semantic index was created.

Corpus index:

- 91 documents
- 6,655 chunks
- 5,568 PDF chunks
- 1,087 DOCX chunks

Embedding model:

- all-MiniLM-L6-v2

Search capabilities include:

- semantic search;
- keyword search;
- strict quoted phrase search;
- hybrid retrieval;
- cross-encoder reranking.

A local RAG workflow was also developed using Qwen3-4B GGUF through llama.cpp.

RAG responses require source traceability and citation validation.

---

## 5. Entity Extraction

The first entity extraction pipeline used spaCy.

Initial testing showed useful extraction but also several classification errors.

Examples included technical terms or companies being classified as people or locations.

GLiNER was evaluated as a second validation layer.

A targeted 58-case comparison took approximately:

- 12.62 seconds total
- 0.22 seconds per case

The final architecture became:

spaCy candidate generation
→ regex extraction
→ GLiNER validation
→ forensic/domain vocabulary
→ conservative validation

---

## 6. Full Entity Analysis

Full corpus results:

- 91 documents completed
- 0 failures
- 31,675 raw entity occurrences
- 18,625 searchable occurrences
- 1,460 boilerplate occurrences
- 17,165 relationship-safe occurrences

Validation statuses:

- accepted: 2,062
- confirmed: 11,234
- corrected: 5,329
- review: 1,896
- unverified: 11,154

A distinction was introduced between:

- searchable entities;
- relationship-safe entities.

This allows potentially useful data to remain searchable without automatically allowing it to influence relationship analysis.

---

## 7. Boilerplate Detection

Repeated structured identifiers were discovered in document headers and footers.

Examples included repeated:

- email addresses;
- URLs;
- telephone numbers.

These values were legitimate evidence text but appeared hundreds of times due to reporting-service boilerplate.

A boilerplate detector was introduced.

After detection:

- searchable occurrences remained preserved;
- 1,460 occurrences were marked as boilerplate;
- boilerplate was excluded from relationship construction.

---

## 8. Entity Store

A centralized entity store was built.

Initial entity store:

- 4,427 unique entities
- 4,419 unique relationship-safe entities

The store preserves:

- stable entity ID;
- canonical value;
- normalized value;
- entity type;
- source occurrences;
- documents;
- hashes;
- sentence context;
- relationship usability.

---

## 9. Entity Normalization

Conservative entity normalization was introduced to merge only clearly equivalent values.

During development, an important bug was discovered.

An early normalization implementation reduced searchable occurrences from:

18,625 → 16,672

This indicated that occurrences were being silently removed during deduplication.

The implementation was replaced.

Final normalization results:

- source searchable occurrences: 18,625
- intentionally rejected occurrences: 39
- normalized searchable occurrences: 18,586
- relationship-safe occurrences: 17,126
- source unique entities: 4,427
- normalized unique entities: 4,410
- relationship-safe unique entities: 4,402

All source occurrences are now preserved unless explicitly rejected.

---

## 10. Relationship Discovery

Relationship Discovery v1 was implemented using same-sentence entity co-occurrence.

No semantic relationship is automatically assumed.

The relationship type is:

CO_OCCURS_WITH

Initial results:

- 8,167 entity-containing sentence contexts
- 2,611 contexts containing two or more entities
- 5,556 single-entity contexts
- 4,337 unique relationships

Important rule:

Co-occurrence indicates an evidence-backed association, not causation or a confirmed real-world relationship.

---

## 11. Duplicate-Aware Relationship Evidence

Testing showed that multiple documents could contain identical evidence statements.

Document count therefore could not safely be treated as independent evidence count.

Evidence fingerprinting was introduced.

Relationship evidence results:

- 6,273 raw evidence occurrences
- 5,837 unique evidence statements
- 436 duplicate evidence occurrences
- 4,337 unique relationships

Both raw evidence and independent evidence counts are preserved.

---

## 12. Temporal Analysis

Date information was identified as an important investigative requirement during discussion with the on-site supervisor.

A dedicated temporal layer was introduced rather than simply adding DATE entities to the normal relationship graph.

Initial temporal analysis:

- 907 unique DATE entities
- 3,566 DATE occurrences

First parser:

- 437 normalized unique values
- 67 relative values
- 403 review values

After parser improvements:

- 3,333 recognized temporal occurrences
- 2,360 chronologically usable occurrences

Unique temporal classifications:

- ABSOLUTE_DATE: 332
- ABSOLUTE_DATETIME: 3
- DATE_RANGE: 11
- MONTH_REFERENCE: 11
- MONTH_YEAR: 113
- PARTIAL_DATE: 105
- RECURRING_TIME: 2
- REFERENCE_DATE: 4
- RELATIVE_DATE: 59
- REVIEW: 183
- SEASONAL_REFERENCE: 6
- TIME_ONLY: 6
- WEEKDAY_REFERENCE: 8
- YEAR: 64

Uncertain or malformed dates remain in REVIEW rather than being forced into the timeline.

---

## 13. Timeline Builder

An evidence-backed timeline builder was implemented.

Only chronologically usable dates and relationship-safe entities appearing in the same sentence are linked.

Results:

- 2,360 chronological occurrences considered
- 1,318 linked temporal occurrences
- 1,042 unlinked temporal occurrences
- 1,318 raw timeline events
- 1,053 unique timeline events
- 265 duplicate timeline occurrences

Linked entity occurrences included:

- PERSON: 808
- ORGANIZATION: 785
- LOCATION: 498
- LEGAL_INSTITUTION: 115
- TELECOMMUNICATIONS_COMPANY: 108
- LAW_ENFORCEMENT_AGENCY: 76
- TECHNOLOGY: 41
- DEVICE: 24
- TELECOMMUNICATIONS_DATA: 17
- FORENSIC_SOFTWARE: 15

A timeline search interface was then created to retrieve dated evidence associated with a specific entity.

---

## 14. Current Stage

The project currently supports:

Evidence
→ integrity hashing
→ document ingestion
→ OCR
→ search
→ RAG
→ entity extraction
→ entity validation
→ entity normalization
→ entity search
→ relationship discovery
→ duplicate-aware evidence analysis
→ temporal normalization
→ timeline construction
→ timeline search

The next research area is targeted entity cleanup and disambiguation before introducing more specific semantic relationship labels.

Current examples requiring further investigation include ambiguity between:

- a company and its software product;
- person versus organization/location names;
- shortened names versus complete names.

---

## Documentation Rule Going Forward

Whenever a significant experiment, problem, fix, architectural decision, or measurable result occurs, it should be recorded in the appropriate file under docs/.

The documentation itself is considered part of the research output.
