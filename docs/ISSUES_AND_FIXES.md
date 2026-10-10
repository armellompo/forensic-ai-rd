# Forensic AI R&D - Issues and Fixes

This document records important technical problems, their impact, investigation, and resolution.

---

## Issue 1 - Invalid PST Input

### Problem

An early PST test failed during ingestion.

### Observation

The file did not contain the expected PFF/PST signature.

### Resolution

PST signature validation was added before parsing.

### Result

Invalid or fake PST files are rejected before deeper processing.

### Lesson

Evidence format validation should occur before content extraction.

---

## Issue 2 - Requirements File Encoding

### Problem

requirements.txt was accidentally stored using UTF-16 encoding.

### Resolution

The file was converted to UTF-8.

### Lesson

Environment and dependency files should use portable text encodings.

---

## Issue 3 - Mixed Native and Scanned PDFs

### Problem

Some PDFs contained native text while others required OCR.

Running OCR on every page was inefficient and could reduce text quality.

### Resolution

A routed ingestion pipeline was implemented:

native text when usable
→ OCR only when necessary

### Result

84 PDFs and 2,020 pages were processed successfully, including 247 OCR-routed pages.

---

## Issue 4 - Entity Misclassification

### Problem

spaCy produced useful entities but incorrectly classified several forensic and technical terms.

Examples included organizations being classified as locations and technical terms being classified as people.

### Investigation

GLiNER was tested on forensic-domain entities.

### Resolution

A hybrid pipeline was adopted:

spaCy
+ regex
+ GLiNER
+ domain vocabulary
+ conservative validation

### Lesson

General-purpose NER alone is insufficient for specialized forensic evidence.

---

## Issue 5 - Repeated Boilerplate Appearing as Evidence

### Problem

Email addresses, URLs, and telephone numbers appearing in headers and footers were repeated hundreds of times.

These were legitimate extracted values but could create artificial relationships.

### Resolution

Repeated structured identifiers are marked as boilerplate when they occur across many locations.

### Result

1,460 occurrences were identified as boilerplate.

They remain searchable but are excluded from relationship construction.

### Lesson

Searchability and analytical reliability should be separate concepts.

---

## Issue 6 - Occurrence Loss During Entity Normalization

### Problem

An early normalization implementation reduced searchable occurrences from 18,625 to 16,672.

### Risk

Silent loss of evidence occurrences is unacceptable in a forensic workflow.

### Root Cause

Occurrences were unintentionally deduplicated during entity normalization.

### Resolution

The normalization implementation was redesigned to preserve every original occurrence.

### Final Result

18,625 source searchable occurrences
- 39 explicitly rejected occurrences
= 18,586 normalized searchable occurrences

### Lesson

Entity consolidation must never silently remove provenance.

---

## Issue 7 - Duplicate Documents Inflating Relationship Strength

### Problem

The same evidence statement sometimes appeared in multiple documents.

Example:

A relationship could show support from multiple documents even though several contained the same sentence.

### Investigation

Evidence text was normalized and fingerprinted.

### Resolution

Relationship records now distinguish:

- raw evidence occurrences;
- unique evidence statements;
- duplicate evidence occurrences.

### Result

6,273 raw relationship evidence occurrences
5,837 unique evidence statements
436 duplicate evidence occurrences

### Lesson

Document count is not equivalent to independent evidence count.

---

## Issue 8 - Relationship Semantics

### Problem

Two entities appearing together does not prove a specific real-world relationship.

### Risk

Automatically labeling relationships such as WORKED_FOR, FOUNDED, CONTACTED, or USED could overstate the evidence.

### Resolution

Relationship Discovery v1 uses only:

CO_OCCURS_WITH

Specific semantic relationships are postponed until evidence can support them reliably.

### Lesson

Forensic systems should prefer cautious associations over unsupported conclusions.

---

## Issue 9 - Date Parser Initially Rejected Many Real Dates

### Problem

The first temporal parser sent 403 of 907 unique DATE entities to review.

Many were genuine temporal expressions such as ordinal dates, embedded dates, date-times, and month-year values.

### Resolution

Additional parsers were added for:

- ordinal dates;
- numeric date-times;
- embedded dates;
- YYYY-MM;
- day-month-year;
- month references;
- weekdays;
- time-only expressions;
- contextual date references.

### Result

Review entities decreased:

403 → 183

Recognized temporal occurrences:

3,333

Chronologically usable occurrences:

2,360

### Lesson

Recognizing temporal language and safely positioning it on a timeline are separate problems.

---

## Issue 10 - Malformed and Ambiguous Dates

### Problem

Remaining DATE candidates include values such as:

- invalid numeric dates;
- OCR corruption;
- incomplete dates;
- vague temporal references;
- citation years;
- approximate periods.

### Resolution

These remain in REVIEW.

### Lesson

The system should prefer uncertainty over false precision.

---

## Issue 11 - Duplicate Timeline Events

### Problem

The same dated statement may appear in duplicated or overlapping documents.

### Resolution

Timeline events use evidence fingerprints while preserving every raw occurrence.

### Result

1,318 raw timeline events
1,053 unique events
265 duplicate occurrences

---

## Current Open Issue - Entity Ambiguity

Examples remain where context may distinguish:

- company versus software;
- person versus organization;
- person versus location;
- shortened names versus full names.

Examples currently under investigation include ZETX, Ray, and Gilbert.

### Status

Open.

### Planned Approach

Inspect occurrence context before introducing targeted normalization or disambiguation rules.
