# Forensic AI R&D - Architectural and Research Decisions

This document records important design decisions and the reasoning behind them.

---

## Decision 1 - Preserve Evidence Provenance

Every important analytical output should remain traceable to the original evidence.

Required provenance includes where available:

- relative path;
- file type;
- SHA-256;
- page or paragraph;
- sentence/context;
- extraction method.

Reason:

Investigative AI output without traceability cannot be independently verified.

---

## Decision 2 - Never Silently Delete Evidence Occurrences

Normalization may change how entities are represented, but original occurrences must remain preserved.

Explicit rejection must be measurable and auditable.

---

## Decision 3 - Searchable Does Not Mean Relationship-Safe

Some values may still be useful to investigators even if they are too noisy for relationship analysis.

The system therefore maintains separate concepts:

- searchable;
- relationship-safe;
- boilerplate;
- review/unverified.

---

## Decision 4 - Case Facts Stay in RAG

Case-specific facts should not be trained into the language model.

Evidence remains external and retrievable.

Fine-tuning, if performed later, should teach:

- forensic terminology;
- behavior;
- caution;
- reporting style;
- evidence handling.

It should not memorize individual case facts.

---

## Decision 5 - Use Local Processing Where Practical

Forensic evidence should remain local whenever possible.

Current local components include:

- ingestion;
- hashing;
- OCR;
- semantic search;
- entity analysis;
- relationship analysis;
- temporal analysis;
- local LLM inference.

---

## Decision 6 - Use a Replaceable LLM

Qwen3-4B is currently a baseline model, not a permanent dependency.

The surrounding forensic architecture should remain model-independent.

---

## Decision 7 - Conservative Entity Normalization

Only clearly equivalent entities should be automatically merged.

Potential aliases such as:

Joe
Joseph
J. Nicholls

should not be automatically treated as the same person without evidence.

---

## Decision 8 - No LLM-Generated Relationship Facts in v1

The first relationship graph uses deterministic evidence co-occurrence.

Relationship type:

CO_OCCURS_WITH

The LLM does not invent semantic links.

---

## Decision 9 - Same-Sentence Relationships First

Relationship v1 requires entities to occur in the same sentence.

This is intentionally stricter than document-level co-occurrence.

Broader relationships can be evaluated later.

---

## Decision 10 - Boilerplate Is Preserved but Excluded From Relationships

Repeated headers/footers remain searchable.

They are excluded from relationship construction to prevent artificial graph connections.

---

## Decision 11 - Relationship Strength Uses Independent Evidence

Raw document count can be misleading when evidence is duplicated.

Relationship analysis therefore stores:

- raw occurrences;
- unique evidence;
- duplicate evidence.

Unique evidence is more important for ranking.

---

## Decision 12 - Dates Require a Dedicated Temporal Layer

DATE entities are not treated like ordinary graph entities.

Temporal analysis distinguishes:

- recognized temporal expressions;
- chronologically usable expressions;
- relative expressions;
- review values.

---

## Decision 13 - Do Not Force Uncertain Dates Onto a Timeline

Examples such as:

- Friday
- early 2020
- the 31st
- malformed OCR dates

may still be temporal information but are not automatically assigned an exact chronological position.

---

## Decision 14 - Timeline v1 Uses Same-Sentence Evidence

A timeline date is linked only to relationship-safe entities occurring in the same sentence.

This provides a conservative evidence-backed temporal association.

---

## Decision 15 - Preserve Duplicate Timeline Evidence

Duplicate evidence is identified but not deleted.

The system keeps:

- every raw occurrence;
- grouped unique timeline events;
- duplicate occurrence counts.

---

## Decision 16 - AI Output Must Use Investigative Language

Preferred wording includes:

- appears with;
- co-occurs with;
- associated in retrieved evidence;
- supported by X unique evidence statements;
- potential investigative lead.

Avoid unsupported wording such as:

- proves;
- caused;
- definitely connected;
- worked for;
- contacted;

unless those claims are explicitly supported by the evidence.

---

## Decision 17 - Documentation Is Part of the Research

Important failures, experiments, metrics, and design changes should be documented continuously.

The research process itself may later support:

- internship reports;
- technical portfolio material;
- internal company documentation;
- conference submissions;
- research papers.

---

## Decision 18 - Introduce Occurrence-Level Entity Disambiguation

Entity normalization alone is not sufficient for ambiguous surface forms.

A dedicated disambiguation layer now runs after normalization and before relationship or temporal analysis.

Pipeline:

Entity extraction
→ validation
→ normalization
→ occurrence-level disambiguation
→ relationships
→ temporal analysis
→ timelines

The disambiguation stage must preserve all source occurrences and relationship-safe flags.

Context-sensitive corrections are allowed only when supported by clear evidence patterns.

---

## Decision 19 - Separate Searchability From Relationship Usefulness

An entity occurrence may remain part of the forensic evidence corpus while being excluded from relationship generation.

Relationship exclusion must not delete, hide, or alter the original evidence occurrence.

Examples:

- standalone transcript honorifics such as MR;
- repeated transcript-provider boilerplate such as Laws Reporting, Inc.

The relationship-ready entity store is therefore a derived analytical representation rather than a replacement for the searchable forensic entity store.
