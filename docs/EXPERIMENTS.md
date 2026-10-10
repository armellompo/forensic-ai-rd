# Forensic AI R&D - Experiments and Evaluation

This file records experiments, measurements, comparisons, and conclusions.

---

## Experiment 1 - spaCy Entity Extraction

### Goal

Determine whether a standard English NER model was sufficient for forensic documents.

### Result

spaCy successfully found many people, organizations, dates, and locations.

However, technical and forensic terminology was frequently misclassified.

### Conclusion

spaCy is useful as a candidate generator but insufficient as the sole validation system.

---

## Experiment 2 - GLiNER Validation

### Goal

Test whether zero-shot entity classification improved specialized forensic entity typing.

### Test

58 targeted cases.

### Performance

12.62 seconds total
approximately 0.22 seconds per case

### Improvements Observed

GLiNER improved classification of terms including:

- forensic software;
- telecommunications companies;
- law enforcement agencies;
- devices;
- telecommunications data;
- technology.

### Conclusion

Use spaCy for broad candidate generation and GLiNER as a validation/correction layer.

---

## Experiment 3 - Full Corpus Entity Analysis

### Dataset

91 documents:

- 84 PDF
- 7 DOCX

### Results

Raw entities: 31,675

Searchable: 18,625

Relationship-safe: 17,165

Boilerplate: 1,460

Searchable percentage: 58.8%

Relationship-safe percentage: 54.19%

### Conclusion

A substantial amount of raw NER output requires validation before analytical use.

---

## Experiment 4 - Boilerplate Detection

### Observation

Three structured identifiers appeared repeatedly across 189 locations in one document.

### Risk

Repeated headers could dominate relationship statistics.

### Change

Boilerplate detection was added.

### Result

The affected values remained searchable but were excluded from relationship analysis.

---

## Experiment 5 - Entity Normalization Integrity

### Before

Source searchable occurrences:

18,625

Early normalized occurrences:

16,672

### Observation

Too many occurrences had disappeared.

### Change

Occurrence-level deduplication was removed.

### After

Normalized searchable occurrences:

18,586

Explicitly rejected occurrences:

39

Equation:

18,625 - 39 = 18,586

### Conclusion

The revised implementation preserves forensic provenance correctly.

---

## Experiment 6 - Relationship Discovery v1

### Method

Create entity pairs when relationship-safe entities occur in the same sentence.

### Results

Sentence contexts:

8,167

Contexts with at least two entities:

2,611

Single-entity contexts:

5,556

Unique relationships:

4,337

### Conclusion

Same-sentence co-occurrence provides a conservative starting graph.

---

## Experiment 7 - Relationship Evidence Deduplication

### Question

Does document count overestimate relationship strength because of duplicated evidence?

### Example Observation

One relationship contained:

4 sentence occurrences
4 documents
3 unique evidence statements

Another contained:

2 sentence occurrences
2 documents
1 unique evidence statement

### Full Results

Raw evidence:

6,273

Unique evidence:

5,837

Duplicate occurrences:

436

### Conclusion

Unique evidence count should be used alongside raw support and document count.

---

## Experiment 8 - Temporal Normalization v1

### Input

907 unique DATE entities
3,566 DATE occurrences

### First Result

Normalized: 437
Relative: 67
Review: 403

### Observation

Many review values were legitimate dates written in unsupported formats.

---

## Experiment 9 - Temporal Parser Expansion

### Added Support

- ordinal dates;
- embedded full dates;
- date-times;
- month-year;
- YYYY-MM;
- weekday references;
- time-only expressions;
- contextual temporal expressions.

### Result

Recognized temporal occurrences:

3,333

Chronologically usable occurrences:

2,360

Review unique values:

183

### Conclusion

The remaining review set contains enough malformed, incomplete, ambiguous, and context-dependent values that additional aggressive parsing would increase false precision.

---

## Experiment 10 - Timeline Construction

### Method

Link chronologically usable temporal occurrences to relationship-safe entities occurring in the same sentence.

### Results

Chronological occurrences considered:

2,360

Linked occurrences:

1,318

Unlinked occurrences:

1,042

Raw timeline events:

1,318

Unique timeline events:

1,053

Duplicate timeline occurrences:

265

### Conclusion

More than one thousand unique evidence-backed temporal events can already be reconstructed conservatively from the current corpus.

---

## Experiment 11 - Initial Entity Timeline Search

### Query

ZetX

### Result

Two evidence-backed events were found for 2014.

One statement described leaving a police department and starting ZETX.

Another described leaving Gilbert and starting a company called ZETX.

### Observation

The timeline worked correctly but exposed entity classification ambiguity:

- bare ZETX is currently classified as FORENSIC_SOFTWARE even where evidence refers to a company;
- Gilbert is currently classified as PERSON in a context where that classification may be incorrect.

### Conclusion

Timeline analysis is now useful not only for investigators but also as an error-analysis tool for improving entity normalization.

### Next Experiment

Inspect ZETX, Gilbert, and Ray occurrence contexts before introducing targeted entity disambiguation.
