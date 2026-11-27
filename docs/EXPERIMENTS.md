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

---

## Experiment 12 - Context-Aware Entity Disambiguation

### Motivation

Relationship and timeline analysis exposed entities whose interpretation depended on context.

### Target Cases

ZETX

Gilbert

Ray

### Results

Input entities:

4,410

Output entities:

4,402

Input occurrences:

18,586

Output occurrences:

18,586

Relationship-safe occurrences before:

17,126

Relationship-safe occurrences after:

17,126

Changed occurrences:

62

Type corrections:

59

Canonical-value corrections:

59

Integrity:

PASS

### Rule Activity

GILBERT_CONTEXT_LOCATION: 2

GILBERT_CONTEXT_POLICE: 2

GILBERT_PD_ALIAS: 9

RAY_PERSON_CORRECTION: 3

ZETX_COMPANY: 51

ZETX_TRAX_SOFTWARE: 3

### Conclusion

Occurrence-level contextual disambiguation corrected ambiguous entity classifications without losing forensic provenance.

This stage is now suitable to become the authoritative entity source for downstream relationship and timeline analysis.

---

## Experiment 13 - Downstream Validation After Entity Disambiguation

### Goal

Determine whether occurrence-level entity disambiguation changes entity interpretation without losing downstream relationship or temporal evidence.

### Relationship Results

Sentence contexts: 8,167

Multi-entity contexts: 2,611

Unique relationships: 4,337

Raw relationship evidence: 6,273

Unique relationship evidence: 5,837

Duplicate relationship evidence: 436

### Timeline Results

Chronological occurrences considered: 2,360

Linked temporal occurrences: 1,318

Raw timeline events: 1,318

Unique timeline events: 1,053

Duplicate timeline occurrences: 265

### Qualitative Improvement

ZETX is now represented as:

ZetX, Inc. - ORGANIZATION

while:

ZetX Trax - FORENSIC_SOFTWARE

remains separate.

The 2014 timeline evidence now links:

Gilbert Police Department - LAW_ENFORCEMENT_AGENCY

with:

ZetX, Inc. - ORGANIZATION

instead of the previous incorrect PERSON and FORENSIC_SOFTWARE classifications.

### Conclusion

Entity disambiguation improved semantic quality while preserving relationship and timeline evidence counts.

---

## Experiment 14 - Relationship-Quality Filtering

### Goal

Determine whether known low-value entity occurrences can be excluded from relationship generation without deleting searchable forensic evidence or substantially reducing useful graph coverage.

### Filtered Entity Patterns

MR

- identified as a standalone honorific extracted from transcript speaker labels;
- retained in searchable evidence;
- excluded from relationship analysis.

Laws Reporting, Inc.

- correctly classified as ORGANIZATION;
- identified as repeated transcript-provider header/footer boilerplate;
- retained in searchable evidence;
- excluded from relationship analysis.

### Integrity

Input occurrences: 18,586

Output occurrences: 18,586

Input relationship-safe occurrences: 17,126

Output relationship-safe occurrences: 16,541

Newly excluded occurrences: 585

Occurrence integrity: PASS

Relationship reconciliation: PASS

### Relationship Graph Comparison

Before filtering:

- Sentence contexts: 8,167
- Multi-entity contexts: 2,611
- Unique relationships: 4,337
- Raw evidence occurrences: 6,273
- Unique evidence statements: 5,837
- Duplicate evidence occurrences: 436

After filtering:

- Sentence contexts: 7,924
- Multi-entity contexts: 2,388
- Unique relationships: 4,270
- Raw evidence occurrences: 5,997
- Unique evidence statements: 5,655
- Duplicate evidence occurrences: 342

### Observed Effect

Unique relationships decreased by only 67 while duplicate evidence occurrences decreased by 94.

The filtering therefore removed a disproportionate amount of repetitive evidence while preserving most relationship coverage.

ZetX retained 18 meaningful associations after filtering.

MR retained searchable evidence but produced zero relationships.

Laws Reporting, Inc. retained searchable evidence but produced zero relationships.

### Conclusion

Searchability and relationship usefulness should be modeled separately.

Low-value or boilerplate entities can remain available for forensic traceability while being prevented from producing misleading graph associations.

---

## Experiment 15 - Corpus-Wide Duplicate Audit

### Goal

Find identical files and same-text documents across documents and photos before they inflate evidence counts.

### Results

Records checked: 204

Distinct files: 203

Extra identical copies (same SHA-256): 1

Different files with the same text: 3 groups

### Observation

The same-text groups were reviewed and plain versions of the same PDFs.

### Conclusion

Duplicate files are reported, not removed: each copy keeps its own provenance.

---

## Experiment 16 - Vision-Language Photo Descriptions

### Setup

Qwen2.5-VL-7B (GGUF) through llama.cpp on the laptop's integrated GPU, with photos shrunk to 1,024 pixels.

### Results

Photos described: 100 / 100

Failures: 0

Average time: about 50 seconds per photo

A reviewer graded the first 5 descriptions: 3 fully accurate, 2 almost (a small object's position and one furniture item wrong).

### Conclusion

Descriptions are useful for search; detail errors mean they are leads, not statements of fact. The graded 30-photo random sample is Experiment 37: main subject right in 30 of 30, fully accurate in 27 of 30.

---

## Experiment 17 - Face Matching and Grouping on LFW

### Dataset

LFW: 6,000 official pairs; 3,015 photos of 62 people for grouping.

### Results at the pipeline threshold (cosine 0.363)

Accuracy: 98.8%

False match rate: 0.1%

False non-match rate: 2.4%

10-fold accuracy: 98.90% ± 0.48%

ROC AUC: 0.990

Grouping precision: 98.9%

Grouping recall: 99.4%

Pairs with an undetected face: 63 of 6,000 (counted as failures)

### Conclusion

OpenCV's published threshold is validated rather than assumed. Scale matters: 0.1% per comparison still gives false matches across hundreds of thousands of pairs, so person groups are leads.

---

## Experiment 18 - Subject Search on COCO

### Dataset

300 COCO 2017 validation photos, 10 subjects (person, dog, cat, car, truck, bicycle, cell phone, laptop, backpack, knife).

### Results

Using descriptions or the detector finds 73-100% of photos containing most subjects, at 89-98% precision.

Knife recall: 59% from descriptions alone, 81% with either source.

Requiring both sources to agree: precision 93-100%, but small objects are often missed.

Truck is the one subject whose precision drops (the detector confuses trucks, buses and vans).

### Side Result

A colour check showed the YOLOX model expects blue-green-red input; the pipeline was switched to it.

### Conclusion

Screen with either source; confirm with both.

---

## Experiment 19 - Guns and Wildlife on Open Images

### Dataset

195 Open Images V7 validation photos: guns, knives, cell phones, raccoons, deer, plus checked-absent photos.

### Results

Gun: descriptions find 90% with synonyms (20% with the exact word), at 93% precision; the detector has no gun type.

Cell phone: 97% with either source; the exact phrase "cell phone" is never written by the model.

Raccoon: the detector named a COCO animal in all 25 photos (it cannot say "unknown").

Deer: named in only 16 of 30 descriptions.

### Conclusion

Synonym lists matter, and detector-only matches outside its 80 types must be shown as such.

---

## Experiment 20 - Camera Identification (PRNU) on VISION

### Dataset

7 phones from VISION; fingerprints from 20 flat photos each; 70 native and 70 WhatsApp test photos.

### Results

Right phone ranked first: 67/70 native (96%), 54/70 WhatsApp (77%)

Clear match (PCE ≥ 60): 67/70 native, 34/70 WhatsApp

False matches between units of the same model: 0 of 100

Highest score against a wrong phone: 72 (native), 97 (WhatsApp)

### Conclusion

Native photos give strong evidence; shared copies are weak, and a score just above 60 on an app-shared copy should read as inconclusive.

---

## Experiment 21 - Re-Save Detection

### Method

Compare a JPEG's compression tables and file sections with what its camera writes.

### VISION Results

WhatsApp copies flagged: 70/70

Original photos flagged: 9/70 (8 by tables, 1 by file sections), all from iPhones

### Project Collection (no known originals; compared within camera model)

Flagged: 5 / 100

The photo named as edited was caught by two separate clues (an editor named in its XMP data; a JPEG from an iPhone model whose other photos are HEIC), after the EXIF flags had missed it.

### Conclusion

File sections are the stronger signal; compression tables alone are weak for cameras that vary them.

---

## Experiment 22 - Copy-Move Detection

### Development Set

880 forgeries made from 220 COCO photos (object moved, rotated, scaled, recompressed) and 440 untouched versions.

At 10 matches: 50% caught, 0 of 440 untouched flagged, every flag at the right place.

Objects under 2.5% of the photo: 30% caught; larger objects: about 67%.

### Held-Out Test (CoMoFoD, unchanged settings)

Caught: 2,471 / 5,000 (49%)

Untouched originals flagged: 355 / 5,000 (7.1%)

F1: 63.1% (74.1% without post-processing)

15 of the 200 originals, whose content repeats, caused 340 of the 355 false alarms.

Strong noise, strong blur and heavy JPEG compression defeat it; brightness, colour and contrast changes barely matter.

### Project Collection

None suspected; 1 weak (a repeating pattern).

### Conclusion

Detection carried over from development to test data; the false-alarm estimate did not.

---

## Experiment 23 - Splice Detection: Classical Baseline

### Dataset

297 COCO photos, each with an object from another photo pasted in (as the donor had it, donor saved at quality 60, or result saved at quality 75), plus untouched versions.

### Checks

JPEG block-grid misalignment (Li, Yuan and Yu, 2009) and noise level (Mahdian and Saic, 2009).

### Results

AUC: 0.50-0.56

Caught at 5% false alarms: 4-6% (the chance rate)

The grid check's most suspicious spot touched the pasted object 31% of the time (11% by chance).

### Conclusion

Classical cues that work on synthetic images fail on real photo content.

---

## Experiment 24 - Splice Detection: Trained Network

### Training

1,800 COCO photos not in the benchmark, spliced with random histories; 28,448 training and 3,168 validation pieces of 64 x 64 pixels.

Network: fixed high-pass (SRM) filters, then four learned layers (130,881 learned values).

10 passes on the laptop's CPU, about 70 seconds each.

Best validation AUC: 0.952 at pass 7; validation loss rose to 0.815 by pass 10 (overfitting), so pass 7 was kept.

### Results on the 297 Benchmark Photos

| Version | AUC | Caught at 5% false alarms | Points at the pasted object |
|---|---|---|---|
| Spliced | 0.975 | 90% | 96% |
| Donor saved at 60 | 0.982 | 94% | 98% |
| Saved at 75 | 0.937 | 73% | 91% |

### Project Collection

JPEG photos flagged: 3 / 63 (4.8%), close to the designed 5% despite 40-60 times more pieces per photo.

HEIC and PNG photos flagged: 0 / 37 (untested formats for the network).

One flagged photo was also flagged by the re-save check.

### Conclusion

Training beat the classical baseline by a wide margin on made-up splices; hand-made splices (CASIA v2) are the real test.

---

## Experiment 25 - Held-Out Test on CASIA v2 (Hand-Made Forgeries)

### Dataset

CASIA v2, revised version (Dong, Wang and Tan, 2013; file names and masks corrected by namtpham/casia2groundtruth).

Fixed random sample: 1,000 untouched photos, 750 splices, 750 copy-moves.

Formats: untouched 990 JPEG and 10 BMP; splices 455 JPEG and 295 TIFF; copy-moves 216 JPEG and 534 TIFF.

Both detectors ran with their COCO settings, unchanged.

### Copy-Move Detector

Copy-moves caught (10+ matches): 236 / 750 (31%, 28-35%)

Untouched photos flagged: 7 / 1,000 (0.7%, 0.3-1.4%)

F1: 47.5%

Weak or more (6+): 302 / 750 caught (40%); 17 / 1,000 untouched flagged (1.7%)

Splices flagged: 7 / 750 (1%)

### Splice Network

All files: AUC 0.554; splices caught 46 / 750 (6%); untouched flagged 23 / 1,000 (2.3%)

JPEG files only: AUC 0.498; splices caught 23 / 455 (5%); untouched flagged 21 / 990 (2.1%)

Copy-moves flagged: 38 / 750 (5%)

### Location (5,123 corrected masks)

Copy-move flags with most matches on the tampered region: 223 / 236 (94%, 91-97%), close to CoMoFoD's 92%.

Splice network flags touching the pasted region: 26 / 46 (57%, 42-70%). No by-luck rate was computed, and CASIA's pasted regions are often large, so this says little.

### Conclusion

The copy-move detector carried over to hand-made forgeries with very few false alarms.

The splice network did not: on JPEG files it is at chance. Its 0.94-0.98 AUC on COCO measured the paste method it was trained on, not splicing in general.

---

## Experiment 26 - Offline Question Page: 30-Question Test

### Setup

Files: Katz v. United States (1967, 17 questions), NIST SP 800-86 (10 questions) and the Apollo 11 crew portrait (3 questions), all public.

Kinds of question: overview and summary (including "what is document about" and "sumarize"), people, roles ("Is there a perpetror?"), follow-ups asked after their earlier question in one conversation, specific facts, questions the file cannot answer, small talk and photo questions.

Grading: the words a right answer must contain were written before the first run (src/evaluation/file_qa_questions.json). A word matches only at the start of a word, so "yes" does not match "eyes". Questions the file cannot answer pass only if the answer says the file does not cover them; "Thank you" passes only with a small-talk reply.

Run: once, on 2026-10-21, on the laptop, against the demo model server (Qwen2.5-VL-7B Q4_K_M, 4,096-token context), with the code as of that day (`python -m src.evaluation.file_qa_benchmark`). Each photo's checks ran once and were reused.

### Results

Passed: 30 / 30 (100%)

95% Wilson range: 89% to 100%

| Kind | Passed |
|---|---|
| Overview and summary | 5 / 5 |
| People | 3 / 3 |
| Roles | 2 / 2 |
| Follow-ups | 2 / 2 |
| Specific facts | 12 / 12 |
| Not in the file (must decline) | 2 / 2 |
| Small talk | 1 / 1 |
| Photo | 3 / 3 |

Document answers with citations: 25 / 26. The one without is the chocolate-cake question, which had nothing to cite. The model cited 12 answers itself; the other 13 had their citations matched to passages automatically.

Questions rewritten by the reading step: 13 (shown as "Understood as: ..."), for example "What was he convicted of?" became "What was Katz convicted of?".

Time per question: median 42.1 s, range 22-92 s ("Thank you": 0 s, not counted). The first question on each document includes building its card (89 s and 92 s); the first photo question includes the photo checks (81 s).

The reading step alone, timed separately on 5 questions: median 5.8 s, longest 8.9 s.

### Calculation

Wilson range for k = 30 successes in n = 30 trials, z = 1.96:

- p̂ = 30 / 30 = 1
- z² / 2n = 3.8416 / 60 = 0.0640
- 1 + z² / n = 1 + 3.8416 / 30 = 1.1281
- centre = (1 + 0.0640) / 1.1281 = 0.9432
- margin = 1.96 × √(0 + 3.8416 / 3600) / 1.1281 = 1.96 × 0.03267 / 1.1281 = 0.0568
- lower end = 0.9432 − 0.0568 = 0.886 (89%); upper end = 100%, since every trial succeeded.

### Read by Hand

27 of the 30 answers are fully right. Three passed the word check with flaws:

- katz-13 named the right earlier cases, but an uncited sentence said Olmstead and Goldman "have never been overruled or even eroded", which the majority opinion contradicts (it held that their trespass doctrine can no longer be regarded as controlling).
- katz-17 ("Who is mentioned?") listed case names (Olmstead, Silverman, Berger, Goldman) as people and left out the Justices and counsel.
- nist-08 declined correctly ("no suspect is named") but padded the answer with noisy names from the document card: acronyms such as TCP and RAM listed as organisations.

### Conclusion

Everyday questions about these files now work, including misspellings, follow-ups and questions the file cannot answer, at the cost of about 6 s per question for the reading step.

This is a development set, written for the demo and used to improve the page (Decision 38). It shows that everyday questions work, not that any question will. The remaining errors are of the kind the citations expose: who said what, and noisy names on technical documents.

---

## Experiment 27 - Unseen Fictional DOCX, and the 30 Questions Again

### Unseen Document

A fictional incident report (a storage-unit burglary: five people in clear roles, a timeline, two tables, an evidence list and a value), written on 2026-10-21 and marked fictional in its first line. The page had never seen it. Its 12 questions and the words their answers must contain were written before the first run (src/evaluation/file_qa_docx_questions.json).

Result: 11 / 12 passed (92%, 95% range 65-99%; 98.5% rounds up, corrected 2026-11-15). Median 27 s per question; the first question took 102 s because it also read, indexed and built the card for the new file.

Calculation: k = 11, n = 12, p̂ = 0.9167, z = 1.96: centre = (0.9167 + 3.8416/24) / (1 + 3.8416/12) = 1.0767 / 1.3201 = 0.8156; margin = 1.96 × √(0.9167 × 0.0833 / 12 + 3.8416 / 576) / 1.3201 = 1.96 × 0.1142 / 1.3201 = 0.1695; range 0.646 to 0.985.

Right: the suspect, a follow-up ("When was he arrested?" became "When was Daniel Reyes arrested?"), the stolen items and their value, who reported it, what the guard saw, what was found in the van, a misspelled role question, and a declined off-topic question.

The one failure: "Summarise this document" was rewritten as "What is the main purpose of this document?", and the summary left out the suspect. Summary requests are now answered as typed (Issue 36). On the new code, all 7 summary questions from both sets passed (Katz 3, NIST 2, DOCX 2), and the DOCX summary named the suspect. That re-run was made after seeing the failure, so the DOCX set is no longer unseen for its summary question.

### The 30 Questions Again (Card Version 2 and New Hints)

Passed: 29 / 30 (95% range 83-99%), median 40 s per question.

Fixed by the new card and hints: the false sentence about Olmstead and Goldman (katz-13) is gone; "Is a suspect named?" (nist-08) no longer lists acronyms; "Who is mentioned?" (katz-17) no longer lists case names as people, though it still leaves out the Justices.

Still imperfect: "Is there a perpetror?" no longer claims the document says "perpetrator" but refers to "the petitioner" without naming Katz; "Who is the main perpetrator?" named Katz but ended with a sentence contradicting itself.

The failure, katz-12 ("Did the Court find a Fourth Amendment violation?"), answered no, the opposite of the holding, after misreading a passage in which the Court rejects one of the petitioner's arguments. Asked three more times, all three answers said the Court found a violation, one of them with a sentence giving the dissent's view as the Court's. The word check failed all three, because it expected "reverse" or "yes" and one answer said "reversal"; the expected words were left unchanged rather than adjusted after seeing answers. Read by hand: 3 of the 4 attempts were right.

### Conclusion

On a document it had never seen, the page answered 11 of 12 everyday questions, and the one failure led to a general fix. Answers vary from run to run, because the reading step's search words vary; a wrong answer is visible through its citations, which is why every answer carries them.

---

## Experiment 28 - Exact Counting Checked Against an Independent Count

### Method

9 counting questions on the two demonstration documents were answered by the new counting code, which uses the project's readers (pages for the PDF, paragraphs and table rows for the DOCX). Each total was compared with an independent count: the same whole-word, any-capitals match run on text taken directly from the file (PyMuPDF for the PDF, python-docx for the DOCX).

### Results

| File | Term | Counted | Independent count |
|---|---|---|---|
| Katz opinion (28 pages) | Katz | 15 (14 places) | 15 |
| Katz opinion | warrant | 13 | 13 |
| Katz opinion | FBI | 2 | 2 |
| Katz opinion | Olmstead | 22 | 22 |
| Katz opinion | telephone booth | 17 | 17 |
| Katz opinion | Napoleon | 0 (not in the file) | 0 |
| Fictional DOCX (35 paragraphs and rows) | Reyes | 6 | 6 |
| Fictional DOCX | van | 11 | 11 |
| Fictional DOCX | laptop | 5 | 5 |

All 9 agree. In the demonstration the model had answered "twice" for a name; for "Katz" the true count is 15.

### Notes

Counts include running page headers in PDFs ("KATZ v. UNITED STATES" heads many pages), and the answer says so. Plurals and other forms of a word are not counted.

---

## Experiment 29 - Pre-Trained PSCC-Net on CASIA v2

### Setup

PSCC-Net (Liu et al., 2022), pre-trained by its authors on synthetic forgeries only (Decision 40), run offline on the CPU from src/ingestion/images/pscc_check with weights from commit 53e5ff7 of the authors' repository, checked by SHA-256. All released weights loaded into the project's copy with every layer matching.

Implementation check (not an evaluation; the authors' own demonstration images): the 6 untouched images scored 0.001-0.004 and the 6 edited ones (2 splices, 2 copy-moves, 2 removals) scored 1.000, as in the authors' repository.

Speed on the laptop's CPU: about 0.9 s for 256 x 256, 1.6 s for 384 x 288, 13.4 s for 1,024 x 768.

Test: the same fixed CASIA v2 sample as Experiment 25 (1,000 untouched, 750 splices, 750 copy-moves; seed 2026), at full size, judged by the authors' rule (probability 0.5 or more), also on JPEG files only (Decision 32). Location, on splices with a corrected mask: whether the most suspicious point falls in the pasted region, against the chance of that (the region's share of the photo), and the mean overlap (F1) of the marked pixels with the region.

`python -m src.evaluation.casia_benchmark score-pscc`

### Results (2026-10-27; 64 minutes, median 1.12 s per photo)

Rates are with Wilson 95% intervals, as in Experiment 25.

| Check on CASIA v2 | AUC, all / JPEG | Caught, all files | Caught, JPEG only | Untouched flagged, all / JPEG |
|---|---|---|---|---|
| Splices: PSCC-Net | 0.860 / 0.790 | 295 / 750 (39%, 36-43%) | 68 / 455 (15%, 12-19%) | 9 / 1,000 (0.9%, 0.5-1.7%) / 7 / 990 (0.7%, 0.3-1.5%) |
| Splices: project's network (Experiment 25) | 0.554 / 0.498 | 46 / 750 (6%) | 23 / 455 (5%) | 23 / 1,000 (2.3%) / 21 / 990 (2.1%) |
| Copy-moves: PSCC-Net | 0.832 / 0.780 | 207 / 750 (28%, 25-31%) | 26 / 216 (12%, 8-17%) | as above |
| Copy-moves: project's detector (Experiment 25) | - | 236 / 750 (31%, 28-35%) | not computed | 7 / 1,000 (0.7%) |

Location, on all 747 splices with a corrected mask (flagged or not):

- most suspicious point inside the pasted region: 592 / 747 (79%, 76-82%), against 16% by luck (the regions' mean share of the photo);
- overlap of the marked pixels with the region: mean F1 0.503.

### Calculations

By format, by subtraction (all files minus JPEG files):

- TIFF splices caught: 295 - 68 = 227 of 750 - 455 = 295 (77%, 72-81%), against 15% for JPEG splices;
- TIFF copy-moves caught: 207 - 26 = 181 of 534 (34%, 30-38%), against 12% for JPEG;
- BMP untouched photos flagged: 9 - 7 = 2 of 10 (20%, 6-51%), against 0.7% for JPEG.

Location against chance: 79.3% / 16% = about 5 times the by-luck rate.

F1 at the authors' rule, to compare with the copy-move detector's 47.5% (Experiment 25): copy-moves 2 x 207 / (2 x 207 + 9 + 543) = 414 / 966 = 42.9%; splices 2 x 295 / (2 x 295 + 9 + 455) = 590 / 1,054 = 56.0%.

Speed: 64 min x 60 / 2,500 photos = 1.54 s per photo, reading included.

Large photos (Issue 38): a 4,000 x 3,000 photo is 4 x 3 = 12 tiles of 1,024 pixels. If each tile false-alarmed like an untouched CASIA JPEG (0.71%, 0.34-1.45%), the chance that at least one tile of an untouched photo is flagged would be 1 - (1 - 0.0071)^12 = 8.2% (4.0-16.1%). Time: 12 tiles x 1.05 megapixels x 13-17 microseconds per pixel = about 3 minutes.

### Analysis

PSCC-Net, never trained on CASIA, is far better on hand-made splices than the project's own network: AUC 0.79 against 0.50 on JPEG files, with a third of the false alarms (0.7% against 2.1%).

At the authors' rule it is cautious. It rarely flags an untouched photo, but it misses 85% of JPEG splices, so "not flagged" does not clear a photo.

Most of its "all files" catch comes from uncompressed TIFF splices (77% caught). The 10 untouched BMP photos were flagged at 20%. Two causes are possible: JPEG compression erases the traces it looks for, or it partly reacts to the absence of compression. Ten photos cannot separate them.

Its strongest result is location: even on splices it did not flag, its most suspicious point falls in the pasted region 79% of the time, 5 times chance.

On copy-moves it catches about as many as the project's own detector (28% against 31%), with slightly more false alarms. Unlike PSCC-Net, the project's detector also shows which region was copied where.

The 8.2% estimate for large photos assumes tiles behave like CASIA photos. CASIA photos are small and mostly detailed, whereas the untouched Apollo photo's smooth moon backdrop scored 1.000 at full resolution (Issue 38). The real rate on large photos is therefore unmeasured, and probably higher.

### Figures

`python -m src.evaluation.casia_benchmark figures` draws the saved results into docs/figures/casia (Decision 42):

- casia_roc.png: ROC curves on JPEG files, PSCC-Net against the project's own splice network and copy-move detector, with each fixed rule as a dot;
- casia_formats.png: PSCC-Net's rates by file format, with 95% intervals;
- casia_location.png: the most suspicious point inside the pasted region, against chance;
- casia_scores.png: how PSCC-Net's scores spread for untouched and spliced JPEG photos, against the 0.5 rule.

### Conclusion

PSCC-Net replaces the project's splice network as the splice check (Decision 41). It is reported as a lead with a place to look, never as a verdict either way. JPEG-only figures are the ones to quote.

---

## Experiment 30 - PSCC-Net on the 100 Project Photos (Full Size, in Tiles)

### Setup

The 100 photos of the project collection (63 JPEG, 37 HEIC or PNG), checked at full resolution in overlapping 1,024-pixel tiles (Decision 41), and judged by the authors' rule: flagged when the most suspicious tile reaches 0.5.

The collection has no ground truth. Its owner named one photo as edited, and the re-save check flagged 5 of the 100.

`python -m src.ingestion.images.pscc_check collection` (only counts were reported back)

### Results (2026-10-28; 246.5 min, no failed files)

| Format | Photos | Flagged |
|---|---|---|
| JPEG | 63 | 51 (81%, 70-89%) |
| HEIC or PNG | 37 | 30 (81%, 66-91%) |
| All | 100 | 81 (81%, 72-87%) |

For comparison, the project's old splice network flagged 3 of 63 JPEG (4.8%) and 0 of 37 others on the same photos (Experiment 24).

### Calculations

- Against untouched CASIA JPEGs (Experiment 29): 81% / 0.71% = about 114 times the false-alarm rate measured there.
- Against the estimate made before this run (Experiment 29: 8.2%, 4.0-16.1%, if tiles behaved like CASIA photos): 81% / 8.2% = about 10 times, far outside its interval.
- Time: 246.5 min / 100 photos = 2.5 min per photo.
- What a flag is worth: if the collection holds k edited photos and PSCC-Net flagged every one of them, at most k of its 81 flags are right, a share of k / 81. With k = 5 (every photo the re-save check flagged, a generous count), 5 / 81 = 6.2%; with k = 1 (the photo named as edited), 1 / 81 = 1.2%. At best, about 1 flag in 16 could point at a real edit.

### Why the estimate before the run was wrong

The 8.2% estimate made two assumptions: that each 1,024-pixel tile of a phone photo false-alarms as rarely as a whole untouched CASIA photo, and that tiles false-alarm independently. Neither held. CASIA photos are small and were scaled down, which removes much of a camera's fine noise. A full-size phone tile keeps the sensor noise, the sharpening and the noise reduction that phones apply, and often a large smooth area such as sky or a wall. The moon backdrop of Issue 38 was already one such case; the estimate wrongly treated it as rare.

### Analysis

The collection is not known to hold more than a few edited photos, so most of the 81 flags are false alarms. The authors' rule held on CASIA (small photos, checked whole), but not on full-size phone photos in tiles.

JPEG and HEIC or PNG photos were flagged at the same rate (81% each). This points to the photos' size and content rather than their file format.

Two causes are still possible:

- many tiles per photo, each one another chance of a false alarm;
- the photos themselves looking edited to the network: smooth areas such as the moon backdrop of Issue 38, and the sharpening and noise reduction that phones apply.

False alarms matter more here than misses. Each one costs a reviewer time. When most photos are flagged, a flag stops meaning anything. Worst of all, it can wrongly cast doubt on a genuine photo, which in an investigation is a serious error.

The share of each photo's tiles that were flagged separates the two: `python -m src.ingestion.images.pscc_check stats` (counts only, with a chart in outputs/figures).

### Tile Counts (2026-10-28)

`python -m src.ingestion.images.pscc_check stats`, from the saved results (counts only; chart in outputs/figures/pscc_collection.png).

| Measure | Value |
|---|---|
| Photos checked whole (one tile) | 0 of 100 |
| Tiles per photo | 1,877 / 100 = 18.8 |
| Tiles flagged | 969 of 1,877 (51.6%, 49.4-53.9%; too narrow, as tiles of one photo are not independent) |
| Photos with no tile flagged | 19 |
| Photos with up to 10% of tiles flagged | 7 |
| Photos with 10-25% | 8 |
| Photos with 25-50% | 12 |
| Photos with over 50% | 54 (44-63%) |
| Score quartiles (most suspicious tile) | 0.748, 0.994, 1.000 |
| Median share of the photo marked, when flagged | 90.4% |

Calculations:

- At the CASIA rate, 1,877 tiles would give about 1,877 x 0.0071 = 13 flagged tiles; 969 is about 73 times that.
- A quarter of the photos had a most suspicious tile below 0.748; half scored 0.994 or more.
- On CASIA, a pasted region covered 16% of the photo on average; a flagged project photo had 90% of its pixels marked.

The second cause is the right one. Half of all tiles were flagged, not one or two per photo, and when a photo was flagged almost all of it was marked. So the network reacts to full-size phone photos as a whole (their noise, sharpening and noise reduction), not to a local edit, and having many tiles is not the problem. A rule based on how many tiles are flagged cannot fix this: even a single full-size tile was flagged about half the time.

### Conclusion

On photos larger than 1,024 pixels, a PSCC-Net flag at its authors' rule says almost nothing (Decision 43). It stays the splice check for photos the size it was measured at.

---

## Experiment 31 - PSCC-Net on Untouched VISION Phone Photos (Shrunk and Full Size)

### Setup

The 70 native photos of the VISION sample (Experiment 20): 10 from each of 7 phones (two Galaxy S3 Mini, two iPhone 4s, three iPhone 5c), straight from the phone and untouched, so every flag is a false alarm.

- All 70 shrunk to 1,024 pixels (the longest side), about the size of the CASIA photos.
- 2 per phone (14, fixed by seed 2026) also at full size, in 1,024-pixel tiles, as on the project photos.

The authors' rule (0.5) was used, with nothing set on these photos. This is public data, so it replaces the case collection for this question (Decision 43).

`python -m src.evaluation.vision_pscc_benchmark` (charts in docs/figures/vision)

### Results (2026-10-29; 30.3 min)

| Check | Flagged |
|---|---|
| Shrunk to 1,024 pixels | 67 of 70 (95.7%, 88.1-98.5%) |
| Full size, in tiles | 13 of 14 (92.9%, 68.5-98.7%) |
| Their tiles | 108 of 144 (75.0%; too narrow, as tiles of one photo are not independent) |
| The same 14 photos, shrunk | 14 of 14 |
| Untouched CASIA JPEGs, checked whole (Experiment 29) | 7 of 990 (0.7%, 0.3-1.5%) |

By phone, shrunk: D01 Galaxy S3 Mini 10 / 10, D02 iPhone 4s 10 / 10, D05 iPhone 5c 9 / 10, D10 iPhone 4s 10 / 10, D14 iPhone 5c 10 / 10, D18 iPhone 5c 10 / 10, D26 Galaxy S3 Mini 8 / 10.

Shrunk: median score 0.9935; median share of the photo marked when flagged 100%.

### Calculations

- Shrunk: 95.7% / 0.71% = about 135 times the CASIA false-alarm rate; full size: 92.9% / 0.71% = about 131 times.
- Tiles: 5 iPhones x 2 photos x 12 tiles + 2 Galaxy S3 Mini x 2 photos x 6 tiles = 120 + 24 = 144; 108 / 144 = 75.0%. On the project photos it was 969 / 1,877 = 51.6% (Experiment 30).
- If the shrunk check were right on these photos, flagging them at the CASIA rate would give about 70 x 0.0071 = 0.5 flags; there were 67.

### Analysis

Shrinking does not help: 96% shrunk against 93% at full size, and every one of the 14 photos flagged at full size was also flagged when shrunk. The whole photo is usually marked, as on the project photos, so the network is not reacting to a local area.

These phones date from 2011 to 2013, before heavy multi-frame processing, so modern computational photography is not the explanation.

Size alone does not explain it either: the CASIA photos are small too, and only 0.7% of them were flagged. Two causes remain:

- scale: the network was trained on 256-pixel crops, and CASIA's photos are mostly about 384 x 256, while these were checked at 1,024 pixels;
- source: CASIA's untouched photos are older web photos, scaled down and recompressed, while these come straight from a camera.

The next test shrinks the same 70 photos to 256 and 384 pixels. If the false alarms fall to the CASIA level there, scale is the cause.

### Conclusion

At the sizes tested, PSCC-Net flags nearly every untouched phone photo, so it cannot be used on phone photos. Decision 43's limit of 1,024 pixels was set from CASIA alone: a phone photo of that size would most likely be flagged too.

---

## Experiment 32 - Does Photo Size Explain PSCC-Net's False Alarms?

### Setup

The same 70 untouched VISION native photos as Experiment 31, each shrunk in memory (bilinear, as the check itself shrinks) so that its longest side is 256, 384, 512 or 1,024 pixels, then judged by the authors' rule (0.5). PSCC-Net was trained on 256-pixel crops, and most CASIA photos are about 384 x 256 pixels, so if scale caused the false alarms they would fall at the smaller sizes.

`python -m src.evaluation.vision_pscc_benchmark sizes` (chart: docs/figures/vision/vision_sizes.png)

### Results (2026-10-30; 12.2 min)

| Longest side | Flagged (every flag is a false alarm) | Median score |
|---|---|---|
| 256 px | 68 of 70 (97.1%, 90.2-99.2%) | 0.9999 |
| 384 px | 67 of 70 (95.7%, 88.1-98.5%) | 0.9986 |
| 512 px | 66 of 70 (94.3%, 86.2-97.8%) | 0.9974 |
| 1,024 px | 67 of 70 (95.7%, 88.1-98.5%) | 0.9935 |
| Untouched CASIA JPEGs, checked whole (Experiment 29) | 7 of 990 (0.7%, 0.3-1.5%) | - |

The 1,024-pixel result repeats Experiment 31 exactly (67 of 70), as it should: the check is deterministic.

### Calculations

- The four sizes differ by at most 2 photos (66 to 68 of 70), well inside one another's intervals.
- At the training scale: 97.1% / 0.71% = about 137 times the CASIA rate.
- The median score rises as the photos get smaller (0.9935 at 1,024 px to 0.9999 at 256 px): smaller is, if anything, worse.

### Analysis

Scale is not the cause: at the size the network was trained at, it flagged 68 of the 70 untouched photos, almost all with a score near 1.

One explanation fits every result so far: compression. CASIA's untouched photos are stored as JPEG at the size they are checked. The shrunk VISION photos were resized in memory, so they carry no JPEG compression at the size checked. The full-size tiles carry only the phones' light, high-quality compression, and many project photos are HEIC or PNG.

On CASIA itself, uncompressed files were flagged far more often (TIFF splices 77% against 15% for JPEG; untouched BMP 2 of 10 against 0.7% of JPEG, Experiment 29). The network may therefore treat the absence of visible JPEG compression as a sign of editing.

The next test compresses the shrunk photos as JPEG (quality 75) before checking them. If the false alarms then fall towards the CASIA level, compression is the cause.

### Conclusion

Shrinking cannot rescue PSCC-Net on phone photos at any size tested. The open question is whether it judges compression rather than editing.

---

## Experiment 33 - JPEG Compression Decides PSCC-Net's False Alarms

### Setup

As Experiment 32, but each shrunk photo was saved as a JPEG at quality 75 in memory and read back before the check, so that it carries compression at the size it is checked, as CASIA's photos do. Same 70 untouched VISION photos, same sizes, same rule (0.5).

`python -m src.evaluation.vision_pscc_benchmark sizes --jpeg-quality 75` (chart: docs/figures/vision/vision_sizes_q75.png)

### Results (2026-10-30; 11.3 min)

| Longest side | Without compression (Experiment 32) | Saved as JPEG, quality 75 | Median score, with JPEG |
|---|---|---|---|
| 256 px | 68 of 70 (97.1%) | 0 of 70 (0.0%, 0.0-5.2%) | 0.0097 |
| 384 px | 67 of 70 (95.7%) | 0 of 70 (0.0%, 0.0-5.2%) | 0.0200 |
| 512 px | 66 of 70 (94.3%) | 0 of 70 (0.0%, 0.0-5.2%) | 0.0071 |
| 1,024 px | 67 of 70 (95.7%) | 56 of 70 (80.0%, 69.2-87.7%) | 0.9723 |
| Untouched CASIA JPEGs (Experiment 29) | 7 of 990 (0.7%, 0.3-1.5%) | | |

### Calculations

- At 384 px, all 67 photos flagged without compression were cleared by it, and none went the other way. A sign test on these paired results gives a two-sided p = 2 x 0.5^67 = 1.4 x 10^-20.
- With compression, 0 of 70 (0.0-5.2%) is in line with CASIA's 0.7% (0.3-1.5%): the intervals overlap.
- At 1,024 px, compression lowered the rate only from 95.7% to 80.0%.

### Analysis

At the sizes it handles (up to 512 pixels), whether PSCC-Net calls a photo edited depends almost entirely on whether the photo shows JPEG compression at the size checked. The same photos at the same size went from 94-97% flagged to none, with nothing else changed.

This explains every result so far:

- Untouched CASIA photos are JPEGs stored at the size checked: few false alarms (0.7%).
- Uncompressed CASIA files were flagged far more often (TIFF splices 77%; untouched BMP 2 of 10).
- Phone photos shrunk in memory, full-size tiles of high-quality phone JPEGs, and HEIC or PNG project photos are all flagged.

The network appears to have learned "visible JPEG compression" as a sign of an untouched photo, probably because of how its synthetic training forgeries were saved. Its CASIA AUC of 0.86 on all files is partly that format cue; the 0.79 on JPEG files only is less affected.

At 1,024 pixels a size effect remains even with compression, so photos should not be checked larger than 512 pixels.

### What this does not show

A fixed recipe (shrink to at most 512 pixels, save as JPEG at quality 75, then check) removes the false alarms on these photos. It may also remove the traces of real splices: re-saving is a known way to hide them. The recipe must be tested on CASIA's real forgeries before it is used. Its settings were chosen here, on VISION, and are fixed before that test: longest side at most 512 pixels, JPEG quality 75.

### Conclusion

PSCC-Net's false alarms on phone photos come mainly from the absence of JPEG compression at the size checked, plus a size effect above 512 pixels. Whether a compress-then-check recipe keeps its ability to find splices is the next test.

---

## Experiment 34 - The Compress-Then-Check Recipe on CASIA v2

### Setup

The recipe fixed in Experiment 33 on VISION, before this test: each photo shrunk to at most 512 pixels and saved as a JPEG at quality 75 in memory, then checked by PSCC-Net at the authors' rule (0.5). Same fixed CASIA v2 sample as Experiments 25 and 29 (1,000 untouched, 750 splices, 750 copy-moves). Most CASIA photos are smaller than 512 pixels, so for them the recipe is only a JPEG re-save.

`python -m src.evaluation.casia_benchmark score-pscc --recipe` (charts: docs/figures/casia/casia_recipe_*.png)

### Results (2026-10-30; median 0.94 s per photo; the total time is not meaningful, as the laptop slept during the run)

| CASIA v2 | Checked as stored (Experiment 29) | Through the recipe |
|---|---|---|
| Splices, JPEG files: AUC | 0.790 | 0.558 |
| Splices, JPEG files: caught | 68 of 455 (15%, 12-19%) | 15 of 455 (3.3%, 2.0-5.4%) |
| Splices, all files: AUC | 0.860 | 0.562 |
| Splices, all files: caught | 295 of 750 (39%, 36-43%) | 32 of 750 (4.3%, 3.0-6.0%) |
| Copy-moves, all files: AUC | 0.832 | 0.567 |
| Copy-moves, all files: caught | 207 of 750 (28%) | 13 of 750 (1.7%, 1.0-2.9%) |
| Untouched JPEGs flagged | 7 of 990 (0.7%) | 6 of 990 (0.6%, 0.3-1.3%) |
| Most suspicious point in the pasted region | 592 of 747 (79%) | 263 of 747 (35.2%, 31.9-38.7%) |
| Overlap of marked pixels with the region (mean F1) | 0.503 | 0.057 |

### Calculations

- TIFF splices caught, by subtraction: 32 - 15 = 17 of 750 - 455 = 295 (5.8%, 3.6-9.0%), against 227 of 295 (77%) as stored.
- JPEG splices missed: 1 - 15 / 455 = 96.7%.
- Location against chance: 35.2% / 16% = 2.2 times the by-luck rate, against 5 times as stored.
- On JPEG files the recipe catches 3.3% of splices while flagging 0.6% of untouched photos; an AUC of 0.558 is close to the 0.5 of guessing.

### Analysis

The recipe kept the false alarms low, but it removed nearly all of PSCC-Net's ability to find edits: the AUC fell to near chance for both splices and copy-moves, and its marked pixels no longer overlap the pasted regions (F1 0.057).

For most CASIA photos the recipe is only one extra JPEG save at quality 75. One such save was enough to erase what the network detects. Together with Experiment 33 this means PSCC-Net cannot separate editing from compression:

- without a fresh JPEG save, it flags nearly every untouched photo that lacks visible compression (phone photos, HEIC, PNG, TIFF, BMP);
- with one, it misses 97% of splices.

Its CASIA results in Experiment 29 hold only for photos that, like CASIA's, are moderately compressed JPEGs stored at a small size. Case photos are rarely like that.

Re-saving a photo is also a common, innocent step (sharing through a messaging app does it), so a detector that a single re-save defeats cannot be relied on in casework.

### Conclusion

PSCC-Net is withdrawn as a splice check (Decision 44). Splices in camera photos remain unsolved in this project; the copy-move detector and the re-save check stay.

---

## Experiment 35 - Splices Found by the Missing Camera Fingerprint (VISION)

### Why

PSCC-Net judges compression, not editing (Experiments 31 to 34). A camera's sensor fingerprint (PRNU) measures the camera itself: a region pasted in from another photo does not carry the host camera's pattern at that place (Lukas, Fridrich and Goljan, 2006; Chen, Fridrich, Goljan and Lukas, 2008). It needs the camera's fingerprint, which the project already builds for camera identification (Experiment 20).

### Method

src/ingestion/images/prnu_splice.py:

- The photo is turned to match the sensor and must match its camera as a whole (PCE of 60 or more); otherwise the check says it does not apply.
- Its noise residual is correlated with the expected fingerprint (photo x fingerprint) in 128-pixel blocks at a step of 64, inside the 1,024-pixel crop where the fingerprint was estimated.
- Each block's correlation is divided by the photo's own median block correlation: about 1 where the fingerprint is present, about 0 where it is missing. Blocks with a mean brightness below 30 or above 235 are left out.
- Score: the largest mean drop (1 - relative correlation) over 2 x 2 neighbouring blocks (192 x 192 pixels); that area is where the check points.

### Test

The 70 VISION native photos, untouched, from 7 phones. For each, a splice: a 256 x 256 square (6.25% of the crop) from a native photo of a different phone, pasted at a random place inside the crop. Untouched and spliced photos are checked as saved, and again after one JPEG save at quality 90, the step that defeated PSCC-Net.

Half of each phone's photos (seed 2026) are for development. The flag level is set on them as the lowest score that flags at most 5% of the untouched development photos; the other half are the test, scored once at that level.

`python -m src.evaluation.prnu_splice_benchmark` (charts: docs/figures/vision/prnu_splice_*.png)

### Results (2026-11-02; 3.7 min)

Flag level set on the 34 untouched development photos that matched their camera: 1.3596.

| Test photos (35 untouched, 35 spliced) | As saved by the phone | Saved again as JPEG (90) |
|---|---|---|
| AUC | 0.857 | 0.807 |
| Splices caught | 5 of 35 (14%, 6-29%) | 5 of 35 (14%, 6-29%) |
| Untouched photos flagged | 2 of 35 (5.7%, 1.6-18.6%) | 3 of 35 (8.6%, 3.0-22.4%) |
| Flags pointing inside the pasted square | 4 of 5 (80%) | 3 of 5 (60%) |
| Checks not applicable (photo did not match its camera, PCE below 60) | 5 of 70 | 5 of 70 |

Not-applicable checks count as not flagged. In the score chart, 33 untouched and 32 spliced test photos (as saved) were judged.

### Calculations

- By luck, the check would point inside the pasted square about 256^2 / 1,024^2 = 6.25% of the time; 4 of 5 flags did.
- After a JPEG save the AUC fell by 0.857 - 0.807 = 0.05. PSCC-Net's fell from 0.790 to 0.558 after a JPEG save (Experiment 34).

### Analysis

The fingerprint check ranks spliced photos above untouched ones (AUC 0.86), and it keeps most of that after a JPEG save (0.81), which PSCC-Net could not. When it flags a photo, it usually points at the pasted square. The example map shows the square clearly as the area where the fingerprint is missing.

At a level that keeps false alarms near 5%, though, it catches only 14% of splices. The score chart shows why:

- inside a pasted square the fingerprint is truly absent, so spliced photos score about 1.0;
- untouched photos spread from about 0.3 to 1.0, and a quarter of them also reach about 1.0;
- the development level (1.36) is above nearly every splice, because a few untouched photos had areas whose correlation was even negative.

Every photo has areas, usually textured or darker ones, where a 128-pixel block is too small to show the faint fingerprint. The check reads those as "fingerprint missing", the same as a pasted region. Dividing by the photo's median does not help there, because the problem is local.

The method in the literature handles this with a correlation predictor (Chen, Fridrich, Goljan and Lukas, 2008). It predicts how strong the fingerprint should be in each block from the block's brightness and texture, learns that from untouched photos of the same camera, and only judges blocks where the fingerprint should be clearly visible.

The test half has now been seen, so an improved version must be tested on new photos.

### Conclusion

The camera fingerprint finds pasted regions and survives a JPEG save, unlike PSCC-Net. As built, it cannot tell "fingerprint missing" apart from "fingerprint too faint to see here". The next version adds a predictor of the expected fingerprint strength, learned on untouched photos, and will be tested on VISION photos not used so far.

---

## Experiment 36 - Fingerprint Splice Check with a Correlation Predictor (New VISION Photos)

### Why

In Experiment 35, textured and darker areas of untouched photos looked as if the fingerprint were missing, so at about 5% false alarms the check caught only 14% of splices.

### Method (second version, src/ingestion/images/prnu_splice.py)

- Block features, each from 0 to 1 (after Chen, Fridrich, Goljan and Lukas, 2008): brightness (attenuated near saturation, above 250), texture (1 / (1 + local high-pass energy)), and flatness (the share of pixels whose 3 x 3 spread is below 3% of their brightness).
- Predictor: least squares on the second-order terms of the three features (10 coefficients), learned per camera from untouched photos. It predicts the correlation a block should show if the fingerprint is there. Its residual spread is sigma.
- Missing fingerprint: correlations measured against another phone's fingerprint give the spread null_sigma.
- Evidence per block: the log-likelihood ratio log N(rho; 0, null_sigma) - log N(rho; predicted, sigma). Only blocks whose predicted correlation is at least 2 x null_sigma are judged.
- Score: the largest summed evidence over 2 x 2 judged blocks (192 x 192 pixels), which is also where the check points.

### Test

- Development: all 70 VISION native photos used so far (Experiments 31 to 35). Each phone's predictor is learned from them. The flag level is set on them cross-fitted: each phone's photos are split in two folds, each scored by the predictor learned on the other, and the level is the lowest score that flags at most 5% of them.
- Test: 10 native photos per phone that no test has used, chosen at random (seed 2028) from VISION's own file list and downloaded for this test. Each gets a 256 x 256 splice from another phone's new photo, as in Experiment 35. All are checked as saved and after one JPEG save at quality 90, once.
- For comparison, the first version is scored on the same new photos at its Experiment 35 level (1.3596), unchanged.

`python -m src.evaluation.prnu_splice_benchmark download-heldout` (once, internet), then `python -m src.evaluation.prnu_splice_benchmark run-v2` (charts: docs/figures/vision/prnu_v2_*.png and prnu_v1_v2.png)

### Results (2026-11-02; 7.1 min)

Flag level 46.194, set cross-fitted on the 67 untouched development photos that matched their camera. Test: the 70 new photos, each untouched and with a splice.

| New photos (70 untouched, 70 spliced) | Version 2, as saved | Version 2, JPEG again (90) | Version 1, as saved | Version 1, JPEG again |
|---|---|---|---|---|
| AUC | 0.892 | 0.857 | 0.821 | 0.804 |
| Splices caught | 14 of 70 (20%, 12-31%) | 14 of 70 (20%, 12-31%) | 13 of 70 (19%, 11-29%) | 14 of 70 (20%, 12-31%) |
| Untouched photos flagged | 0 of 70 (0%, 0-5.2%) | 0 of 70 (0%, 0-5.2%) | 6 of 70 (8.6%, 4.0-17.5%) | 7 of 70 (10%, 4.9-19.3%) |
| Flags pointing inside the pasted square | 14 of 14 (100%, 78-100%) | 14 of 14 | - | - |
| Checks not applicable (PCE below 60) | 1 of 140 | 5 of 140 | | |

### Calculations

- AUC gained by the predictor: 0.892 - 0.821 = 0.071 as saved, and 0.857 - 0.804 = 0.053 after a JPEG save.
- AUC lost to a JPEG save: version 2, 0.892 - 0.857 = 0.035. PSCC-Net lost 0.790 - 0.558 = 0.232 (Experiment 34).
- By luck, a flag would point inside the pasted square about 6.25% of the time; all 14 did. The chance of 14 of 14 by luck is 0.0625^14, about 1.4 x 10^-17.
- Version 1's false alarms rose from 5.7% on its development half (Experiment 35) to 8.6% on new photos, as a level set on few photos can.
- The check covers only the central 1,024 x 1,024 pixels, where the fingerprint was estimated: 1,024^2 / (3,264 x 2,448) = 13% of an 8-megapixel iPhone photo, and 1,024^2 / (2,560 x 1,920) = 21% of a 5-megapixel Galaxy S3 Mini photo.

### Analysis

On photos it had never seen, the predictor removed the false alarms: none of the 70 untouched photos was flagged, against 6 for version 1 on the same photos. Every one of its 14 flags pointed inside the pasted square. Both held after a JPEG save. The example map (prnu_v2_example.png) shows evidence near zero everywhere except the pasted square.

It still catches only 1 splice in 5. The level (46) is high, and the misses are splices with moderate evidence below it, not false hits elsewhere. Possible causes, to be checked on development data only:

- a single block in an untouched photo with an unusually low correlation can add very large evidence, which pushes the level up;
- part of a pasted square can fall on blocks that are not judged.

The score chart (prnu_v2_scores.png) shows the spread.

### Limits of this test

- The splices are pasted squares from another phone's photo, not hand-made object splices with blended edges.
- Only the central crop is checked, about 13-21% of each photo.
- There are 7 phones, all 2011-2013 models.
- The check needs the phone's fingerprint, built here from 20 flat photos (walls, sky) per phone.

### Conclusion

The fingerprint check with a predictor is the first splice check in this project that is right when it flags, on new photos and after a JPEG save: 0 of 70 false alarms, and 14 of 14 flags in the right place. It finds 20% of splices of this kind, so "not flagged" still does not clear a photo.

---

## Experiment 37 - Photo Descriptions Graded on a Random Sample of 30

### Setup

30 of the 100 project photos, chosen at random before grading (seed 2026), with the descriptions Qwen2.5-VL-7B wrote for them (Experiment 16). Each was graded by hand against the photo, on the local grading page (`python -m src.evaluation.photo_description_eval review`):

- main subject right (yes or no);
- overall grade (accurate, partly, wrong);
- invented details (things described that are not in the photo) and wrong details (real things described wrongly), as counts;
- something important missed (yes or no).

One person graded each photo once. Only counts left the case folder.

`python -m src.evaluation.photo_description_eval score` (add `--chart` for a chart in outputs/figures)

### Results (2026-11-04)

| Measure | Photos (95% Wilson interval) |
|---|---|
| Main subject correct | 30 of 30 (100%, 88.6-100%) |
| Fully accurate | 27 of 30 (90%, 74.4-96.5%) |
| Has invented details | 2 of 30 (6.7%, 1.8-21.3%) |
| Has wrong details | 2 of 30 (6.7%, 1.8-21.3%) |
| Missed something important | 3 of 30 (10%, 3.5-25.6%) |

Grades: accurate 27, partly 3, wrong 0. Invented details: 3 in total (0.10 per photo); wrong details: 2 in total (0.07 per photo).

### Calculations

Wilson interval for k = 27 of n = 30, z = 1.96:

- p = 27 / 30 = 0.9;
- centre = (0.9 + 3.8416 / 60) / (1 + 3.8416 / 30) = 0.9640 / 1.1281 = 0.8546;
- margin = 1.96 x sqrt(0.9 x 0.1 / 30 + 3.8416 / 3,600) / 1.1281 = 1.96 x 0.0638 / 1.1281 = 0.1108;
- range 0.744 to 0.965.

For 30 of 30 the upper end is 100%, and the lower end is 1 / (1 + 3.8416 / 30) = 0.886.

### Analysis

The model named the main subject correctly in every sampled photo; with 30 photos, that rate is at least 89% at 95% confidence. Nine descriptions in ten were fully accurate.

The errors were small and rare: 3 invented details and 2 wrong ones over 30 photos, and 3 descriptions left out something important.

Limits:

- One grader, once, so there is no measure of agreement between graders.
- 30 photos give wide intervals: "fully accurate" could be as low as 74%.
- The sample comes from one collection of everyday photos, so other kinds of photos (night, surveillance, documents) are untested.

### Conclusion

On real photos, the descriptions are reliable for search and as a first reading of a photo. Their details stay leads to check, as the question page already says ("the check suggests"). This completes the evaluation of the image phase, apart from splices (paused, Decision 45).

---

## Experiment 38 - The PST Reader on Two Public Enron Mailboxes

### Data

The EDRM Enron e-mail corpus in native Outlook PST, as republished on Hugging Face (intellekthq/enron-ferc-pst; Creative Commons Attribution 3.0 US; produced by ZL Technologies, Inc., and modified to reduce personal privacy risk: 1,015 messages and 39,147 attachments removed, PST free space overwritten).

Two small mailboxes, chosen by size, kept outside the case folders in C:\Users\lompo\Documents\demo_files\enron:

- zl_harris-s_000.pst (15.5 MB);
- zl_bailey-s_000.pst (26.4 MB).

Both matched the SHA-256 values published with the dataset.

`python -m src.ingestion.emails.pst_ingest <pst> --source-root <folder> --output-directory <folder>\records --attachment-directory <folder>\attachments`

### Results (2026-11-04; under 2 s per mailbox)

| | harris-s | bailey-s |
|---|---|---|
| Messages read | 607 | 2,175 |
| Messages that could not be read | 3 | 3 |
| Attachments saved and hashed | 670 | 156 |
| With a body | 607 | 2,175 |
| With a sending time and a message id | 607 | 2,175 |
| With recipients | 604 | 550 |
| Recipients from internet headers (the rest from Outlook display names) | 76 | 296 |
| With In-Reply-To (part of a reply chain by header) | 0 | 1 |
| Dated 1 January 1980 | 0 | 145 |
| Folders | Inbox 61, Deleted Items 534, Drafts 12 | All documents 846, Calendar 791, Deleted Items 438, Drafts 41, Sent 20, Sent Items 15, Contacts 10, Notes inbox 10, Inbox 4 |

### Analysis

- **Unreadable items:** all 6 failed the same way: libpff could not read the message's local descriptors. The dataset removed messages for privacy and overwrote free space, so these are most likely leftovers of deleted messages. The reader recorded each one, with its folder and position, rather than skipping it silently.
- **Recipients:** bailey-s has recipients on only 550 of 2,175 items, because its Calendar, Contacts and Notes folders hold items that are not e-mails sent to anyone.
- **Placeholder dates:** 145 items dated 1 January 1980 carry a placeholder date (the oldest date many mail systems can store), not a real one. A timeline must flag such dates, not place events in 1980.
- **Reply chains:** with In-Reply-To almost never present (1 of 2,782 messages), threads have to be rebuilt from the conversation topic and "RE:" or "FW:" subjects, not from headers.

### Conclusion

The PST reader handles real mailboxes: 2,782 messages in seconds, every one with its body, time and message id, and every failure accounted for. Before e-mail can be questioned on the page, three things are needed: threads rebuilt from conversation topics, placeholder dates flagged, and questions about senders, recipients and dates answered from these records.

---

## Experiment 39 - Questions About a Public Mailbox (Development Set)

### Method (src/rag/mailbox.py)

- A PST opened on the question page, or with `ask_file`, is read message by message with the PST reader, and each message becomes one passage source.
- Every passage carries its message's label: "Message 12: from Centilli, James to Harris Steven, 29 Oct 2001, “FW: Sun Devil Mtg.”". Citations therefore point at an e-mail.
- Messages are numbered in time order (UTC). Each header gets its folder, its thread ("message 2 of 5 in this mailbox", rebuilt from Outlook's conversation topic or the subject without RE: and FW:) and its attachments' names.
- A date before 2 January 1980 is shown as "date not recorded", since it is the placeholder for a missing date (Experiment 38).
- A mailbox card goes with every question, in place of the document card: the period, folders, main senders and recipients, and the biggest threads.
- Counted by code, not by the model:
  - "how many e-mails did X send / were sent to X", from the headers. A person matches when all the words asked about are in the header entry, or all the entry's words are in what was asked (a mailbox may store its owner as just "harris"). A short form of 3 or more letters matches a longer one ("Kim" for "Kimberly"), and the answer lists the header forms it counted.
  - "how many messages mention X", per message.

### Checks made while building (harris-s, 607 messages)

- Reading and indexing: 94 s once (5,390 passages); later questions reuse the index.
- "How many emails did Steven Harris send?": 62. The owner's own messages are stored with the sender "harris" only, and a first version of the matching found none.
- "How many emails were sent to Kimberly Watson?": 111. An independent count over the To and Cc entries (containing both "watson" and "kim") also gave 111.
- "How many messages mention Transwestern?": 204 mentions in 101 messages.

### Test

18 questions about zl_harris-s_000.pst (src/evaluation/file_qa_mail_questions.json), written on 2026-11-05 from reading the messages, before the first run: overview 2, people 3, counts 3, specific facts 7, a follow-up, a question the mailbox cannot answer, and small talk. No question asks for personal data. This is a development set; zl_bailey-s_000.pst stays unseen for a later test.

`python -m src.evaluation.file_qa_benchmark --files-directory C:\Users\lompo\Documents\demo_files\enron --questions src\evaluation\file_qa_mail_questions.json`

### Results, first run (2026-11-05)

Passed 10 of 18 (56%, 95% interval 34% to 75%). Median 21.7 s per question; the longest, 160.9 s, includes reading and indexing the mailbox on the first question.

| Kind | Passed |
|---|---|
| Overview | 1 of 2 |
| People | 1 of 3 |
| Counts | 3 of 3 |
| Specific facts | 3 of 7 |
| Follow-up | 0 of 1 |
| Question the mailbox cannot answer | 1 of 1 |
| Small talk | 1 of 1 |

Answers with citations: 16 of 17.

### Analysis of the first run

The three counts, the decline and the small talk passed. Seven of the eight failures were questions about one fact in one message. The same search was run again on the same index, without the model, to see what the model had been given:

- **Passages too small:** the reader splits a body at blank lines, so 607 messages gave 5,390 passages, about 27 words each (148,155 body words / 5,390). In a reply, "-----Original Message----- From: Pribble, Dan" and Dan Pribble's thanks were two separate passages; the model had the thanks without their author and answered "Dan" (mail-16).
- **Copies filled the places:** forwards and replies quote earlier messages, so 4 of the 5 passages for the Station 4 question were the same paragraph (mail-13).
- **Short replies carry the facts:** "Lets plan on 10:00. Greg" is five words; the five passages for mail-15 were five quoted reply headers.
- **Names were not used:** for questions written as sentences the search gives keyword matches no weight, so Mary Kay Miller's own message (mail-14) came 14th among passages.
- **Split context:** the answer to mail-08 (Salt Lake City) was among the five passages, but apart from the paragraph about the data room, and the model said the place was not given.
- **The overview** missed the topic: the card listed people and threads but nothing about subjects (mail-01).
- **mail-12** follows mail-11, which had failed.

### Change (2026-11-05)

For a mailbox, the model now reads up to four whole messages instead of five paragraphs (`message_passages` in src/rag/mailbox.py):

- **Ranking:** two rankings are fused by reciprocal rank (constant 60): where a message's paragraphs come in the file's own search (30 results), and BM25 over each whole message, headers included, with the sender's name counted three times so that "according to X" finds what X wrote. Words are compared without stop words and without -s, -ed and -ing endings.
- **What is shown of a message, up to 280 words:** its thread and attachment notes, its top (the newest words of a reply, 60 words), then the paragraph the search found and what follows it. Cuts are marked […].
- **Who wrote what:** a quoted reply header is shortened to "[Earlier message from Pribble, Dan, sent Monday, October 15, 2001 9:42 AM]".
- **Boilerplate:** a paragraph found in at least 30% of the messages (and at least 10), such as this dataset's licence footer or a company disclaimer, is not shown. It is still searched and counted.
- **Copies:** a message sharing 80% of its words with one already chosen is passed over; if it is the longer one (a later reply quoting the earlier), it takes the earlier one's place.
- **Overview:** the first message of the biggest threads is read (changed after the second run, below), and the card adds the words most frequent across thread subjects.
- Hits from the keyword search, labelled "Block 2", are traced to their message by its path.

**Check before the model:** with each question as the search query, the answer words were in the messages shown for all 14 questions that need passages. On a first version of the change, two were missing: mail-14 needed the sender weight, and for mail-15 the earlier, shorter copy of the answer message had been kept. These were set on the development set, so they are tuned on it; zl_bailey-s_000.pst stays unseen for the test.

### Results, second run (2026-11-05, after the change)

Passed 10 of 18 again, a different 10: the overview and people questions improved (overview 2 of 2, people 2 of 3), but specific facts fell to 2 of 7. Median 19.2 s, longest 56.4 s. (Small talk scored 0 of 1 only because this run called the answer step directly and skipped the small-talk reply that `ask` gives first; that is not a failure of the system.)

### Analysis of the second run

The failed answers said the messages "discuss various topics related to energy projects, risk data, and meetings". Those are the subjects of the biggest threads, which only the overview reads. Traced one question at a time with the reading step on: the model's reading of the question is not stable. "Where is the Questar Southern Trails data room?" came back as small talk on one try; the failed answers show it came back as an overview on others. The mailbox overview, as first written, read only the first message of the biggest threads and did no search, so a precise question read as an overview got none of its messages. For documents, the overview has always added search matches, which is why this had not shown before.

Fix: a mailbox overview now reads the first message of the two biggest threads and the two best messages from the search.

### Results, third run (2026-11-05, after the overview fix)

Passed 16 of 18 (89%, 95% interval 67% to 97%). Median 24.5 s per question, longest 49.6 s (the index was reused; reading and indexing take about 1.5 minutes more on a mailbox's first question).

| Kind | First run | Third run |
|---|---|---|
| Overview | 1 of 2 | 2 of 2 |
| People | 1 of 3 | 3 of 3 |
| Counts | 3 of 3 | 3 of 3 |
| Specific facts | 3 of 7 | 6 of 7 |
| Follow-up | 0 of 1 | 0 of 1 |
| Question the mailbox cannot answer | 1 of 1 | 1 of 1 |
| Small talk | 1 of 1 | 1 of 1 |
| **All** | **10 of 18** | **16 of 18** |

Answers with citations: 16 of 17. The second and third runs went through the same steps as `ask` (small-talk reply first, then `ask_document`), with the mailbox's work folder outside the project.

### Analysis of the third run

- **mail-14** ("According to Mary Kay Miller, how much capacity has actually been contracted?"): the answer came from another message in the same discussion, Maria Pavlou's remark that "this contract is not for 40% of primary capacity", quoted in a reply below a line from Mary Kay Miller, and was credited to Miller. Her own one-line correction (106,500, not 120,000) is in a different message.
- **mail-12** (a follow-up, "Who sent him comments on his draft?"): the reading step did not replace "him" and "his" with Bill Rapp, although the previous answer named him, so the search had nothing to anchor on.
- **The reading step is not stable for mailboxes:** on single tries, it labelled "Where is the Questar Southern Trails data room?" as small talk, and other precise questions as overviews. The word rules and the overview fix keep these from mattering, but the reading prompt was written for documents.

### Conclusion

On the development mailbox, 16 of 18 questions are now answered correctly, with every answer citing the e-mails it rests on. The change that mattered was giving the model whole messages, with the author of each quoted part, in place of paragraph-sized pieces. Since all of this was set on the development questions, 89% is optimistic; the fair measure is a new question set on zl_bailey-s_000.pst, written before it is run and scored with no further changes.

---

## Experiment 40 - The PST Reader on the Supervisor's Sample Mailbox (Counts Only)

### Data

One small PST sent by the supervisor, kept with the evidence. Only counts were printed, with no names, addresses, subjects, folder names, dates or file names (src/evaluation/mailbox_counts.py, tested to print none of them):

`python -m src.evaluation.mailbox_counts evidence\pst_files`

### Results (2026-11-05)

| | Supervisor's mailbox | harris-s (public, for comparison) |
|---|---|---|
| Messages read | 100 | 607 |
| Messages that could not be read | 0 | 3 |
| Attachments | 22 | 670 |
| Folders | 1 | 3 |
| With a real date / placeholder dates | 100 / 0 | 607 / 0 |
| Without internet headers | 0 | 0 |
| With a reply header | 1 | 0 |
| With a conversation topic | 100 | 561 |
| Threads of 2 or more messages (largest) | 13 (2) | 92 (8) |
| Different senders / recipients | 42 / 11 | 243 / 840 |
| Empty message bodies | 19 | 0 |
| Words in bodies | 29,986 | 148,155 |
| Search passages | 2,314 | 5,390 |
| Outlook item types | e-mail (IPM.Note) 100 | e-mail (IPM.Note) 607 |

### Analysis

- **Read in full:** all 100 messages were read, with real dates, internet headers and conversation topics.
- **Received mail:** 42 senders against 11 recipients; this is mostly mail the owner received.
- **Reply headers are rare here too:** 1 of 100 has one, so threads must come from conversation topics, as with the public mailboxes.
- **Empty bodies:** 19 of 100 bodies are empty, against 0 of 2,782 public messages. The reader took the plain-text body, then the HTML one. Outlook can keep a body only as compressed RTF, which the reader did not read. RTF reading was added (src/ingestion/emails/rtf_text.py: HTML wrapped in RTF as described in [MS-OXRTFEX], plain text wrapped in RTF, and ordinary RTF), and the counts now say where each body came from. The second count run (below) confirmed it.
- **Short passages:** 2,314 passages for 29,986 words is 13 words per passage, against 27 in harris-s. The bodies are split into many short paragraphs, which makes the whole-message passages of Experiment 39 more important for this mailbox.

### Second count run, with RTF bodies read (2026-11-05)

| | First run | With RTF |
|---|---|---|
| Empty message bodies | 19 | 0 |
| Words in bodies | 29,986 | 33,006 |
| Search passages | 2,314 | 2,555 |

Where the body text came from: HTML 77, HTML wrapped in RTF 18, plain text 4, plain text wrapped in RTF 1.

- **All 19 empty bodies were RTF-only** (18 HTML wrapped in RTF, 1 plain text wrapped in RTF), and all 19 now have text: 3,020 more words, about 159 per message.
- **Unlike the public data:** every one of the 2,782 public messages had a plain-text body; in this mailbox only 4 of 100 do. A reader tested on the public mailboxes alone would have lost a fifth of these bodies without any error.
- **HTML matters most here:** 95 of 100 bodies are read from HTML, so the HTML-to-text step decides what the search and the model see.

---

## Experiment 41 - Held-Out Test on a Second Public Mailbox

### Setup (2026-11-05)

- **Mailbox:** zl_bailey-s_000.pst (Experiment 38), never used while building or tuning the mailbox questions (Experiment 39).
- **Questions:** 18, written on 2026-11-05 from a seeded random sample of its messages (seed 2027) before the question path was ever run on it (src/evaluation/file_qa_mail_test_questions.json): overview 2, people 3, counts 3, specific facts 7, a follow-up, a question the mailbox cannot answer, and small talk. The same kinds as the development set, about different people and facts.
- **Counts checked independently** of the counting code, by plain text matching over the reader's records: 31 messages sent by Sara Shackleton; 62 sent to Stephanie Panus (To or Cc); 50 messages mention ISDA (78 mentions).
- **Frozen code:** commit e54f4f0. The result is reported as it comes, with no changes made after seeing it.
- **A harder mailbox than the development one:** 2,175 items, 791 of them calendar entries; 1,304 items have no sender recorded; the owner is stored as two short senders, "susan" (328) and "bailey" (154).

`python -m src.evaluation.file_qa_benchmark --files-directory C:\Users\lompo\Documents\demo_files\enron --questions src\evaluation\file_qa_mail_test_questions.json`

### Results (2026-11-05, scored once, as run)

Passed 13 of 18 (72%, 95% interval 49% to 88%). Median 31.7 s per question; the longest, 174.1 s, is the first question, which read and indexed the 2,175 items.

| Kind | Development (harris-s, third run) | Test (bailey-s) |
|---|---|---|
| Overview | 2 of 2 | 1 of 2 |
| People | 3 of 3 | 2 of 3 |
| Counts | 3 of 3 | 2 of 3 |
| Specific facts | 6 of 7 | 6 of 7 |
| Follow-up | 0 of 1 | 0 of 1 |
| Question the mailbox cannot answer | 1 of 1 | 1 of 1 |
| Small talk | 1 of 1 | 1 of 1 |
| **All** | **16 of 18 (89%)** | **13 of 18 (72%)** |

Answers with citations: 16 of 17. The reading step rewrote none of the 18 questions.

### Analysis

The drop from 89% to 72% is what tuning on the development set leaves out; the two 95% intervals (67% to 97%, 49% to 88%) overlap. Specific facts held up (6 of 7 on both). The five misses, examined after scoring, with no change to the code or the score:

- **test-mail-03, "Who sends the most messages?":** the answer was "unknown, with 1304 messages". The mailbox card lists "unknown" as the top sender, because 1,304 items (mostly calendar entries) have no sender recorded, and it lists the owner as two senders, "susan" (328) and "bailey" (154), together 482.
- **test-mail-05, "How many emails were sent to Stephanie Panus?":** the code counted 76; the independent count was 62. The 14 extra messages are addressed only to "stephanie", with no surname or address. The rule that lets an entry of only "harris" count for "Steven Harris" (needed for the owner, Experiment 39) also lets a bare first name count for a full name. These 14 may well be Stephanie Panus, but nothing in the headers proves it, so a forensic count should list them apart, not add them in.
- **test-mail-01, "What is this mailbox about?":** the answer described the card (dates, number of messages, folders) and named no topic. In this mailbox the most frequent subject words come from recurring calendar entries.
- **test-mail-16, the follow-up "When is his last day at Enron?":** "his" was not resolved to Russell Diamond, as with mail-12 on the development set. Follow-ups are 0 of 2 across the two sets.
- **test-mail-09:** the answer, Vladimir Gorny, is in the mailbox: Susan Bailey asked on 16 January 2002 for him to be added to the Termination Log recipients. The question meant another request (26 December 2001, Steve Hall) and did not say so clearly, so this miss is partly the question's fault. It is still scored as missed.

### Conclusion

On a mailbox it had never seen, the question path answered 13 of 18 questions correctly, with citations on all but one answer, and 6 of 7 specific facts. The weak points are not in finding facts but in describing the mailbox as a whole (the card), in a count that merged a bare first name into a full name, and in follow-up questions. Fixes for these will need a new set of test questions to be measured fairly; this one has now been used.

### Change made after the test (not measured on it)

Counts of messages from or to a person now keep the full name and part of it apart (Decision 46). On the two public mailboxes, by code, with no model:

| Question | Before | Now |
|---|---|---|
| Emails sent to Stephanie Panus (bailey-s) | 76 | 54 with the full name, and 22 more to "stephanie" (16) or "panus" (8) only |
| Emails sent by Sara Shackleton (bailey-s) | 31 | 31 with the full name |
| Emails sent by Susan Bailey (bailey-s) | 482 | none with the full name; 482 by "susan" (328) or "bailey" (154) only |
| Emails sent to Kimberly Watson (harris-s) | 111 | 103 with the full name, and 8 more to "watson" only |
| Emails sent by Steven Harris (harris-s) | 62 | none with the full name; 62 by "harris" only |

The development question mail-06 expected 111, which mixed the two kinds; it now expects 103.

---

## Experiment 42 - Mailbox Card and Follow-Up Questions (Development)

### Changes (2026-11-08), from the misses of Experiment 41

- **Items with no sender** (calendar entries, notes) are no longer counted as one sender called "unknown". The card gives their number apart: 1,304 of 2,175 items in bailey-s, 12 of 607 in harris-s. The top sender in bailey-s becomes "susan" (328), then "bailey" (154); the two forms are not merged (Decision 46).
- **What a mailbox is about:** the card now lists the names and terms used in the most messages: capitalised words after a lowercase word or a comma, and acronyms, counted once per message. People's names from the headers, dates, quoted reply headers, repeated footers, and the words of e-mail, web pages and signatures are left out. Ranking by the number of senders instead of messages was tried and did not help (spam and copied signatures come from many senders).
  - harris-s: Transwestern (75), Pipeline (59), TW (52), FERC (34), Research (31), Associates (29), CPUC (28), Cambridge (27), Business (24), Products (23), Commission (22), OFFER (22).
  - bailey-s: Texas (151), ENA (117), Services (99), Wholesale (80), Master (57), Energy (55), TX (51), ISDA (42), Power (41), Agreement (39), Gas (38), Management (38).
- **Overview answers** on a mailbox get a hint: say what the messages are about, from the messages and the card's names and terms, not only how many messages or folders there are.
- **Follow-ups that name no one** ("he", "his", "they" with an earlier turn): the reading step often left these unresolved, so the search now adds the previous question and the start of its answer, and the answer step is told which question this one follows. This applies to documents as well as mailboxes.

These were set on the two mailboxes already used, so the development questions (Experiment 39) can show only whether anything got worse. A fair measure needs new questions on a mailbox not used yet.

### Results on the development questions (2026-11-10)

Passed 15 of 18 (83%, 95% interval 61% to 94%), against 16 of 18 before these changes (Experiment 39, third run). Overview 2 of 2, counts 3 of 3, specific facts 6 of 7, follow-up 0 of 1. Answers with citations: 17 of 17. Median 35.8 s per question.

- **No sign that the changes made anything worse.** The one question that changed, mail-11 ("Who drafted Transwestern's response to the CPUC protest?"), has now passed in 1 of its 4 runs, and its answer message was among the passages each time it was checked; it varies from run to run.
- **mail-11:** the model answered that the messages "do not specify who drafted" the response, though Bill Rapp sent it with "Attached is a draft". It does not take the sender of a message as the author of its words.
- **mail-12** (the follow-up) now used the previous turn, but that turn was mail-11's wrong answer, so it had nothing right to build on.
- **mail-14** is the same miss as before: Maria Pavlou's words, quoted in a reply, were credited to Mary Kay Miller.

### Change after this run

All three misses are about who wrote what, so every mailbox question now tells the model how the passages show it: each label names the sender, a message's first lines are the sender's own words, and "[Earlier message from X, sent ...]" starts words X wrote earlier; when a question asks who did or said something, the sender of the message that shows it is the answer. It is measured with everything else on a new mailbox.

---

## Experiment 43 - Second Held-Out Test on a Third Public Mailbox

### Setup (2026-11-10)

- **Mailbox:** zl_south-s_000.pst (10.9 MB; SHA-256 matches the published value), picked at random (seed 2029) among the unused mailboxes of 10 to 30 MB in the same public dataset. zl_rapp-b_000.pst was left out first: Bill Rapp is in many of the development mailbox's threads, so the two share messages.
- **Read by the PST reader:** 246 messages and 65 attachments; 4 messages could not be read, most likely remains of the publisher's deletions, as in Experiment 38. Folders: All documents 94, Discussion threads 85, Sent 21, 'sent mail 21, Notes inbox 17, Drafts 7, Deleted Items 1. Received between 9 June 2000 and 30 November 2002.
- **Questions:** 18, written from a seeded sample of its messages (seed 2030) before the question path was ever run on it (src/evaluation/file_qa_mail_test2_questions.json), in the same kinds as before: overview 2, people 3, counts 3, specific facts 7, a follow-up using "he", a question the mailbox cannot answer, and small talk. Personal messages (family, sports teams, home numbers) were left out.
- **Answers checked in the full text:** every expected answer is in at least 2 messages. Counts made independently of the counting code: 7 messages sent by Linda Humphrey and 8 by Miki Bode (both stored with their full names), and 19 messages mention Kern River (67 mentions).
- **What it measures:** everything built after Experiment 41 (Experiment 42, Decision 46), on mail none of it was set on. Scored once, on the code committed with this question file, with no changes after seeing the result.

`python -m src.evaluation.file_qa_benchmark --files-directory C:\Users\lompo\Documents\demo_files\enron --questions src\evaluation\file_qa_mail_test2_questions.json`

### Results (2026-11-10, scored once, as run)

Passed 17 of 18 (94%, 95% interval 74% to 99%). Answers with citations: 16 of 17. The reading step rewrote 4 questions. Median 37.1 s per question.

| Kind | Test 1, bailey-s (Experiment 41) | Test 2, south-s (this test) |
|---|---|---|
| Overview | 1 of 2 | 2 of 2 |
| People | 2 of 3 | 3 of 3 |
| Counts | 2 of 3 | 3 of 3 |
| Specific facts | 6 of 7 | 6 of 7 |
| Follow-up | 0 of 1 | 1 of 1 |
| Question the mailbox cannot answer | 1 of 1 | 1 of 1 |
| Small talk | 1 of 1 | 1 of 1 |
| **All** | **13 of 18 (72%)** | **17 of 18 (94%)** |

### Analysis

- **The kinds that failed on the first test passed here:** the overview, the top sender (Steven South), all three counts, and, for the first time on any mailbox, the follow-up with "he" (Brandon Sitz could start after the week of May 13th).
- **The one miss, test2-mail-12** ("To what capacity was Kingsgate limited because of the Station 3 maintenance?"): the answer, 2,310 MMcf/d, is in the mailbox. A notice of 20 April 2001 gave it as the planned limit for that maintenance; a notice of 26 April lowered it to 2,220 because the restriction was greater than anticipated. The model gave the earlier figure and did not mention the later one. The question did not ask for the latest figure, so it is partly the question's fault, as with test-mail-09; it is still scored as missed. It points to a real need: when notices update each other, an answer should give the latest one, with its date, and say that it replaces an earlier one.
- **The comparison is not controlled:** the two tests are on different mailboxes with different questions, so the rise from 72% to 94% cannot be put on the changes alone, and the two 95% intervals (49% to 88%, 74% to 99%) overlap. What it does show is that the misses of the first test did not come back on mail none of the changes were set on.
- **Time:** the first question took 577.4 s, which includes reading and indexing the mailbox. The index has 2,333 passages, fewer than harris-s (5,390, indexed in 94 s), so indexing alone does not explain it; the cause was not measured.

---

## Experiment 44 - Reading E-mail Attachments

### Method (src/ingestion/emails/attachment_text.py)

- The PST reader saves each attachment with its hash and never opens it. Each one is now copied, the copy is checked against the recorded hash, and the copy is read for its text:
  - PDF: the text layer of each page (scanned pages without one are not OCR'd here);
  - Word (.docx): paragraphs and table rows, with the project's Word reader;
  - old Word (.doc), Excel (.xls) and PowerPoint (.ppt, .pps): converted by LibreOffice, headless and with a profile of its own, to .docx, HTML (every sheet, cells kept apart) or PDF;
  - RTF with the RTF reader (Experiment 40), HTML as an HTML body, plain text, CSV and vCard as text, and Internet shortcuts (.url) as the address they point to.
- Images, archives, programs and unknown types are not read, and the reason is recorded. An attachment over 25 MB is not read; text past 20,000 words is cut.
- On the question path, each attachment's text follows its message, labelled "Message 12: ... · attachment “offer.xls”, page 2"; a message shown to the model introduces it with "[Attachment “offer.xls”]". The header lists each attachment as "text read" or "not read" with the reason, and the mailbox card says how many were read. Counts of mentions include attachment text.
- A mailbox read before this change is read again on its next question.

### Two problems found while building

- **LibreOffice crashed** (Windows error 0xC0000409, no output) on every conversion when its profile folder had a long path (156 characters); with a 40-character path the same file converted in 6.6 s. Conversions now run in a short temporary folder.
- **Attachment names were shown as "unnamed"** in message headers since Experiment 39: the mailbox code read the field `file_name`, but the PST reader stores the name as `name`.

### Results on the three public mailboxes (2026-11-10)

| Mailbox | Attachments | Text read | Not read | Time |
|---|---|---|---|---|
| harris-s | 670 (581 links, 61 .doc, 23 .xls, 5 PowerPoint) | 670 | 0 | 50 s |
| bailey-s | 156 (101 .doc, 42 .xls, 5 .rtf, 8 other) | 154 | 2 (.dat, type not supported) | 88 s |
| south-s | 65 (24 .doc, 17 .xls, 17 .rtf, 4 .pdf, 3 .gif) | 62 | 3 (images) | 31 s |
| **All** | **891** | **886 (99.4%)** | **5** | |

Two bailey-s attachments were cut at 20,000 words.

**Check before the model (south-s, indexed with its attachments in 54 s):** for three questions whose answers are only in attachments (a storage open-season spreadsheet, a Kern River notice in RTF, a Northwest Pipeline notice in Word), the answer text was in the messages given to the model each time, inside the attachment.

### Conclusion

Attachments, where much of a case's evidence often sits, can now be questioned and cited like the messages that carry them. Whether answers about them are right is still to be measured on questions written for it; the supervisor's sample mailbox (22 attachments) is checked with the count-only command first.

### The supervisor's sample mailbox (count-only, 2026-11-10)

All 22 of its attachments are images: 14 PNG and 8 JPEG. None has text to read this way, so for this mailbox the attachment reader adds nothing; what its attachments show can only be reached through the photo checks (text in images, descriptions, metadata).

---

## Experiment 45 - Image Attachments

### Why

All 22 attachments of the supervisor's sample mailbox are images (Experiment 44), so none of them could be questioned.

### Method (src/ingestion/emails/attachment_text.py)

- Each image attachment (PNG, JPEG, GIF, BMP, TIFF) is read from a hash-checked copy, like every attachment.
- Images under 120 pixels on a side are not read: in mailboxes they are almost always logos, signature icons and banners.
- Every other image gives a metadata line from the project's photo reader (size, time taken, camera, GPS position, editing software) and the text Tesseract OCR finds in it, such as a screenshot of a document. Images over 3,000 pixels on a side are shrunk on a copy before OCR.
- OCR on a photograph turns its texture into short nonsense, so OCR text is kept only if at least half its words have four or more letters or contain digits.
- **Descriptions (added 2026-11-11):** when the vision model's server is running, each image that is not a logo is also described by it, with the project's photo describer (Experiment 16's prompt: what is visible, visible text, objects, number of people). The description is stored as "Described by the vision model (not text from the evidence): ...", so an answer that rests on it can be told apart from one that rests on the mail itself. On the question page this happens while a mailbox is first read, since the server is running then; at most 50 images per mailbox are described (about 50 s each), and the others say so. The count-only check describes them with `--describe` and prints only how many were described.

### Checks (2026-11-11; public and generated images only)

| Image | Result |
|---|---|
| Generated screenshot, 900 × 260, three lines of text | All 11 words read: "Wire transfer confirmation Amount: $48,250.00 Reference: TX-7781 Beneficiary: Northwind Supplies LLC" (0.4 s) |
| Apollo 11 crew photo, 8,164 × 6,552 (public) | Metadata read ("software: Adobe Photoshop CS3 Windows"). OCR gave 107 words of noise, which the filter left out. 16.7 s before shrinking, 2.7 s after |
| The 3 GIFs of south-s, 528 × 106 | A banner logo; not read as a small image |
| Generated screenshot, described by the vision model | "a wire transfer confirmation with an amount of $48,250.00, a reference number TX-7781, and the beneficiary as Northwind Supplies LLC" (33 s) |
| Apollo 11 crew photo, described by the vision model | "Three astronauts in NASA spacesuits are posing for a group photo, each holding a space helmet"; people visible: 3; text the model saw: "ARMSTRONG; COLLINS; ALDRIN", the name tags OCR had not read (56 s) |

Readable share of words: 0.05 for the photo's OCR noise, 0.91 for the screenshot.

### The supervisor's sample mailbox (count-only, 2026-11-11)

| Image attachments | 22 |
|---|---|
| Small (logos, icons), not read | 14 |
| Read (metadata line, and text where kept) | 8 (7 PNG, 1 JPEG) |
| With photo metadata (EXIF) | 5 |
| With a GPS position | 0 |
| With text kept from OCR | 1 |
| Described by the vision model (run with `--describe`) | 8 of 8 |

Search passages rose from 2,555 to 2,564 with the metadata and text, and to 2,572 with the 8 descriptions. Most of the images (14 of 22) are logos or icons; of the 8 others, one holds readable text, and all 8 now have a description that questions can reach.

### Limits

- The 120-pixel and one-half rules were set on these few images; a scan with very short words, or a large logo, could be judged wrongly.
- What a photo shows (a person, a place, a document on a desk) still needs the photo checks: descriptions, faces and objects.

---

## Experiment 46 - Questions Answered From Attachments

### Setup (2026-11-11)

- **Questions:** 12 whose answers are only in attachments, plus one the mailboxes cannot answer (src/evaluation/file_qa_mail_attachment_questions.json), on harris-s (8) and bailey-s (5). Written from a seeded sample (seed 2031) of the 147 distinct attachments read for text in these two mailboxes, leaving out personal ones (fitness-class schedules). The attachments are Word memos and letters, Excel worksheets and a PowerPoint presentation.
- **Attachment-only, checked:** for each expected answer, its words were found in an attachment and in no message body. Two first choices (Flagstaff, Tularosa) were also in message bodies and were replaced.
- Nothing about attachments had been asked before; only reading checks were run on south-s (Experiment 44). Scored once, with no changes after seeing the result.
- Both mailboxes are read again on their first question, since the corpus now holds attachment text (Experiments 44 and 45).

`python -m src.evaluation.file_qa_benchmark --files-directory C:\Users\lompo\Documents\demo_files\enron --questions src\evaluation\file_qa_mail_attachment_questions.json`

### Results (2026-11-11, scored once, as run)

Passed 10 of 13 (77%, 95% interval 50% to 92%): 9 of the 12 attachment questions (75%) and the question the mailboxes cannot answer. Every answer cited its sources (13 of 13). Median 45.8 s per question; the longest, 314.8 s, includes reading a mailbox again with its attachments.

### Analysis

Nine facts that exist only inside attachments (a memo's author, a notice's closing date, a FERC letter's addressee, figures from a presentation and a worksheet, a demand note's date, a guaranty's effective date) were found and cited. The three misses, judged from the answers (the passages shown to the model were not inspected):

- **att-11** (Forest Oil's state of incorporation): the answer quoted the guaranty's notice address in Denver, so the right attachment was found, but the part shown was not the opening clause that says "a New York corporation". A message is shown in at most 280 words, so only part of a long attachment reaches the model.
- **att-07** (the San Juan Lateral's 2006 subscription level): the figure is in a table row ("San Juan Lateral 95% 95% 93% 90% 76%") whose years are in a header row; the answer used other passages about deliveries. Table rows read as text lose their column headings.
- **att-12** (the barge line's city): the answer described what the mailbox is about, so the question was most likely read as an overview, the same instability as in Experiments 39 and 42.

### Conclusion

Attachments answer questions: 9 of 12 facts found only in them were answered and cited. What remains is reach inside long attachments (showing the part that holds the answer, and keeping table headings with their rows) and the reading step's habit of calling a precise question an overview.

---

## Experiment 47 - E-mail in the Pipeline

### Method

Two pipeline stages, in a group of their own (`python -m src.run_pipeline --only emails`):

- **mailboxes** (src/ingestion/emails/pst_collection.py): reads every PST under the evidence folder with the PST reader into outputs/source_documents/emails, one record per message, reads the attachments' text (Experiment 44) and adds it to each record as "attachment" blocks labelled with the attachment's name. The entity, search and timeline stages already read every record under outputs/source_documents, so e-mails reach them like documents. Vision-model descriptions are left to the question page.
- **email_network** (src/analysis/relationships/email_network.py): from the headers, one entry per sender and recipient (To and Cc) pair, with how many messages went between them, the first and last, and up to five records to check them in; and a message timeline, one event per message in time order, with placeholder dates listed last and marked. People are keyed by address when there is one, else by name; names alone never merge two people (Decision 46). Saved as JSON and CSV in outputs/email_network. Both stages print counts only.

### Check on a public mailbox (south-s, 2026-11-11, all folders outside the project)

| | |
|---|---|
| Messages read (unreadable) | 246 (4) |
| Attachments, read for text | 65, 62 |
| Attachment text blocks added | 8,464 |
| People (by address or name) | 665 |
| Sender-recipient pairs | 1,124 |
| Messages without a sender / without recipients | 8 / 11 |
| Time span | 9 June 2000 to 30 November 2002 |
| Time for both stages | 33 s |

The largest pairs are an announcement list (27 messages), the owner writing to a sports-league contact (26) and a pipeline's scheduling notices to the owner (17), each with its first and last date.

### Caution

Spreadsheet attachments are long: 62 attachments gave 8,464 text blocks, so the entity stage will take much longer on mailboxes like this one. When e-mails first reach the entity stage, the document count pinned by the regression test (104 documents) changes and must be checked and updated.

### First run on the evidence folder (2026-11-11)

The mailboxes stage stopped on its first file: a file named .pst in the evidence folder is not a mailbox (most likely a test file from building the PST reader), and the reader's error ended the stage. Such files are now counted ("could not be opened") and passed over, so one bad file does not stop the others.

Run again (commit 1476fce), counts only:

| mailboxes | |
|---|---|
| PST files found / could not be opened | 3 / 1 |
| Messages (unreadable) | 101 (0) |
| Attachments / with text (image metadata or OCR) | 22 / 8 |
| Attachment text blocks added | 9 |

| email_network | |
|---|---|
| People (by address or name) | 45 |
| Sender-recipient pairs | 43 |
| Messages without a sender / without recipients | 0 / 0 |
| Placeholder dates | 0 |

Both stages took 4.3 s. The two readable mailboxes are the supervisor's sample (100 messages) and a one-message test mailbox used when the PST reader was first built (2026-10-20). With 43 pairs for 101 messages, the sample is mostly mail its owner received, as the count-only check found (42 senders, 11 recipients; Experiment 40).

**Entity stage on e-mail, tried first on 20 public harris-s messages (outside the project):** it read the e-mail records with no change, took 34 s for the 20 including loading the models, and skipped the PST reader's summary files, which have no file name or hash. The most frequent entities were the public dataset's licence footer (ZL Technologies, the Creative Commons address), which is in every public message and in no case mail; no entity came from the header's folder lines.

**Entity stages on the evidence folder (commit 38a2bac):** all 14 stages from entity analysis to the audits succeeded in about 11 minutes (entity analysis 393 s, search index 195 s). The entity store now holds 205 documents: the 104 of the regression baseline and the 101 e-mail records. The regression test (tests/test_entity_pipeline_regression.py) now checks its pinned counts on the documents alone, with e-mail occurrences removed, since the disambiguation rules apply to one occurrence at a time; a further test checks that the whole store adds up (104 documents plus the e-mail records) and passes the integrity check. If the 104 documents still give every pinned count, the document pipeline is unchanged by e-mail.

**Result (2026-11-11):** all 5 regression tests passed. The 104 documents give every count pinned before e-mail was added (entities, occurrences, the 26 disambiguation rule counts, provenance and the relationship filter), and the whole store adds up to 104 documents plus the e-mail records and passes the integrity check. E-mail joined the entity, relationship, timeline and search stages without changing what they find in the documents.

---

## Experiment 48 - OCR on Scanned Documents, and the OCR Filter

### Why

Image attachments are read with Tesseract OCR, and the text is kept only if at least half its words look like real words or numbers (Experiment 45). Both were set on a few images. This measures them on public data with known text.

### Data (outside the project, in C:\Users\lompo\Documents\demo_files)

- **FUNSD:** 199 scanned forms with every word given (Jaume, Ekenel and Thiran, ICDAR-OST 2019), downloaded from the authors' site; terms: non-commercial research and education only. dataset.zip, SHA-256 c31735649e4f441bcbb4fd0f379574f7520b42286e80b01d80b445649d54761f. Only the images and annotations were extracted.
- **SROIE:** scanned receipts with every text line and four key fields (company, date, address, total), from the ICDAR 2019 SROIE challenge, as grouped on Kaggle (urbikn/sroie-datasetv2, version 4); the Kaggle page states no license, so the challenge's own terms apply. archive.zip, SHA-256 e4502ab884e5fe49e138673f16f6fa72ae0d5fa1d59a2b59a860a2d75e534844. Only the images and text files were extracted; the LayoutLM model in it, stored as PyTorch pickles that can run code when loaded, was left out. The 347 test receipts are used.
- **Photographs without text:** 200 photos drawn at random (seed 2032) from Labeled Faces in the Wild, the public news-photo set of the face tests.

### Method (src/evaluation/ocr_benchmark.py)

Each image is read with the same OCR call as image attachments (shrunk on a copy above 3,000 pixels). For a document: the share of its true words OCR found (recall) and of OCR's words that are true (precision), as bags of words, since OCR reads in its own order; for a receipt, whether its total and date are in the OCR text exactly, spaces and capitals aside. For every image: whether the filter keeps the text (at least 3 words, at least half of them readable). The filter's rules were set before these data were seen.

`python -m src.evaluation.ocr_benchmark --funsd C:\Users\lompo\Documents\demo_files\funsd --sroie C:\Users\lompo\Documents\demo_files\sroie --photos C:\Users\lompo\scikit_learn_data\lfw_home\lfw_funneled`

### Results (2026-11-11)

| | FUNSD forms (199) | SROIE receipts (347) | Photos without text (200) |
|---|---|---|---|
| True words found by OCR (median / over all words) | 57% / 54% | 80% / 75% | |
| OCR words that are true (median) | 63% | 75% | |
| Exact total in the OCR text | | 281 of 347 (81%) | |
| Exact date in the OCR text | | 265 of 347 (76%) | |
| Text kept by the filter | 170 of 199 (85%; 95% interval 80% to 90%) | 315 of 347 (91%; 87% to 93%) | 0 of 200 (0%; 0% to 2%) |
| Seconds per image (median) | 0.31 | 0.45 | 0.04 |

### Analysis

- **OCR reads receipts better than forms:** three quarters of a receipt's words against about half of a form's. The FUNSD forms are old, noisy scans with handwriting and stamps. On receipts the exact total came through in 81% and the exact date in 76%, so a search for an amount or a date in an image attachment finds it about four times in five.
- **The filter never kept photo noise:** 41 of the 200 photos gave 3 or more OCR words, and the readable-share rule dropped every one.
- **The filter drops some documents:** 29 forms (15%) and 32 receipts (9%). Most of them were read badly anyway: the true words OCR found had a median of 32% (forms) and 33% (receipts) in the dropped ones, against 61% and 81% in the kept ones, and 10 receipts gave under 3 words. But 24 of the 546 documents (4%) had at least half their words read correctly and were still dropped; that is text an investigator would want.

### Conclusion

On public scans the OCR path works: receipts mostly come through, with their totals and dates, and the filter kept no photo noise. Its one cost is 4% of documents that were readable but dropped. Lowering the bar would be set on these 546 documents, so it would have to be measured on the 626 SROIE training receipts, which have not been used, and a new sample of photos.

---

## Experiment 49 - The NIST CFReDS Data Leakage Case

### Data

NIST's Computer Forensic Reference Data Sets (CFReDS) "Data Leakage Case" (2015; answers v1.32, 2018): a manager, "Iaman Informant", leaks his company's confidential files to "Spy Conspirator" by e-mail, cloud storage, a USB stick and a CD-R, and is caught at the security checkpoint. Public forensic training data, kept in C:\Users\lompo\Documents\demo_files\cfreds_leakage:

- the PC as a raw image (cfreds_2015_data_leakage_pc.7z.001-003, Windows 7, 20 GB), the USB stick RM#2 (rm#2.7z) and the CD-R RM#3 (rm#3_type2.7z): all five downloads matched the SHA-1 values NIST publishes;
- NIST's 60 questions with their answers (leakage-answers.pdf).

Everything was read with 7-Zip from copies: the archives were unpacked, the PC image's main partition was extracted as a file, and single files were extracted from it. The partition table (100 MB and 19.9 GB NTFS) matches NIST's answer to Q2.

### What the assistant can be asked

Of the 60 questions, 6 are about what e-mails and documents say, which the assistant reads: Q18 (e-mail program), Q19 (where the mailbox file is), Q20 (the suspect's account), Q21 (all his e-mails), and the e-mail parts of Q58 (timeline) and Q59 (leak methods). The other 54 are about traces the operating system keeps: the registry, event logs, browser history, USB plug-in records, Windows Search and Volume Shadow Copies, the recycle bin, deleted and hidden files, Google Drive's sync logs and CD burning. The assistant reads none of these yet.

### The mailbox, before any question

- **Q19:** the suspect's mailbox is an Outlook offline file, Users\informant\AppData\Local\Microsoft\Outlook\iaman.informant@nist.gov.ost (16.8 MB). This is the path NIST gives in its considerations for Q19 (from the registry); the path printed as its answer has \Office\ in place of \Outlook\.
- **Q21:** the PST reader opened the OST with no change (the format is the same): 14 items, 11 e-mails and 3 Outlook synchronization logs, in Inbox (5), Sent Items (2), Deleted Items (4) and Sync Issues (3), all between iaman.informant@nist.gov and spy.conspirator@nist.gov from 23 to 25 March 2015. NIST lists 12 e-mails: the reader found 11, with their times, senders, recipients, subjects and bodies, and the 4 deleted ones in Deleted Items. The twelfth, "It's me" with two Google Drive links, survives only in the unused area of the OST, where NIST recovered it by carving; the reader does not carve, but the e-mail's text is quoted in the reply to it ("RE: It's me").
- **The suspect's own sent e-mails** name their sender by an Exchange directory address ("/o=ExchangeLabs/.../cn=...-iaman", address type EX) and the name "iaman"; Outlook stored no SMTP address for them, so the records keep what the file holds.
- `.ost` files were accepted only as `.pst` until now; the question page, ask_file, the mailboxes stage and the count-only check now take both.

### Test

12 questions about this mailbox (src/evaluation/file_qa_leakage_questions.json), each with its expected answer taken from NIST's answers and the NIST question it comes from: the account (Q20), the e-mail program (Q18), who he wrote to and how many e-mails Spy Conspirator sent (Q21), a list of the e-mails (Q21), and seven questions on what the e-mails say about the leak (Q21, Q59). Written before the question path was run on this mailbox; scored once.

`python -m src.evaluation.file_qa_benchmark --files-directory C:\Users\lompo\Documents\demo_files\cfreds_leakage\extracted --questions src\evaluation\file_qa_leakage_questions.json`

### Results (2026-11-11, scored once, as run)

Passed 8 of 12 (67%, 95% interval 39% to 86%). Every answer cited its sources (12 of 12). Median 19.3 s per question.

| Kind | Passed |
|---|---|
| Account and e-mail program (Q20, Q18) | 2 of 2 |
| Count: e-mails sent by Spy Conspirator (Q21) | 1 of 1 |
| What the e-mails say (Q21, Q59) | 5 of 7 |
| Who he wrote to (Q21) | 0 of 1 |
| List of the e-mails (Q21) | 0 of 1 |

Answered: the account iaman.informant@nist.gov, Outlook, 6 e-mails from Spy Conspirator (counted from the headers), the Google Drive links he sent in "It's me" (read from the quoted text of the reply, since the e-mail itself was deleted), why he could not send everything over the internet, the warning that a USB device may be easily detected, the date of "It's done. See you tomorrow", and what Spy Conspirator answered after the sample.

### Analysis

- **Who the suspect is:** asked who the suspect wrote to, the model answered "iaman", the suspect himself. Nothing tells the assistant whose mailbox it is; the owner is plain from the file name, the recipients of the mail he received and the synchronization logs, but the card does not say it.
- **Listing and folder questions:** a list of all the e-mails (Q21) and the e-mails in Deleted Items cannot be answered from four messages; the model listed 3 of the 11 and, for Deleted Items, read synchronization logs. These are questions about the headers (dates, senders, subjects, folders) that code can answer exactly, as it already does for counts.
- **Reach inside a message:** asked how Spy Conspirator wanted the rest of the data delivered, the model quoted his "Last request" e-mail; the answer ("U can directly deliver storage devices that stored it") is quoted further down in the suspect's reply, which the part shown did not reach. This is the same limit as in Experiment 46.

### Conclusion

On a case NIST built and answered, the assistant gave NIST's answer to 8 of 12 questions about the suspect's e-mail, all with citations, and the reader recovered 11 of the 12 e-mails NIST lists. Two gaps are specific and fixable: the card should name the mailbox's owner, and listing questions (all e-mails, those in a folder, between two people or two dates) should be answered by code from the headers, like counts. The larger gap is the 54 questions about operating-system traces, which the assistant does not read.

---

## Experiment 50 - The Mailbox's Owner, and Listing Questions

### Changes (2026-11-11), from the misses of Experiment 49

- **The owner on the card** (`mailbox_owner` in src/rag/mailbox.py): in order, an address in the file's name (Outlook names offline files after their account); else the person who receives at least 30% of the messages with recipients outside the sent folders; else the sender of the sent folders; otherwise nothing is claimed. The card says it as "most likely", with where it comes from and how the owner's own sent mail names the sender. Mailbox questions are told that a question about "the suspect" or "the user" without a name is usually about that owner.
- **Listing questions answered by code from the headers** (`list_messages`): "List the e-mails between A and B", "show me the messages from X / to X", "which e-mails are in the Deleted Items folder", in time order with date and time, sender, recipients, subject and folder, up to 30 in the answer and the first 8 as sources. "The suspect" or "the owner" is read as the card's owner, and the answer says so. A question about what messages say ("which e-mails mention ...") is left to the model.

### Checks (by code, no model)

| Mailbox | Most likely owner | From |
|---|---|---|
| NIST Data Leakage (OST) | iaman.informant@nist.gov; sent mail signed "iaman" | the file's name |
| harris-s | Harris Steven | receives 224 of the 604 messages with recipients |
| bailey-s | Bailey Susan; sent mail signed "susan", "bailey" | receives 169 of the 516 |
| south-s | steven | the sender of the sent folders |

On the NIST mailbox, "List the e-mails between the suspect and Spy Conspirator" now gives the 11 e-mails of NIST's answer to Q21 that the reader recovered, in time order with their folders, and "Which of the suspect's e-mails ended up in the Deleted Items folder?" gives the 4 in Deleted Items. Both were missed in Experiment 49, which they were built from, so these checks are not a fair measure.

### Development check: the 12 NIST questions again (2026-11-11)

Passed 8 of 12 again, with a different 8. The listing (leak-05) and Deleted Items (leak-12) questions now pass. Three others:

- **A bug of this change:** "Which e-mail program does this mailbox come from?" (leak-02, passed before) was taken for a listing question, because "which e-mail" matched as "which e-mails", and the answer listed the 14 messages. Listing now needs the plural ("which e-mails", "list the messages"); of the 121 questions in all seven question sets, only the two listing questions are now taken as such.
- **leak-03** ("Who did the suspect exchange e-mails with?"): the answer is now the right person, "spy", where it was the suspect himself; it gave his display name, not the address spy.conspirator@nist.gov the expected word needs, so it still counts as missed.
- **leak-11** ("What did Spy Conspirator say after receiving the sample?") passed before and now quoted his earlier message ("Good, job.") instead of his reply to the sample ("Okay, I got it."): the answers vary from run to run. leak-08 is the same miss as before (the answer is quoted further down a reply than the part shown).

Since the changes were built from these questions, the fair measure is new owner and listing questions on mail they were not set on.

---

## Experiment 51 - Owner and Listing Questions on Mail They Were Not Built On

### Setup (2026-11-12)

10 questions on the three public mailboxes (src/evaluation/file_qa_mail_owner_list_questions.json): whose mailbox it is (3, answered by the model from the card), and listing (7, answered by code): the messages in a folder, from a person, or between two people, one of them "the owner". The owner and listing code was built on the NIST mailbox (Experiment 50) and had not been run on these questions. Expected numbers were counted by plain text matching over the PST reader's records, not with the listing code:

- harris-s Drafts 12; bailey-s Sent Items 15; south-s Drafts 7;
- messages from Sara Shackleton (bailey-s) 31, from Miki Bode (south-s) 8;
- between Sara Shackleton and Louis Dicarlo (bailey-s) 35;
- between the owner of harris-s and Mary Kay Miller 12, counting the owner's messages stored under "harris" alone; 10 of them carry his full name.

Scored once, with no changes after seeing the result.

`python -m src.evaluation.file_qa_benchmark --files-directory C:\Users\lompo\Documents\demo_files\enron --questions src\evaluation\file_qa_mail_owner_list_questions.json`

### Results (2026-11-12, scored once, as run)

Passed 9 of 10 (90%, 95% interval 60% to 98%): the owner of all three mailboxes (3 of 3), every folder listing (3 of 3) and every listing by sender (2 of 2), and one of the two listings between two people. Every answer cited its sources. The listings, answered by code, took a median of 0.3 s.

The miss is the one foreseen when the expected numbers were counted: between the owner of harris-s and Mary Kay Miller the code listed 10 messages, those that carry the owner's full name, and left out the 2 in which he is stored only as "harris". The owner is found from the mail he receives ("Harris Steven"), and this mailbox has no sent folder from which his short form could be learnt.

### Analysis

Listing applies two rules where counts apply one (Decision 46): for "the owner" it takes only full matches, and for a named person it takes partial matches too, without saying so. Both should do what counts do: list the messages with the full name, and give apart those with only part of it, with the forms found, so the investigator decides.

**Change made after the test (not measured on it; Decision 46, update):** listings now do this. The harris-s question gives the 10 messages with the owner's full name, then "2 more were found where a name matches only in part, “harris” (2) ... which may or may not be the same person", so all 12 are shown and the 2 are flagged. The test still counts it as missed, since it expects one list of 12, and these questions have now been seen.

---

## Experiment 52 - Tables, and Reaching Inside Long Messages

### Changes (2026-11-12), from the misses of Experiments 46 and 49

- **Table rows keep their headings** (src/ingestion/emails/attachment_text.py). A Word table row or a spreadsheet row is written with each value next to its column heading ("Buyer NOBLEGASMARKET; Seller ENA; Deal No. QR4832.1; ..."), and a row label under an empty corner cell leads its row. Spreadsheets are read cell by cell from LibreOffice's HTML. A table typed as text under a row of years ("2002 2003 2004 2005 2006") is paired the same way: "San Juan Lateral: 2002 95%; 2003 95%; 2004 93%; 2005 90%; 2006 76%", the row of Experiment 46's miss, which turned out to be lines of text, not a Word table. A form laid out in a grid ("COUNTERPARTY: ... ADDRESS: ...") is left as it is: pairing is used only when most rows fill most columns, since it scrambled the barge line's credit worksheet on a first try.
- **The paragraphs a question needs** (src/rag/mailbox.py): within each message shown, the paragraphs sharing the most words with the question (at least two) are picked along with those the search found, attachments included; and each paragraph found now brings only the line above it (when it says who wrote it) and the paragraph after it, so a second paragraph is not crowded out by the first one's surroundings.
- Mailboxes read before are read again on their next question (corpus version 5).

### Test (2026-11-12)

7 questions on attachments not used in Experiment 46 (src/evaluation/file_qa_mail_table_deep_questions.json), from a seeded sample (seed 2033): 4 on values in tables (two spreadsheets of monthly variances and gas flows, a deal list) and 3 on facts more than 350 words into long agreements and confirmations. Each answer's words are in an attachment and in no message body; a first choice (a revenue forecast) was also in two message bodies and was dropped. Scored once.

`python -m src.evaluation.file_qa_benchmark --files-directory C:\Users\lompo\Documents\demo_files\enron --questions src\evaluation\file_qa_mail_table_deep_questions.json`

### Results (2026-11-12, scored once, as run)

Passed 3 of 7 (43%, 95% interval 16% to 75%): 1 of the 4 table questions (the July 2000 volume scheduled at SOCAL Needles) and 2 of the 3 deep ones (the annex governing Performance Assurance, the return of Confidential Information). Answers with citations: 6 of 7. Median 51.3 s per question, the mailboxes being read again with the new tables.

### Analysis

After scoring, each missed attachment's message was checked without the model: was the answer in the part of the message shown, with the paragraphs the question's words pick?

- **Shown but misread (2).** tbl-01: the row "Total Current Month Variance: Estimate $15.122; Forecast $15.272; Variance $0.148" was shown, and the answer gave the estimate; the question was also ambiguous, since "Variance" names both the row and a column. tbl-04: deal VZ7397.1's row, with "Price US 3.00000", was shown among other deals, and the answer said the price was not stated. Long rows of paired values are hard for the model to read.
- **Not shown (2).** deep-01: the definition of a British Thermal Unit is paragraph 25 of a 67-paragraph agreement; the paragraphs picked were those sharing the agreement's own title words (Questar, Southern Trails, hub, interconnect, agreement), which are in many of its paragraphs, while the rare words that point to the answer counted no more. tbl-02: the question says "March 2001" and the spreadsheet "Mar-01", so the right row shared no more words with the question than the other months' rows.

### Conclusion

Keeping headings with table rows put the values where the model can see them, but in two of four cases it then read the wrong one or none. The paragraph picking should weight a word by how rare it is within the message (a word in every paragraph of an agreement says little), and month and year written differently ("March 2001", "Mar-01", "3/2001") should match. Both are to be measured on new questions.


---

## Experiment 53 - Timelines, and Files Made on Request

### Changes (2026-11-15), from the onsite supervisor's suggestion

The supervisor asked for two things: that the assistant can put requested information in a spreadsheet, a PDF or a document, and that it can lay out a timeline of a discussion between two or more people ("this was said at this time").

- **Timelines of messages, by code from the headers** (`timeline_messages` in src/rag/mailbox.py). "Create a timeline of the discussion between A and B", "Show the chronology of his conversation with X", "Give me a timeline" use the same filters as listings (folder, sender, recipient, between two people, "the suspect" read as the card's owner) and the same rule for partial names (Decision 46). Each message gives its time, sender, recipients, subject and the start of what the sender wrote (30 words). A question about a schedule ("What is the timeline for the pipeline repairs?") is still answered by the model: a timeline is built only when one is asked for (create, give, show, ...) or the question is about messages or people.
- **A reply's own words stop where the quoted message starts** (`own_words`): at "-----Original Message-----", at Outlook's inline "From: X Sent: ..." and at "On ..., X wrote:". The timeline says whose earlier message the reply quotes, and when it was sent.
- **Timelines of documents, by the model.** For a PDF or Word file, the passages are the six with the most dates, in document order, and the two best search matches; the model is asked for one dated event per line ("date — what happened [Source n]"), and those lines are drawn as a timeline. These are the model's reading, and the answer says so.
- **Files made on request** (src/rag/exports.py): an Excel spreadsheet, a CSV file, a PDF or a Word document. A request is recognised when the question starts as one (create, put, export, give me, can you ..., I need ...) and names a format after "in", "as", "into", "to" or "a": "List the e-mails in the Deleted Items folder in a spreadsheet", "Create a PDF with a timeline of the messages from X", "Export that to Word". The question is answered without those words and the answer is written to the file: a list or a timeline as a table (one row per message), any other answer as its text with its list items as rows, then the notes and the cited sources. "Put that in a PDF" uses the previous answer as it was shown, without asking again. Every file names the file asked about, the question and the time it was made, and says that it is a lead to verify.
- **The page** draws a timeline (by day, one colour per sender, deleted messages and partial names marked, each entry with its source) and shows a download button for a file made on request. Files are saved in the page's work folder and served only to the page.

### Checks (2026-11-15, by code, no model, on the public NIST mailbox)

These were run on the mailbox the listing code was built on (Experiment 50), so they show that the parts work, not how well they do on new mail.

- **Timeline between the suspect and Spy Conspirator:** 11 messages, from 23 Mar 2015 17:29 UTC to 24 Mar 2015 21:05 UTC, the same 11 as the listing in Experiment 50. The 5 addressed only to "spy" are marked as partial name matches. In 6 replies the quoted message was cut off; for example "RE: Hello, Iaman" shows "Successfully secured." and that it quotes spy's message sent Monday, March 23, 2015 1:29 PM. Before the cut, the same entry ran on into spy's words ("Successfully secured. From: spy Sent: Monday ...").
- **Whole-mailbox timeline:** 14 messages, including 3 Outlook synchronisation logs, from 23 to 25 Mar 2015.
- **Files:** the timeline was written in all four formats. LibreOffice opened the spreadsheet (converted to CSV, rows intact) and the Word file (2 landscape pages); PyMuPDF read the PDF back (2 landscape pages, table, notes and sources). A first Word version gave every column the same width in LibreOffice, which reads the table's column grid rather than each cell's width; both are now set, by the length of each column's text.
- **Reading requests:** of 20 phrasings tried, every request was recognised with the right format, and none of 6 questions about a file was taken for one ("Summarize the PDF", "What does the PDF say about the budget?", "Did he create a spreadsheet?", "Is there a spreadsheet attached?", "Give me a summary of the document", "List the e-mails in the Deleted Items folder"). "Export to Word" first left "Export" as the question; it now counts as "that", the previous answer.
- **In the browser** (a copy of the page working in a scratch folder): the timeline was drawn in 0 s of answering after 58.2 s spent reading and indexing the mailbox on the first question; "List the e-mails in the Deleted Items folder in a spreadsheet" gave the 4 messages and a spreadsheet; "Put that in a PDF" gave a one-line reply and the PDF (4 rows). The download was served as an attachment of the right type (5,879 bytes for the spreadsheet). "Put that in a spreadsheet" first drew the whole timeline a second time; such a reply is now one line and the file.
- **Tests:** 18 new tests (tests/test_timelines_and_exports.py), and the listing tests updated for the rows listings now return.

### Not yet measured

- Document timelines need the model, which was not running: they are to be measured on documents with known dates, with questions not used to build them.
- Whether investigators find the files useful as they are: the first look is the supervisor's.


---

## Experiment 54 - Timelines of Documents, Checked by Code

### What the first run showed (2026-11-15)

Asked "Create a timeline of the events" about the fictional incident report (a public demo file whose text has its own timeline of 8 events), the model answered 6 lines with four problems:

- **A citation to a passage that was not given:** "[Source 10]", with 9 passages. The sixth passage was labelled "Paragraph 10"; the model most likely took that for the source number.
- **One event twice:** the guard seeing the van, once without a time and once at 02:10.
- **Wrong order within a day:** 07:40 before 02:10; and the gate entry's time (22:15) was left out though its passage gives it.
- **3 of the report's 8 timeline events missing** (02:25 CCTV, 06:30 cleaner, 13 October van traced). They never reached the model: passages were chosen by how many dates they held, and only years counted, so the one-line timeline entries (one year each) lost to the summary paragraphs. Of the 8 entries, 2 were among the passages.

On the page, a mailbox timeline (answered by code) took 20.1 s to answer: the answer function loaded the search libraries before anything else, which takes 10.5 s on a warm start, though counts, lists and timelines answered by code need none of them.

### Changes

- **Timelines of documents move to src/rag/timelines.py.** The model's lines are read as events, then checked by code: a time given after the date ("12 October 2026 — 07:40 — ...") joins the date; a missing time is added when the cited passage gives exactly one right after the same date ("11 October 2026, 22:15: ..."); two lines on the same day that share at least 60% of their words, and do not give two different times, are one event; and when every date can be read, the events are put in date and time order. Dates written only in numbers ("3/4/2015") are not read, since the day and the month cannot be told apart. The answer is rewritten from the events, and the note says what the code did.
- **Passages for a document timeline:** times count as well as dates, and passages are taken up to 1,100 words (at most 14) instead of six. On the report, the passages now hold all 8 timeline entries.
- **Citations to passages that were not given** are removed from any answer, and the sentence is cited again where a passage is close (as for uncited answers, Decision 36); the answer says so.
- **The search libraries load only when needed,** and the page loads them in the background when it starts.

Replayed through the new code, the model's answer from the first run becomes, in order: 11 October 22:15 gate entry [5], 12 October 02:10 the van [6], 12 October 07:40 the report [1], 14 October the arrest [3], 15 October the charge [4]. This is a development check on the answer the changes were built from.

### Fresh check (2026-11-15, scored once, as run)

Two documents not used to build the changes, with the expected events written down before the run: the public Katz v. United States opinion (28 pages; its own dates are argued 17 October 1967 and decided 18 December 1967) and a fictional witness statement written for this check (9 events, given out of order, in different forms, one only as "23:52 the night before").

| Document | Required events found | Wrong events | Order | Citations | Answering |
|---|---|---|---|---|---|
| Witness statement | 8 of 9 | 0 | right | all to the right passage | 90.8 s |
| Katz v. United States | 0 of 2 | (none listed) | none | none | 129.6 s |

On the statement, the model placed "23:52 the night before" on 3 March, and missed only "statement taken on 9 March", whose passage it was given. On Katz, it wrote "1928, 1942, 1967, 1967, ..." until it was stopped, with no event and no citation. Its passages were dense with years: the running head "OCTOBER TERM, 1967" on each page and the years of the cases the opinion cites.

Two documents and one question each: this says the approach works on a narrative with dated events and fails on a legal opinion, not how often either happens.

### Changes after the fresh check (not measured on it)

- **An answer that repeats itself** (one word over 40% of a long answer, or fewer than one word in ten distinct) is not shown; the page says the model could not answer and suggests a narrower question.
- **A date found in at least 30% of a document's passages** (a running head) no longer counts when choosing passages for a timeline.
- An empty time left by the model ("2019, —") no longer leaves a comma, and the note says the events were reordered only when they were.

These are to be measured on documents not yet used, including another court opinion.


---

## Experiment 55 - Each Event's Date Checked Against Its Source

### The second run on the report (2026-11-15)

With the changes of Experiment 54, the same question on the fictional report gave all 8 events of the report's own timeline (5 before), in order and with their times, in 151.2 s. One line was wrong: "11 October 2026, 02:10 — security guard Aisha Bello sees a grey Ford Transit van [Source 7]", where Source 7 says 12 October; the right line was also there, citing the heading "Timeline". The merge of Experiment 54 did not catch it, because the two lines had different dates.

### Changes

- **Each event's date is checked against the passage it cites.** If the passage does not give that date, the event is cited to the passage that gives the date and holds at least half of the event's words, if there is one.
- **The same line under two dates:** when two lines share most of their words, do not give two different times, and only one has a date its source gives, the other is left out.
- **An event whose date no passage gives is kept and marked** ("date not found in its source"): the model may have worked it out, or be wrong. The page shows the mark, and exported files have a column for it.
- The model is asked for each event in at most 15 words, since copying whole sentences made the answer slow (151.2 s).

### Checks (development: answers already seen)

- **The second run on the report**, replayed with its 17 passages: the 8 events of the report, each citing the passage that states it. The code cited the 02:10 line to Source 7, left out the 11 October line, and put the events in order.
- **The witness statement of Experiment 54**, replayed: the first version of the rule left out the correct "3 March 2026, 23:52" (worked out from "23:52 the night before"), because the model had copied the same sentence for the 08:10 line. Lines giving two different times are now never one event; the 23:52 line is kept, and marked as a date not found in its source.
- 592 tests pass, 2 of them new for these cases.

Both checks use answers the rules were built from; the fair measure is new documents.


---

## Experiment 56 - Rare Words and Dates When Choosing Paragraphs

### Changes (2026-11-17), from the misses of Experiment 52

- **A word counts by how rare it is in the message** (`keyword_focus` in src/rag/mailbox.py). The paragraphs shown from a message (two at most, attachments included) were those sharing the most words with the question, every word counting the same. Each shared word now counts by its inverse document frequency among the message's own paragraphs, as in BM25: log(1 + (N - n + 0.5) / (n + 0.5)), where N is the number of paragraphs and n the number holding the word. In a 71-paragraph agreement, a word in 60 paragraphs counts log(1 + 11.5/60.5) = 0.17, and a word in one paragraph log(1 + 70.5/1.5) = 3.87.
- **Dates written differently match.** "March 2001", "Mar-01", "Mar '01", "3/2001" and "2001-03" all give the search term "ym200103"; a full date such as "3/15/01", "15-Mar-01" or "March 15, 2001" also gives "ymd20010315". Forms that are not clearly dates are left alone: "Mar 01" may be the first of March, and "Decided 2001" is not December. Two-digit years below 50 are read as 20xx. Dates count in choosing paragraphs and in ranking messages, and a paragraph that shares a date with the question needs no second shared word.

### Development check (questions already seen)

Experiment 52's 7 questions, without the model: for each message holding the expected answer, is the answer in the part of the message shown when only the keyword choice of paragraphs is used (the search's own paragraphs left out, to isolate the change)?

| | Old choice | New choice |
|---|---|---|
| Answer shown, of 7 questions | 5 | 7 |

- tbl-02 ("March 2001" against "Mar-01") and tbl-03 ("July 2000" against "Jul-00") are now shown.
- deep-01: its expected word ("59") is in 86 messages, so the table above says nothing about it. In the agreement's own message (71 paragraphs), the old choice took paragraphs 3 and 15 and missed the definition in paragraph 25; the new choice takes 3 and 25, and the definition is shown.

These questions were used to find the causes, so this shows the changes do what they were meant to, not how much they help.

### Fresh test (to run)

7 new questions (src/evaluation/file_qa_mail_dates_deep_questions.json), written before any run, on attachments drawn at random (seed 2034) among those no earlier mail question used:

- 3 on spreadsheets whose months are written differently from the question: the estimated cost of the project due "May 2003" (the sheet says "May-03"), Transwestern's flow in "December 2000" ("Dec-00"), and a swap's value for "April 2002" ("01-Apr-02"). All 4 spreadsheets with such months were drawn; a personal check register was left out.
- 4 on facts deep in long documents, from about word 440 to word 6,370: an ISDA amendment, a guaranty, a regulatory answer and a user guide. Of the 6 drawn, the Questar agreement (used in Experiment 52) and a second copy of one document were left out.

Each answer is in an attachment and in no message body. The guarantor's state (Oregon) is also in 12 other Enron Corp. guaranties, so that question is easier.

`python -m src.evaluation.file_qa_benchmark --files-directory C:\Users\lompo\Documents\demo_files\enron --questions src\evaluation\file_qa_mail_dates_deep_questions.json`

Tests: 8 new (tests/test_dates_and_rarity.py); 600 pass in all.

### Results (2026-11-17, scored once, as run)

Passed 3 of 7 (43%, 95% interval 16% to 75%): 1 of the 3 table questions (the swap's value for April 2002) and 2 of the 4 deep ones (the guarantor's state, the check mark in the user guide). Answers with citations: 6 of 7. The reading step rewrote 5 questions. Median 62.1 s per question, longest 127.8 s.

### Analysis

After scoring, each miss was replayed in the scratch folder on the same public mailboxes: the reading step ran on the model as in the test, and the prompt of the answer step was captured instead of sent, to see whether the answer was in front of the model.

- **tbl-06, shown but garbled.** The answer was in the prompt, in a row that read "Oct-01 Dec-00; 945 1,105; ...". The sheet's headings ("TW", "El Paso", ...) each span three columns, so their row had 5 of 13 cells filled, and the first data row ("Oct-01 | 945 | 1,090 | 87% ...") was taken as the heading row: every value was paired with a number. The model answered that there was no December 2000 data.
- **tbl-05, right message, wrong paragraphs.** The answer row ("Kern River ... 1.26 Billion ... May-03") shared only its date with the question. Two heading rows shared four words each ("estimated", "cost", "in-service", "date") and took both places, though the message's opening already showed most of them. The model answered with the $155 million of a row it was shown (Questar).
- **deep-04, right message, wrong paragraphs.** The search words said "increase" and the paragraph "increasing", which the word trimming kept apart ("increase" against "increas"). Both places went to the paragraphs that repeat the agreement's title.
- **deep-06, right document, answer cut off.** The reading step's search words left out "offer" and "issue". With the question's own words the answer paragraph is chosen, but it was still cut: the first paragraph found brought its long neighbour into the 280 words first.

### Conclusion

Rare words and dates did not raise the score: 3 of 7, as in Experiment 52. In three of the four misses the right message was chosen and its answer paragraph was not shown, for four distinct reasons (column headings outscoring a dated row, word endings, search words that drop the question's words, and the window's order); in the fourth, a table was read wrongly. These are fixed in Experiment 57 and measured on new questions.


---

## Experiment 57 - Choosing Paragraphs by What They Add, and Table Headings

### Changes (2026-11-17), from the misses of Experiment 56

- **Word endings** (`stem` in src/rag/mailbox.py): after "ing", "ed" or "s", a final "e" is dropped from words of five letters or more, so "increase", "increasing" and "increased" are one word, as are "agree" and "agreed", "issue" and "issued". "rate" and "rates" stay together.
- **A paragraph earns its place by what it adds** (`keyword_focus`). The message's opening (its first 60 words) is always shown, so its paragraphs are not chosen, and the words they share with the question count as shown. The first place goes to the best paragraph sharing the question's date, if any; otherwise, and for the second place, to the paragraph whose shared words not yet shown weigh most (rarity within the message, a date counting double). A date names the row or the event asked about, where words such as "estimated cost" name a column.
- **The question's own words as well as the reading step's search words** choose paragraphs (`message_passages` takes the question as typed).
- **The window shows every paragraph found before any neighbour** (`message_window`): a first paragraph's neighbour can no longer use the room meant for the second paragraph found.
- **A row that is mostly numbers is not a heading row** (`table_lines` in src/ingestion/emails/attachment_text.py): a heading row needs at most a third of its filled cells to be values (years such as 2002 are allowed, as headings of years). Mailboxes are read again for this (mailbox version 6).

### Development check (Experiment 56's questions, already seen)

The 7 questions replayed in the scratch folder with the new code, mailboxes read again: the reading step on the model as in the test, the answer step's prompt captured.

| Answer in the prompt | Experiment 56 run (the 4 misses) | New code (all 7) |
|---|---|---|
| | 1 of 4 (tbl-06, in a garbled row) | 7 of 7 |

The Cal Throughput row now reads "Dec-00 | 1,105 | 1,090 | 101% | ..." under "Month | TW | El Paso | PGT | Kern River", and the May-03 row of the capacity report is shown under its heading row. Two messages unrelated to the questions (meeting notices with no sender) took the first two places in three of the bailey-s prompts; that is message ranking, left for later.

### Fresh test (to run)

8 new questions (src/evaluation/file_qa_mail_coverage_questions.json), written before any run, on attachments drawn at random (seed 2035) among those no earlier question used, all of which fell in bailey-s:

- 4 on spreadsheets, 3 of them naming a row by a date written differently from the sheet ("March 29, 2001" against "3/29/2001", "November 9, 2000" against "11/9/2000", "March 2002" against "3/1/2002"); the fourth names no date, as the sheet's only dates are recalculated on reading (Issue 40).
- 4 on facts deep in long documents, from about word 355 to word 16,200: a guaranty's cap, a confirmation's performance assurance, and the jurisdictions named in two forms of legal opinion.

Set aside by hand after the draw: every version of the RP97-288 answer, and three attachments behind earlier questions whose answers were too common for the automatic rule to catch (the barge line confirmation, the Forest Oil guaranty, the Fidelity guaranty). Each answer is in an attachment and in no message body.

`python -m src.evaluation.file_qa_benchmark --files-directory C:\Users\lompo\Documents\demo_files\enron --questions src\evaluation\file_qa_mail_coverage_questions.json`

Tests: 5 new and 3 adjusted (their messages now have an opening of realistic length); 605 pass in all.

### Results (2026-11-17, scored once, as run)

Passed 7 of 8 (88%, 95% interval 53% to 98%): 3 of the 4 spreadsheet questions (all three rows named by a date) and all 4 deep facts, the deepest at about word 16,200 of a 20,000-word schedule. Answers with citations: 8 of 8. The reading step rewrote 6 questions. Median 59.0 s per question; the longest, 392.9 s, is the first question, which read the mailbox again (version 6).

### Analysis

- **The miss, tbl-10, was a misread between two figures.** Replayed as before, the answer was in the prompt: "LIMIT $ MILLIONS | $15,000,000 | USD" under "GUARANTOR (RATING) | Enron Corp". So was a second figure further down the sheet, the guarantor's cross-default threshold under Events of Default ("-Guarantor ($MM) | US $150 MM"), and the model answered $150 million. The question ("the guarantor's limit") was written from the top of the sheet without seeing the second figure, so it is partly ambiguous; the sheet is a form, and its flat text no longer shows which column a value sits in.
- **Against the two earlier tests on the same kinds of question** (Experiments 52 and 56: 6 of 14 together), 7 of 8 is better: Fisher's exact test gives p = 0.052 one-sided (0.074 two-sided). That is short of the usual 0.05, the sets are small, and they differ (this one fell entirely in bailey-s). The improvement is likely but not proven.
- Two meeting notices with no sender still took the first two places among the four messages of the bailey-s prompts. Message ranking was not changed here.

### Conclusion

With paragraphs chosen by what they add, a date naming its row first, the question's own words, matching word endings and the window's order fixed, the answer reached the model for every question of this new set, and 7 of 8 were answered correctly with citations. The remaining errors are of a different kind: the model choosing between similar figures, and unrelated messages taking places in the prompt. A wider check, on the other two mailboxes, is still to be made.


---

## Experiment 58 - The Latest Notice

### Why

In Experiment 43, asked "To what capacity was Kingsgate limited because of the Station 3 maintenance?", the answer gave 2,310 MMcf/d. A notice of 20 April 2001 had announced that limit; a notice of 26 April, from another sender under another subject, lowered it to 2,220 because the restriction was greater than anticipated. Replayed now, both notices were among the four messages shown: the model had the update and did not use it. No thread links the two notices; only their matter does (Kingsgate, Station 3, maintenance, capacity).

### Changes (2026-11-17)

- **Messages on the same matter say which is later** (`link_same_matter` in src/rag/mailbox.py). Of the messages shown for a question, two that share at least three of the question's words and were sent at different times are linked: the earlier one starts with "[Source 4, sent later (26 Apr 2001 10:49 UTC), is on the same matter: where they differ, it is the more recent.]", the later one with "[Sent after Source 3 (20 Apr 2001 19:57 UTC), on the same matter: where they differ, this message is the more recent.]". On the Kingsgate question the two notices share five of the question's words; the unrelated messages shown with them share at most one.
- **The reading instructions** for mailboxes add: a later message can replace an earlier one; where messages on the same matter give different figures, dates or plans, answer with the latest, give its date, and say what it replaced.

### Development check (the Kingsgate question, already seen)

Asked twice with the model. The reading step's search words vary, and so do the messages shown:

- first run: only the 26 April notice was shown; answer 2,220 MMcf/d, which says nothing of the change;
- second run: both notices were shown and linked; the answer gave 2,310 from 20 April and that it "was later updated to a further restriction to 2,220 MMcf/d" on 26 April. It cited the 20 April notice as Source 2 where it was Source 1.

In both runs, two messages unrelated to the question (a reply about an internship, a Christmas party notice) took places among the four.

### Fresh test (to run)

5 new questions (src/evaluation/file_qa_mail_latest_questions.json), written before any run, each on a fact that a later message or a later issue of a report changes: a project's in-service date and a rehearing request in the weekly California capacity report (harris-s), a unit's shipping date in the Red Rock weekly reports (harris-s), a maintenance first canceled then partly rescheduled (south-s), and the VaR in the daily risk summary (harris-s). They were not drawn at random: the mailboxes' recurring reports and notices were searched for values that changed, and every clear change found was used apart from the Kingsgate notices. The expected answer is the latest value; each question also records the earlier one, to see whether answers say what was replaced. With 5 questions the result will be indicative only.

`python -m src.evaluation.file_qa_benchmark --files-directory C:\Users\lompo\Documents\demo_files\enron --questions src\evaluation\file_qa_mail_latest_questions.json`

Tests: 1 new; 612 pass in all.

### Results (2026-11-17, scored once, as run)

Passed 3 of 5 (60%, 95% interval 23% to 88%): the rehearing request denied (lat-02), the Station 8 maintenance partly rescheduled to May 1-2 (lat-04) and the latest VaR (lat-05). Answers with citations: 5 of 5. Median 73.6 s per question; the longest, 320.8 s, includes reading the mailbox again (version 7).

Both misses gave the value of an earlier issue: lat-01 answered Dec-01 from the capacity report of 10/18/01 (the later issues say Jun-02), and lat-03 answered early January 2002 from the weekly report of 10/17/01 (the report forwarded on 12/26/01 says the end of January). Replayed afterwards in the scratch folder (2026-11-18), with the reading step on the model:

- **The notes were too broad.** Every message shown shared at least three of the question's words with the others (all four lat-01 messages were about Questar's Southern Trails: a news report, a data room invitation, a due diligence note and the capacity report), so each carried two or three notes and the notes no longer said anything.
- **Older issues outnumbered the latest.** For lat-03, all three Red Rock weekly reports were shown, two of them saying early January; for lat-01, the reading step's words vary from run to run, and the answer cited an issue saying Dec-01.


---

## Experiment 59 - Only the Latest Issue of a Report

### Changes (2026-11-18), from the misses of Experiment 58

- **Issues of one report are collapsed to the latest** (`message_passages`, `same_series` in src/rag/mailbox.py). Two messages sent on different days are issues of one report when they carry an attachment with the same name once its digits are removed ("TWRR Wkly Rpt 101701.doc" and "TWRR Wkly Rpt 121901.doc"; "CA. Capacity Report.xls"), or, without attachments, the same subject once dates, numbers and FW: are removed. Replies are never issues: a conversation keeps its subject, and an earlier reply may hold the answer (a reply in a meeting thread was collapsed at first). Only the latest issue chosen is shown, its place going to the next message, and it says which were left out: "[The latest issue found of this report or notice; earlier issues found, not shown: 18 Oct 2001, 26 Oct 2001.]". A question that names a date may be about an older issue, so then nothing is collapsed.
- **One note per matter.** Of the messages shown that share the question's words, only the most recent says so: "[Sent 26 Apr 2001 10:49 UTC, after Source 2 and Source 3 on the same matter: where they differ, this message is the most recent.]"; the others carry no note.

Text overlap was not used to find issues: two unrelated messages about Questar overlapped 45%, as much as two issues of the Red Rock report.

### Development check (questions already seen; prompts only, the model's server being down)

| Question | Shown before | Shown now |
|---|---|---|
| lat-01 (Questar in service) | issues of the capacity report, one saying Dec-01 (in the test) | only the 16 November issue (Jun-02), noted as the latest, 18 and 26 October left out |
| lat-03 (third unit's shipping) | the three Red Rock reports, two saying early January | only the 26 December report (end of January), 19 and 25 October left out; its places went to other Red Rock messages |
| Kingsgate (Experiment 43) | notes on every message | one note, on the 26 April notice |

### Fresh test (to run)

4 new questions (src/evaluation/file_qa_mail_latest2_questions.json), written before any run: the capacity and the cost of PG&E GT NW's 2003 expansion, which the capacity report of 16 November changed (300-500 MMcf/d and no cost before; 143,000/d and $111.30 million after), and the active financial deals and the daily P&L of the latest daily risk summary. Every clear change was used by Experiment 58, so these ask about other values of the same two series: the reports have been seen, the questions have not.

`python -m src.evaluation.file_qa_benchmark --files-directory C:\Users\lompo\Documents\demo_files\enron --questions src\evaluation\file_qa_mail_latest2_questions.json`

Tests: 3 new, 1 changed; 615 pass in all.

### Results (2026-11-18, scored once, as run)

Passed 3 of 4 (75%, 95% interval 30% to 95%): the expansion's cost ($111.30 million), the active financial deals (71) and the daily P&L (88.3), each the latest value. Answers with citations: 3 of 4. Median 57.5 s per question.

### Analysis

- **The three questions whose report reached the model got the latest value**, where Experiment 58's two misses had answered from an older issue.
- **The miss, lat-06, was the report not shown.** The answer said no passage mentioned the California capacity report or the expansion. Replayed five times in the scratch folder with the reading step on the model, the latest report (16 November) was the first message shown every time, so the miss was not reproduced. The benchmark read the mailbox again for version 7 and built a new search index, while the scratch copy reused an older index, which may change what the search returns; the benchmark did not save which passages were shown, so the cause stays open. It now saves each question's source labels (not their text), so a miss can be told apart from a passage never shown.
- Experiments 58 and 59 together: 6 of 9 latest values, of which 3 of 5 before this change and 3 of 4 after; samples this small say little on their own.

## Experiment 60 - Precise Questions Read as Overviews

### Problem (2026-11-18), found while replaying the prompts of Experiments 56 to 59

In some prompts the first two sources had nothing to do with the question: in Susan Bailey's mailbox, a weekly calendar entry ("Legal/Credit Meeting (EB38C2)") and the entry of another meeting ("SWAP Group Meeting - EB38C1"); in Steven South's, the first messages of the "internship" and "christmas party" threads. Searched with the question as typed, none of them came up.

- **The reading step called precise questions overviews.** It labels each question before the search (`interpret_question`); a mailbox question it calls an "overview" is answered as one, and an overview starts with the opening messages of the mailbox's biggest threads, which take two of the four places shown. Read three times each, the three Bailey questions of Experiments 56 and 57 (deep-04, the Merced guaranty; deep-07, the Livelink user guide; tbl-10, the AltaGas sheet) were called overviews 3 times in 3, and the Kingsgate question (test2-mail-12, Experiment 43) once in 3. The rules on the question's own words call all four searches.
- **The biggest threads were calendar series.** In Bailey's mailbox they were 88 copies of one weekly meeting entry, 66 of another and 38 organizer notes. All items are stored as ordinary messages (IPM.Note), so the item class does not tell them apart; none of them has a sender.

### Changes

- **The reading step alone no longer makes a mailbox question an overview** (`answer_file_question` in src/rag/file_answers.py). Its rewrite and search words are still used, and it can still make a question one about people or roles; only its "overview" is not followed in a mailbox when the question's words do not ask for one.
- **Nor do the words alone, when the reading step calls the question specific.** The rules take "summary" for a request, so "How many active financial deals are listed in the daily summary of risk data?" was an overview by its words, a report's name. In a mailbox an overview now takes the question's words and the reading step together; when the reading step fails, the rules decide as before. "What is this mailbox about?" is still an overview (words and reading agree), and so is "What is the VaR in the daily summary of risk data?" (lat-05), which the reading step called an overview too.
- **Series with no sender are not the biggest threads** (`build_mailbox_card` in src/rag/mailbox.py, card version 6). A thread whose items mostly have no sender (calendar entries, notes) is left out of the card's biggest threads, so an overview asked for in words starts with conversations. In Bailey's mailbox the three biggest are now "holiday" (30 messages), "forest products trading counterparties" (12) and "Enron Corp. guaranty" (10); six calendar series were left out (88, 66, 38, 32, 28 and 26 items). South's and Harris's mailboxes are unchanged.

### How often it happened (earlier mail questions, one reading each)

Each of the 108 earlier mail questions was read once more by the reading step (`overview_labels.py` in the scratch folder, the model's server running). 6 are overviews by their words: "What is this mailbox about?" in each of the three mailboxes, and three questions naming the daily summary of risk data. Of the other 102, the reading step called 45 overviews (44%, 95% interval 35% to 54%): before this change, each of them lost two of its four places to the openers of the biggest threads. They include the replayed misses above and questions that passed all the same, among them the three asking what period the messages cover (mail-02, test-mail-02, test2-mail-02); their answer is in the mailbox card, which is shown in every mode, so searching them loses nothing. Of the three questions naming the daily risk summary, the reading step called two specific (lat-08, lat-09) and one an overview (lat-05). One reading each: the label varies between readings (the Kingsgate question was an overview once in three), so the 45 is one sample, not a fixed list.

Calculation: 45 / 102 = 0.441; Wilson interval with z = 1.96: centre (0.441 + 1.96² / 204) / (1 + 1.96² / 102) = 0.443, half-width 1.96 × √(0.441 × 0.559 / 102 + 1.96² / (4 × 102²)) / 1.038 = 0.095, so 35% to 54%.

### Fresh test (to run)

12 new questions (src/evaluation/file_qa_mail_ranking_questions.json), written before any run. rank-01 to rank-09: one precise question about each of nine messages drawn at random, three per mailbox. The messages have a sender, went to at most 30 people, hold at least 60 words of the sender's own and were not the subject of an earlier mail question; each mailbox was put in its own random order (seed 2037) and the first three that were not advertising, an automatic reply or a system report were used. A first draw counted the corpus's licence footer as the sender's words, which let an automatic reply in; it was drawn again with the footer left out, before any question was written.

rank-10 to rank-12: one about each of the three other messages whose subject names a summary (the FERC Commission meeting of 24 October 2001, the weekly commercial net contribution summary, the covenants under the merger and loan documents), all in Harris's mailbox and not drawn, there being only three; the rules call them overviews by that word.

Checked before any run: each expected answer is in its message, and the rules call rank-01 to rank-09 searches and rank-10 to rank-12 overviews. Some expected answers are short numbers found in many messages (rank-02's in 216 of Harris's, rank-04's in 144 of Bailey's, rank-08's in 112 of South's), so a wrong answer could match by chance: each answer is read as well as scored, and the sources shown are saved.

`python -m src.evaluation.file_qa_benchmark --files-directory C:\Users\lompo\Documents\demo_files\enron --questions src\evaluation\file_qa_mail_ranking_questions.json`

Tests: 4 new, 1 helper changed; 619 pass in all.

### Results (2026-11-19, scored once, as run)

Passed 10 of 12 (83%, 95% interval 55% to 95%): 7 of the 9 questions about drawn messages, and all 3 about messages named as summaries, which the word rules alone would have answered as overviews. Answers with citations: 12 of 12. The reading step rewrote 4 questions. Median 68.0 s per question, longest 803.2 s.

Calculation: 10 / 12 = 0.833; Wilson centre (0.833 + 1.96² / 24) / (1 + 1.96² / 12) = 0.752, half-width 0.201, so 55% to 95%.

### Analysis

- **Both misses, in Bailey's mailbox, were the message never shown.** The answers said no passage mentioned Ed McMichael's preference (rank-05) or any move Louis DiCarlo suggested (rank-06). Replayed in the scratch folder with the reading step on the model, neither message was among the four shown; rank-06's four included a hotel chain's advertisement and a notice about bus passes.
- **The cause was the search words, not the overview.** The reading step called both questions specific, so the change measured here did not touch them. Messages are ranked by the reading step's search words alone, and these lost the words that pointed to the message: rank-05 was searched as "terminate, Noble Gas Marketing, outstanding invoices, prefer" (McMichael dropped), rank-06 as "cash, suggestions, DiCarlo, March 2002" ("demand letters" and "next moves" dropped, "suggestions" added). Ranked by the question as typed, the message asked about came first (rank-05) and second (rank-06) of those shown; ranked by the search words and the question together, the same.
- **rank-05's message lost in the fusion.** With the reading step's words it was first in the keyword ranking, but the file's own search did not return it among its 30 hits, and four messages found by both rankings outranked it (2nd and 2nd, 3rd and 20th, 5th and 14th, 10th and 15th): one ranking's first place scores 1 / (60 + 1) = 0.0164, against 0.0276 to 0.0323 for the four, for example 1 / (60 + 10) + 1 / (60 + 15) = 0.0276.
- **The three questions naming a summary passed**, answered by search where the word rules alone would have answered them as overviews.
- The longest question took 803.2 s, about twelve times the median; which one, and why, is still to be checked.

## Experiment 61 - Ranking by the Question as Typed

### Change (2026-11-19), from the misses of Experiment 60

- **Messages are ranked by the reading step's search words and the question as typed** (`message_passages` in src/rag/mailbox.py). Before, the search words alone ranked them, and the reading step drops words: in Experiment 60 it dropped the name that pointed to the message (McMichael) in one question and the matter ("demand letters", "next moves") in another, and added a word ("suggestions") that brought in an advertisement. The question's words now count in both rankings, the file's own search and the keyword ranking; the search words still bring in what the reading step adds, such as a name taken from an earlier question. When the search words already hold the question, it is not added twice.

### Development check (questions already seen)

| Ranked by | rank-05's message (Ed McMichael on Noble) | rank-06's message (the next round of demand letters) |
|---|---|---|
| The search words alone | not among the four shown | not among the four shown |
| The question as typed | shown first | shown second |
| Both | shown first | shown second |

Over the 91 earlier mail questions with expected answers (count and people questions left out; one reading each, the same for both rankings; `query_compare.py` in the scratch folder), the expected answers were in the messages shown or the mailbox card for 80 with the search words alone and 81 with both: tbl-05 gained, none lost. The check is loose (an expected word anywhere in the four messages counts, even in the wrong one), so it shows that adding the question took nothing away, not how much it adds.

### Fresh test (to run)

9 new questions (src/evaluation/file_qa_mail_query_questions.json), written before this change was made and before any run: one about each of nine messages drawn as for Experiment 60 (seed 2038), leaving out the messages Experiment 60's draws had printed. In each mailbox's order, the first three that were not advertising, an automatic reply, a system notice or a copy of a message already chosen were used (a car-rental notice was sent twice, three days apart; only the first one drawn was kept). Checked before any run: each expected answer is in its message, and the rules call all nine searches.

`python -m src.evaluation.file_qa_benchmark --files-directory C:\Users\lompo\Documents\demo_files\enron --questions src\evaluation\file_qa_mail_query_questions.json`

Tests: 1 new; 620 pass in all.

### Results (2026-11-19, scored once, as run)

Passed 7 of 9 (78%, 95% interval 45% to 94%). One of the two misses, query-09, was never answered: the model's server stopped answering ("Unable to connect to the local llama.cpp server"), so it is asked once more, its first real asking, and scored then; it is asked after Experiment 62's change, so with that change in place. Of the 8 answered, 7 passed (88%, 95% interval 53% to 98%). Answers with citations: 8 of 8. The reading step rewrote 2 questions. Median 56.2 s per question, longest 90.2 s.

Calculation: 7 / 9 = 0.778, Wilson centre (0.778 + 1.96² / 18) / (1 + 1.96² / 9) = 0.695, half-width 0.242, so 45% to 94%; 7 / 8 = 0.875, centre 0.753, half-width 0.224, so 53% to 98%.

### Analysis

- **The miss, query-06, was the message set aside as a copy.** On 28 January 2002 Alan Aronowitz forwarded Tana Jones's list of pre-petition terminations twice: to Susan Bailey with nothing added (message 937), and to Elizabeth Sager with a paragraph saying Sempra had agreed to a termination but was not on the list (message 938). Rebuilt three times with the reading step on the model, the prompt showed message 938 once, and the answer named Sempra; twice it showed message 937 first and not 938, and the answer said no counterparty was named. The two windows share 82% of their words, the list making up most of both, above the 80% at which a message counts as a copy of one already chosen; a copy took the other's place only if its window was longer, and windows are cut to about 280 words, so length says little about which adds something.
- **With message 938 shown, the model read it.** The answer named Sempra in 3 of 3 runs of that prompt.
- **Time.** The longest question took 90.2 s. In Experiment 60 the two slow questions (390.2 s and 803.2 s) were rank-04 and rank-05, the first two in Bailey's mailbox. Reading its 2,175 messages and rebuilding its card takes about 23 s, so that was not the cause; the server, which stopped answering during this run, may have been. Not settled.

## Experiment 62 - Copies That Add Words of Their Own

### Change (2026-11-19), from the miss of Experiment 61

- **A message is a copy of one already chosen only if its sender adds nothing** (`adds_own_words`, `window_own_words` in src/rag/mailbox.py). A window's own words are its lines before any earlier message or attachment, header notes left out. When two windows are mostly one text, the new one is passed over if fewer than 5 of its own words are missing from the other; if it adds them and the one already chosen does not, it takes that one's place; when both add, both are shown. A reply that quotes the message before it, or a forward with nothing added, is still a copy.
- **Two windows are mostly one text when they share 80% of their words, or 80% of what they carry from before** (`same_text`, `carried_text`): the earlier messages and attachments after the sender's own words, when both carry at least 20 words. The first version compared whole windows only, and on the earlier questions it lost one answer (deep-08, the guaranty cap for the Duke Energy parties, of 113 compared; none gained). There the plain forward was kept, and the forward with Alan Aronowitz's paragraph took a place of its own beside it, because once the paragraphs the question found were shown the two shared only 77% of their words; the message with the answer lost its place. They share all of the list they carry.

### How often it happened (the three mailboxes, no model)

Pairs of messages of one thread whose windows share 80% of their words, counted as copies by the rule (`hidden_copies.py` in the scratch folder):

| Mailbox | Pairs in a thread | Counted as copies | One adds words of its own | Both add | One adds, its window not the longer |
|---|---|---|---|---|---|
| Harris | 282 | 212 | 85 | 37 | 15 |
| Bailey | 11,812 | 11,585 | 275 | 39 | 19 |
| South | 315 | 253 | 15 | 0 | 0 |

The old rule set aside words of their own in 110 pairs (76 where both add, so one was always lost; 34 where the one that adds had the shorter window, lost when it came second). Bailey's many pairs are mostly the calendar series of Experiment 60, whose entries are copies of each other.

### Development check (questions already seen; no model)

- **query-06 (Experiment 61).** With the two sets of search words that had shown the plain forward and not Alan Aronowitz's, the messages shown were 937, 1003, 1038, 936 and 937, 1003, 1150, 936 before Experiments 61 and 62; with both changes, message 938 came first both times (938, 1003, 999, 1001).
- **The earlier mail questions** (113 with expected answers, people questions left out; the question as typed as the query, no model; the same search hits for both rules; `copy_compare2.py` in the scratch folder): the expected answers were in the messages shown or the mailbox card for 99 under the old rule and 99 under the new one, none lost and none gained; the messages shown changed for 25. Like the check of Experiment 61 it is loose, and shows that the change took nothing away.

### Fresh test (to run)

8 new questions (src/evaluation/file_qa_mail_copies_questions.json), written after the change and before any run, each about the sender's own words in a message the old rule could set aside: in Harris's and Bailey's mailboxes (South's has none), each in its own random order (seed 2039), the first four that were not advertising, an automatic reply, a system notice or a copy of one already chosen. Left out besides: messages an earlier question was about (with the daily risk-data reports of Experiments 58 and 59 and the Fidelity guaranty, set aside before), and those printed by the draws of Experiments 60 and 61. Checked before any run: each expected answer is in its message, and the rules call all eight searches.

`python -m src.evaluation.file_qa_benchmark --files-directory C:\Users\lompo\Documents\demo_files\enron --questions src\evaluation\file_qa_mail_copies_questions.json`

Tests: 3 new; 623 pass in all.

### Results (2026-11-19, scored once, as run)

Passed 6 of 8 (75%, 95% interval 41% to 93%): Mary Kay Miller's cell number, why Steve Harris could not attend the next PNW meeting, when the Questar due diligence would start, who Nony Flores reminded, what Susan Bailey said the Forest Products request needed, and why she would add the three companies to the Demand Log. Answers with citations: 8 of 8. The reading step rewrote 2 questions. Median 56.9 s per question, longest 115.4 s.

Calculation: 6 / 8 = 0.75; Wilson centre (0.75 + 1.96² / 16) / (1 + 1.96² / 8) = 0.669, half-width 0.260, so 41% to 93%.

query-09 of Experiment 61, asked once more the same day, was again not answered: after 41.9 s the answer read "Unable to connect to the local llama.cpp server", as the first time. (Experiment 63: the server had refused the prompt, longer than its window, and the code reported the refusal as a lost connection.)

### Analysis

The server was down after query-09, so the prompts were rebuilt without the model: the reading step falls back to the word rules and the messages are searched with the question as typed (`capture_no_model.py` in the scratch folder).

- **In both misses the message asked about was shown, and a note pointed the model elsewhere.** copy-02: Glen Hass's message (Source 4) says who was on the GIR call. Source 1, Jeff Dasovich's reply in the thread "GIR Conf. Call", quotes Glen's notice that scheduled the call, and began "[Sent 19 Oct 2001 23:27 UTC, after Source 2 and Source 4 on the same matter: where they differ, this message is the most recent.]"; the answer gave the scheduled call's time and dial-in number. copy-06: Diane Anderson's message ("Those you'd have to get through Ellen") was Source 4; Source 3, Ellen Wallumrod's reply about US Brick Co., another matter, carried the same note over Sources 1, 2 and 4, and the answer named Susan Bailey.
- **The note of Experiments 58 and 59 no longer marks the case it was made for.** Messages are grouped when they share 3 of the question's words, and those words include names (Susan, Glen Hass) and common words (call, deals, physical). Over 130 earlier mail questions (the question as typed, no model; `notes_count.py` in the scratch folder), 92 prompts carried a note. In 44 the expected answer was in an earlier message of the group, so the note told the model that another message was the most recent; in 42 the note was on a message holding the answer; 38 had no note. The match is loose (copy-06 counts among the 42, since "Ellen" appears in three of its messages), so 44 is if anything low. Among the 44 are lat-04 and lat-06, the miss of Experiment 59 whose cause was left open.
- **query-09 stops the server.** Both times the server stopped answering about 40 s into this one question. Its prompt is the longest seen: 12,344 characters, about 3,480 tokens at the 3.54 characters per token measured on query-06's prompt (9,876 characters, 2,787 tokens). With the system prompt (about 150 tokens) and the 400 tokens allowed for the answer, that is about 4,030 of the 4,096 the server is started with (`-c 4096`), and codes, numbers and capitals take more tokens per character than prose. When a prompt and its answer outrun the window, llama.cpp shifts the context, which Qwen2.5-VL's position encoding does not support; a crash there fits what was seen. Still to confirm with the server's own tokenizer. (Experiment 63: the prompt was 5,394 tokens; the server refused it and kept running, and the code reported the refusal as a lost connection.) Only query-09's prompt was built for this (which messages, and their size), not its answer; it is to be asked again once this is fixed.

Next: keep every prompt within the server's window (count it with the server's tokenizer and shorten the longest passages from the end); and, with the model, compare answers with and without the note on the 44 questions where it points away, to decide whether to drop the note or narrow it, then measure on fresh questions.

## Experiment 63 - Prompts That Fit the Model's Window, and the Same-Matter Note Tested

### What stopped query-09 (2026-11-22)

The server had not stopped. Started again with the same settings (`-c 4096`), it counted query-09's prompt, chat template included, at 5,394 tokens: more than its whole window before any answer (the estimate of Experiment 62, about 3,480, assumed 3.54 characters per token; this prompt's codes, numbers and capitals take 2.29). Sent a prompt of 5,125 tokens built from another question, the server answered at once with HTTP 400, "request (5125 tokens) exceeds the available context size (4096 tokens)", and kept running. `call_local_llm` caught that refusal as a lost connection (in Python an HTTPError is a URLError) and reported "Unable to connect to the local llama.cpp server". Both times, the 40 s before the error were the reading step and the search; the server was found stopped only three days later, which these runs do not explain.

### Changes

- **A refusal is reported as one** (`call_local_llm` in src/rag/forensic_rag.py): "The local llama.cpp server refused the request (HTTP 400): ..." with the server's own message.
- **Every prompt fits the window with room for the answer** (`fit_to_window` in src/rag/file_answers.py). A prompt that might not fit (more than (4,096 − 400 − 64) × 2 characters) is counted with the server's tokenizer, chat template included, against the server's window read from its settings; while it is too long, the longest passage other than the card is cut to 85% at a line break, from its end. A message's window starts with its sender's own words, so what goes first is quoted messages and attachments. The answer says when this was done. Without the server's count, 2 characters per token is assumed. On query-09's prompt: 5,394 tokens to 3,496, the four messages from 325, 301, 351 words to 223, 127, 243 (Source 1, 172 words, and the card untouched), and the expected answer still shown.

### How often (earlier questions, the question as typed, no model)

Of 130 earlier mail questions, 16 are answered by code; the other 114 prompts, built as above and counted by the server before any shortening (`window_count.py` in the scratch folder), have a median of 2,694 tokens. 3 are longer than the whole window and would be refused (query-09 at 5,394, lat-07 at 4,374, tbl-11 at 4,192), and 5 more leave less than the 400 tokens an answer may take (3,704 to 4,082). The prompts of the real runs differ, since the reading step's search words choose other messages: lat-07 and tbl-11 were answered, and passed, in their runs.

### The same-matter note, with and without (development: questions already seen)

Experiment 62 found the note of Experiments 58 and 59 on 92 of 130 earlier prompts, pointing away from the answer's message in 44. Each of those 44 prompts (and copy-06, whose loose match had hidden it), and each latest-value question the note was made for (lat-01 to lat-09, Kingsgate test2-mail-12), is sent to the model twice, with its notes and without, everything else the same (`note_ab.py` in the scratch folder). Decided before the run: if removing the note loses no latest-value question and does at least as well on the others, the note is dropped; if it loses latest-value questions, it is narrowed instead. One run per prompt.

| Prompts (with a note in them) | Passed with the note | Passed without |
|---|---|---|
| The note pointed away from the answer's message (41) | 40 | 40 |
| Latest-value questions (10) | 8 | 8 |
| The other earlier prompts with a note (37) | 34 | 33 |

In 87 of the 88 prompts the answer passed or failed the same way with and without the note. The one that differed, deep-02, named "Annex B" both times; with the note it also quoted the passage, which holds the expected "B-1", and so matched. The note was dropped by the rule set before the run: removing it lost no latest-value question and did as well on the others. The reading hint still asks, where messages on the same matter differ, for the latest figure and its date; the note on a report's latest issue (Experiment 59) stays.

### copy-02 (Experiment 62): the message's place, not the note

copy-02 failed with and without the note. Its prompt, without notes, was sent twice in the order built (Glen Hass's message fourth, after Jeff Dasovich's reply in "GIR Conf. Call", which quotes Glen's notice scheduling a call and uses the question's own words) and twice with Glen's message first:

| Glen Hass's message | Passed | Answer |
|---|---|---|
| Fourth (as built) | 0 of 2 | the scheduled call's time and dial-in number |
| First | 2 of 2 | Marketing, Regulatory, Mark Baldwin and Jeff Dasovich |

The model answered from the first message that fitted. The question names who said it ("did Glen Hass say"), and the message he wrote came after one in which he is only quoted. Ranking first the messages a question's speaker sent is a change of its own, to be counted and measured separately.

### Fresh measure

query-09, asked once more: its first real asking, its prompt now shortened to fit (3,496 tokens). The note's removal is not measured on new questions: it changed no answer in 88, and later tests run without it.

`python -m src.evaluation.file_qa_benchmark --files-directory C:\Users\lompo\Documents\demo_files\enron --questions src\evaluation\file_qa_mail_query_questions.json --only query-09`

Tests: 5 new (tests/test_prompt_window.py, and one checking that no such note is added), 1 removed (the note's); 627 pass in all.

### Result (2026-11-23, scored once, as run)

query-09 passed: the sort code, 4550, with citations, in 103.7 s; the reading step did not rewrite it. With it, Experiment 61 is 8 of 9 (89%, 95% interval 56% to 98%), query-09 having been answered after the changes of Experiments 62 and 63.

Calculation: 8 / 9 = 0.889; Wilson centre (0.889 + 1.96² / 18) / (1 + 1.96² / 9) = 0.773, half-width 0.208, so 56% to 98%.

## Experiment 64 - The Speaker's Own Messages First

### Change (2026-11-26), from copy-02 (Experiments 62 and 63)

- **When a question names who spoke or wrote, the messages that person sent are shown first** (`question_speaker`, `speaker_first` in src/rag/mailbox.py). The speaker is read from "According to X", "did X say (send, suggest, tell, ...)", "X said (wrote, told, ...)" and "X's message (e-mail, note, reply, ...)", X being one to four capitalised words; question words ("Who wrote ...") are not names. Senders are matched to X as counts match people (Decision 46): full matches first, then part matches, then the other messages, each group in its own order. Only the order changes, not which messages are shown. In Experiment 63, copy-02's answer came from the first message shown, where Glen Hass is only quoted; with his own message first it was right 2 times in 2.

### How often (earlier questions, no model)

Of 137 earlier mail questions, 29 name a speaker by these forms (people, and a few organisations such as Transwestern, which no sender matches). With the question as typed and the saved search hits (`speaker_count.py` in the scratch folder), the order of the four messages changed for 6 of them: in 3 the first message holding the expected answer moved up (copy-02 from second to first, copy-06 from second to first, test2-mail-05 from second to first), in 3 it kept its place, and in none did it move down. For the other 23 the order did not change.

### Not measured on new questions

The internship ends this week; this change was checked on questions already seen only (above, and the model on copy-02's prompt in Experiment 63). A fresh measure would draw messages whose sender is quoted in a later message by someone else, and ask what the sender said.

Tests: 2 new; 629 pass in all.
