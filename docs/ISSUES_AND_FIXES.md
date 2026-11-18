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

Resolved by occurrence-level disambiguation (Issue 12).

---

## Issue 12 - String-Level Normalization Was Insufficient for Ambiguous Entities

### Problem

Entity normalization assumed that a surface form generally had one canonical interpretation.

Timeline and relationship analysis exposed cases where the same or similar strings represented different real-world entity types depending on context.

Examples included:

- ZETX as a company versus ZetX Trax as forensic software;
- Gilbert as a geographic location versus shorthand for the Gilbert Police Department;
- Ray incorrectly classified as forensic software in several occurrences.

### Investigation

Occurrence-level context was inspected rather than relying only on normalized entity strings.

### Resolution

A context-aware entity disambiguation stage was introduced after entity normalization.

The disambiguator:

- preserves every occurrence;
- records the original entity ID and type;
- applies explicit alias rules;
- applies context-sensitive rules;
- records which rule changed each occurrence;
- performs an integrity check after regrouping.

### Result

Input entities: 4,410

Output entities: 4,402

Input occurrences: 18,586

Output occurrences: 18,586

Input relationship-safe occurrences: 17,126

Output relationship-safe occurrences: 17,126

Changed occurrences: 62

Type corrections: 59

Canonical-value corrections: 59

Integrity check: PASS

### Lesson

Entity normalization and entity disambiguation are separate problems.

String-level normalization can merge obvious aliases, but ambiguous entities may require occurrence-level evidence context.

---

## Issue 13 - Disambiguated Store Broke Relationship Context Construction

### Problem

After switching the relationship pipeline from the normalized entity store to the new disambiguated entity store, relationship construction returned zero sentence contexts and zero relationships.

### Observation

The temporal and timeline pipelines continued to work correctly, while the relationship builder produced:

- 4,402 source entities
- 0 sentence contexts
- 0 relationships

### Root Cause

The relationship builder depended on an entity-level relationship usability flag from the previous store representation.

The disambiguated store correctly preserved occurrence-level `usable_for_relationships` flags, but did not contain the old entity-level flag.

As a result, entities were rejected before their individual occurrences were examined.

### Resolution

Relationship context construction was changed to treat occurrence-level `usable_for_relationships` as the authoritative source.

### Result

After the fix:

- Sentence contexts: 8,167
- Contexts with 2+ entities: 2,611
- Unique relationships: 4,337
- Raw evidence occurrences: 6,273
- Unique evidence statements: 5,837
- Duplicate evidence occurrences: 436

These values matched the pre-disambiguation relationship totals.

### Lesson

Introducing a new intermediate data representation requires explicit validation of downstream schema assumptions.

Occurrence-level forensic metadata should remain authoritative when analytical eligibility may differ between occurrences.

---

## Issue 14 - Regression Baseline Failed After New Documents

### Problem

After the image-document, legacy-document and annotation readers were added, 4 regression tests failed.

### Investigation

The changed counts were checked and traced to the new documents only (91 → 104 documents), not to code changes.

### Resolution

The baseline was updated, and a guard now states the expected document count, so a corpus change and a code regression can be told apart.

### Lesson

A regression baseline must record what corpus it was measured on.

---

## Issue 15 - Entity Re-Extraction Took 5.9 Hours

### Problem

Re-running entity analysis on the 104-document corpus took 21,232 seconds, far longer than estimated, partly because the laptop went to sleep.

### Resolution

Entity analysis can reuse results for documents whose source fingerprint has not changed.

### Lesson

Time a small sample before estimating a long run, and keep the computer awake during it.

---

## Issue 16 - HEIC Photos Could Not Be Read

### Problem

In the first run on the photo collection, every HEIC photo (the iPhone default) failed as unreadable.

### Resolution

The pillow-heif plugin was added. Without it, HEIC photos are reported as failed, with the fix in the message, never silently skipped.

---

## Issue 17 - Empty GPS Read as Coordinates

### Problem

One camera model writes GPS as 0/0 when it has no satellite fix, which was read as not-a-number coordinates.

### Impact

11 photos were counted as having GPS: 46 instead of 35.

### Resolution

Non-finite coordinates are treated as missing.

### Lesson

Metadata fields can be present and still empty.

---

## Issue 18 - Re-Running Metadata Extraction Would Erase Later Results

### Problem

Photo metadata extraction rewrote each record from scratch, which would have erased about 80 minutes of model descriptions.

### Resolution

Later-stage results are carried over whenever the photo's SHA-256 is unchanged.

---

## Issue 19 - Every Phone Photo Looked Edited

### Problem

Phones write their firmware version in the EXIF Software tag, so a "software present" flag fired on almost every photo.

### Resolution

Firmware is told apart from editing software (by known editor names and firmware patterns, including the camera model prefix).

---

## Issue 20 - The 7B Vision Model Ran Out of GPU Memory

### Problem

Qwen2.5-VL-7B failed with an out-of-device-memory error on the integrated GPU, and the server sometimes quit silently.

### Resolution

Context limited to 4,096 tokens, one request slot, and the image projector kept on the CPU.

---

## Issue 21 - Two Stages Overwrote Each Other's Results

### Problem

The photo describer and the object detector ran at the same time on the same records; whichever saved last erased the other's fields (a lost update).

### Resolution

Each stage re-reads the record from disk just before saving and writes only its own fields.

---

## Issue 22 - Object Detector Colour Order Unknown

### Problem

It was unclear whether the YOLOX model expects red-green-blue or blue-green-red input.

### Resolution

Both orders were run on COCO; blue-green-red agreed with COCO's labels more often and became the default.

---

## Issue 23 - The Detector Cannot Say "Unknown"

### Problem

The object detector named two raccoons "cat" and "dog"; on Open Images it named a COCO animal in all 25 raccoon photos.

### Resolution

Search results show which source matched (description, detector or both), and detector-only matches are flagged.

---

## Issue 24 - PST Reader Refused Forward-Slash Paths

### Problem

The pypff library failed to open PST files given paths with forward slashes on Windows.

### Resolution

Paths are always resolved to absolute Windows paths before opening.

---

## Issue 25 - A Photo Named as Edited Had No EXIF Trace

### Problem

The EXIF metadata flags missed a photo whose file name said it was edited.

### Resolution

A JPEG file-structure check was added. It caught the photo on two separate clues: an editing program named in its XMP data, and a JPEG from an iPhone model whose other photos are HEIC.

### Lesson

No flag does not mean no edit; the file's structure can show what its metadata does not.

---

## Issue 26 - iPhone JPEGs Skipped as Non-JPEG

### Problem

Pillow reports JPEGs that carry extra embedded images (for example depth maps) as MPO, so the structure reader skipped them.

### Resolution

MPO files are read as JPEGs.

---

## Issue 27 - Copy-Move False Alarms Did Not Carry Over

### Problem

The copy-move rule flagged 0 of 440 untouched COCO photos but 355 of 5,000 CoMoFoD originals (7.1%).

### Investigation

A recount by photo found that 15 of the 200 originals, whose own content repeats, caused 340 of the 355 false alarms.

### Resolution

Reported as a limitation, not tuned on the test set; flags remain leads for a person to check.

### Lesson

A development set can underestimate false alarms when it lacks the content that causes them.

---

## Issue 28 - Classical Splice Checks Failed on Real Photos

### Problem

Grid and noise checks that worked on synthetic test images did no better than guessing on spliced COCO photos (AUC 0.50-0.56).

### Resolution

A splice network was trained on spliced COCO photos (AUC 0.94-0.98 on the same benchmark).

---

## Issue 29 - Splice Network Overfitted in Later Passes

### Problem

Training loss kept falling while validation loss swung and rose to 0.815 by the tenth pass.

### Resolution

The pass with the best validation AUC (pass 7, 0.952) is kept, not the last one.

---

## Issue 30 - CASIA v2 No Longer at Its Official Source

### Problem

The official download is gone, and the Kaggle copy requires an account.

### Resolution

The revised CASIA 2.0 (file names corrected), shared publicly by the researcher who corrected its ground truth, was used, with his corrected masks.

---

## Issue 31 - The Splice Network Did Not Carry Over to Hand-Made Splices

### Problem

The splice network reached AUC 0.94-0.98 on held-out COCO splices but 0.498 on CASIA v2 JPEG splices, which is chance.

### Root Cause

Training and test splices on COCO were made by the same method: whole objects pasted with hard edges. The network learned that method's traces. Hand-made splices have blended edges, matched colours and resized pieces.

### Resolution

The network is reported as experimental (Decision 35). Next: train on realistic forgeries, or adopt a published detector, and test again on CASIA v2.

### Lesson

A held-out set made by the same generator as the training set is not an independent test.

---

## Issue 32 - CASIA Masks Were Never Found

### Problem

The first CASIA v2 run scored no location: every flag showed as not located.

### Root Cause

The corrected masks come as a zip (CASIA2.0_Groundtruth.zip) inside their repository's zip, so unpacking the repository did not produce the mask images. The reader found 0 masks and carried on.

### Resolution

The inner zip was downloaded directly and unpacked (5,123 masks). The reader now warns when it finds no masks.

### Lesson

Check what a reader found before trusting a score of zero; a missing input should be reported, not counted as a result.

---

## Issue 33 - Single-File Questions Were All Refused

### Problem

In the demo rehearsal, every question about a public court opinion (Katz v. United States) was answered "The retrieved evidence does not provide enough information", including a specific question whose answer was in the retrieved passages.

### Investigation

Each step was traced on the running model. The text extraction was clean and the search found the right passage (the concurrence stating the holding), but the model's first draft already refused. The corpus RAG prompt, tuned for Qwen3-4B, requires an exact refusal unless a passage directly states the answer; Qwen2.5-VL-7B applies it far more strictly. Summary questions had a second problem: searching for "summarise this document" returns three arbitrary passages.

### Resolution

Single-file questions now use their own answering step (src/rag/file_answers.py); the corpus RAG is unchanged:

- passages chosen by question type: the five best matches for specific questions; the opening passages, a spread and the best matches for overview questions; for people questions, also the names spaCy finds across the whole document, with pages;
- a short prompt asking for three to five sentences, each ending with its source, and a partial answer rather than a refusal;
- when the model gives no citations, each sentence is matched to its closest passage with the search model, and the answer says the citations were matched.

### Result

On the same opinion, all four questions were answered with citations (31-67 s), and an off-topic question was still declined. On a 120-page NIST guide, specific questions took 11-12 s.

A later rehearsal question, "who is the main perpetrator", first pointed at unrelated passages, because documents name parties by role ("the petitioner was convicted"), not as "perpetrator". Suspect, perpetrator, accused, victim and witness questions are now people questions, and their search adds role words (petitioner, defendant, convicted, charged). The answer became: Katz, convicted of transmitting wagering information by telephone, citing page 1.

Everyday wording was then covered: overview questions without "this" ("what is document about"), "describe this document", "what kind of document is this", and small misspellings ("perpetror", "sumarize"; a word at least 0.8 similar to a known one counts, which accepts one or two wrong letters and rejects lookalikes such as "summer" or "defending"). Yes/no role questions ("Is there a perpetrator?") were answered "no" whenever the word itself was absent, so role questions now tell the model that documents name such people by role (charged, convicted, defendant, petitioner). That hint is not used for "who is mentioned", where it narrowed the answer to one person.

---

## Issue 34 - "Thank You" Was Answered as a Question, With Errors

### Problem

In the rehearsal, "Thank you" was treated as a question about the document. The model received passages not chosen for any real question and wrote a long summary containing two factual errors: it attributed the Court of Appeals' holding ("no Fourth Amendment violation") to the Supreme Court, which reversed it, and it named "Justice Katz" as the dissenter (Katz is the petitioner; Justice Black dissented).

### Resolution

Thanks, greetings, acknowledgements and goodbyes are recognised (only when the whole message is small talk) and answered at once without the model, for documents and photos. A photo's stored check results are kept across such replies.

### Lesson

The errors were visible through the citations: the cited passage showed the lower court's view. A 7B model can confuse who said or decided what, which is why every answer is shown with its passages and presented as a lead to verify.

### Lesson

A prompt is tuned to a model; changing the model means testing the prompt again.

---

## Issue 35 - Each Rehearsal Question Needed Its Own Fix

### Problem

Every rehearsal of the question page found a new wording that failed: "what is document about", "Is there a perpetror?", "who is the main perpetrator", a follow-up using "he", and "Thank you". Each fix covered only the wording that had failed, and the next rehearsal found another.

### Root Cause

Word rules decided the kind of question, and the search used the words as typed. The model saw only five to seven passages and none of the conversation, so follow-ups, and questions worded unlike the document, had nothing to go on.

### Resolution

- The model reads each question first, with the document card and the last two turns, and returns the kind of question, a standalone rewrite and search words (Decision 37). The page shows "Understood as: ..." when the rewrite differs.
- A document card for every file, built once and saved next to its index: file name and length, its opening, and the names and dates spaCy finds across the whole document, with pages. It goes with every answer.
- Conversation memory: each open file keeps its conversation, and the last two turns go with the next question, for documents and photos.
- The word rules stay underneath: clear wordings are decided by them, an unreadable reply falls back to them, and a message containing a question or request word ("what", "who", "summarise", a question mark and so on) is never given the small-talk reply.
- Changes are judged on a fixed set of 30 questions (Decision 38, Experiment 26).

### Result

30 / 30 questions passed (Experiment 26).

In a separate timing run the model labelled "and what comes after examination?" as small talk and "Is there a perpetror?" as a specific question. The request-word guard and the word rules override both, so keeping the rules under the model's reading was necessary, not just a precaution.

### Lesson

Judge a change on a fixed set of questions, not on the last one that failed, and keep a deterministic fallback under a model's reading.

---

## Issue 36 - Second Rehearsal: Noisy Card, Misworded Roles and Photo Reasoning

### Problem

The rehearsal on the evening of 2026-10-21, with the new question page, went well on summaries, follow-ups ("What was he convicted of?" was understood as "What was Katz convicted of?") and small talk, but showed four weaknesses:

- "Who is mentioned?" listed the names in case titles (Olmstead, Goldman) as people, left out the Justices, and added "dates" such as 57, 4 and 39.
- "Is there a perpetrator?" began "The document refers to the petitioner as the perpetrator", which the document never does, and did not name Katz.
- On a photo edited in Paint, the answer took "face matches no labelled person" and the Photoshop entry in the metadata as signs of editing. The first only means the face is not among the persons a reviewer has named; the second came from the original file.
- The splice line read "scores 0.95, below the flag level 1.00": the flag level, 0.9952, was rounded to two decimals, so a close call looked like a wide margin.

### Root Cause

The document card took every spaCy DATE (law-report numbers included) and every PERSON (names in "X v. Y" titles included). The role hint asked the model to say "how the document refers to them", which it turned into a claim about wording. The photo prompt did not say what an unmatched face or a named program means.

### Resolution

- Card version 2 (saved cards are rebuilt): a date must contain a year or a month; a name seen mostly in case titles is listed under "Case names cited" instead of with the people.
- Who-is-named questions get their own hint: list the people with their role in the document, treat names in case titles as other cases, and leave out dates unless asked.
- The role hint now asks for the person by name and forbids saying the document uses a word it does not use.
- The photo prompt explains that an unmatched face says nothing about alteration and that a program named in the metadata saved the file at some point, not that it made a recent change.
- Splice scores and the flag level are shown with four decimals.

A fictional DOCX test (Experiment 27) then showed one more weakness: the reading step rewrote "Summarise this document" as "What is the main purpose of this document?", and the summary left out the suspect. Summary requests recognised by the word rules are now answered as typed; the reading step still provides their search words.

### Lesson

A rehearsal by a person finds what a keyword check passes: three answers had already passed the 30-question check with these flaws.

---

## Issue 37 - "How Many Times Is X Mentioned?" Was Guessed, With Unrelated Sources

### Problem

In the demonstration on 2026-10-22, "how many times is X mentioned" questions were answered "twice", and every answer listed 6 sources, of which 2 contained the word and 4 had nothing to do with it.

### Root Cause

- For a specific question the page always gives the model the 5 best search matches plus the document card, which makes 6 sources. The search has no minimum relevance, so it returns 5 passages even when only 2 are relevant.
- The page listed every passage the model read, not only the ones it cited.
- The model sees only those passages, so it can only count what is in them. "Katz" appears 15 times in the Katz opinion; the model said twice.

### Resolution

- Counting questions ("how many times is X mentioned", "how often does the word X appear", "how many mentions of X") are answered by the code, not the model: X is counted as a whole word, ignoring capitals, in every page of a PDF or every paragraph and table row of a DOCX, and the answer lists each place with a quote, each cited. "He" or "she" in such a question is first resolved by the reading step; the model never counts.
- Every source now says whether the answer cites it. The page shows the cited passages as source cards and folds the rest under "Also read, not cited"; the command line lists them apart too.

### Result

Experiment 28: 9 of 9 counts on the two demonstration documents equal an independent count made directly from the files.

### Lesson

A language model shown a few passages cannot count across a document; anything exact (counts, lists of every place) should be computed, with the model only for language.

---

## Issue 38 - PSCC-Net Is Unreliable on Shrunk Photos and Smooth Areas

### Problem

The network works on the image at full size, about 13 seconds per 1,024-pixel image on the laptop's CPU, so large photos were shrunk to 1,024 pixels first. On the Apollo 11 portrait (8,164 x 6,552), both the original and the copy-move version then scored 0.99 with the whole photo marked; shrinking with a different filter gave 0.72 and 6-14% marked.

### Investigation

1,024-pixel crops at full resolution, without shrinking:

| Crop | Original photo | Copy-move version |
|---|---|---|
| Around the pasted flag | 0.008, nothing marked | 0.367, 6.5% marked: box (1,247, 791)-(1,835, 1,361), where the flag was pasted at (1,250, 800)-(1,830, 1,350) |
| A face | 0.003, nothing marked | 0.010, nothing marked |
| Smooth moon backdrop | 1.000, 99.6% marked | 1.000, nothing marked |

At full resolution the mask found the pasted region almost exactly, and real detail scored near 0. The smooth backdrop was flagged as edited in the untouched photo.

### Resolution

Results on shrunk photos are marked as such and the command warns that they are unreliable. CASIA v2 images (at most 800 pixels) are scored at full size. Whether photos should be checked in full-resolution tiles is decided after the CASIA v2 test; at about 13 microseconds per pixel, a 12-megapixel photo would take about 2.5 minutes on the CPU.

A full-resolution tiled check was then added (overlapping 1,024-pixel tiles; the most suspicious tile gives the score and the box, and the marked share counts each pixel once). It was first used only when asked for, until the CASIA v2 test (Experiment 29) measured the network's false alarms on untouched photos: 0.7% of JPEG files. If tiles behaved like those photos, an untouched 12-tile photo would have one flagged tile 8% of the time (4-16%). Since shrinking was never measured, tiles became the default (Decision 41), with the number of flagged tiles reported. Shrinking remains as `--shrink`, with its warning. The moon backdrop shows that smooth areas can push the real rate higher, so a single flagged tile in a large photo is a weak lead. On the 100 project photos the tiled check then flagged 81 (Experiment 30), so PSCC-Net is now used only on photos up to 1,024 pixels (Decision 43).

### Lesson

Resizing is itself a trace that forgery detectors respond to: a detector must see the photo as it was saved.

---

## Issue 39 - PSCC-Net Flags Most Full-Size Phone Photos (False Alarms)

### Problem

On CASIA v2, PSCC-Net flagged 7 of 990 untouched JPEG photos (0.7%), at its authors' rule of 0.5 (Experiment 29). Run over the 100 project photos at full resolution, in 1,024-pixel tiles, it flagged 81 (72-87%): 51 of 63 JPEG and 30 of 37 HEIC or PNG (Experiment 30).

The collection is not known to hold more than a few edited photos: the owner named one, and the re-save check flagged 5. So most of the 81 flags are false alarms.

### Investigation

- 81% / 0.71% = about 114 times the CASIA false-alarm rate.
- 81% / 8.2% = about 10 times the estimate made before the run, far outside its 4.0-16.1% interval.
- If PSCC-Net caught every edited photo, at most 5 / 81 = 6.2% of its flags would be right (1 / 81 = 1.2% if only the named photo is edited).
- JPEG and HEIC or PNG were flagged at the same rate, so the file format is not the cause.

Two causes were possible: many tiles per photo, or full-size phone photos looking edited to the network (smooth areas, sharpening, noise reduction). `python -m src.ingestion.images.pscc_check stats` separated them from the saved results, counting only:

- 969 of 1,877 tiles were flagged (51.6%), about 73 times the 13 expected at the CASIA rate;
- 54 of the 100 photos had more than half of their tiles flagged, and only 19 had none;
- a flagged photo had a median 90% of its pixels marked as edited, against a 16% mean pasted region on CASIA.

So it is the second cause: the network reacts to full-size phone photos themselves, all over the photo. Fewer tiles, or a rule on how many tiles are flagged, cannot fix it.

On public, untouched VISION phone photos (Experiment 31), shrinking did not help either: 67 of 70 were flagged shrunk to 1,024 pixels and 13 of 14 at full size. Since CASIA's small untouched photos were flagged only 0.7% of the time, the remaining suspects are the scale the network was trained at (256-pixel crops) and the difference between camera photos and CASIA's older web photos. Scale was ruled out (Experiment 32); compression was confirmed (Experiment 33: 0 of 70 flagged after a JPEG save at quality 75). But the same JPEG save also hides real splices (Experiment 34: 3% of CASIA JPEG splices caught), so PSCC-Net was withdrawn (Decision 44).

### Resolution

Decision 43: PSCC-Net is used only on photos up to 1,024 pixels, the size its rule was measured at.

- On the question page, a larger photo shows the splice check as not run, with the reason.
- The pipeline leaves larger photos out unless `--all-sizes` is given.
- The single-photo command warns that its result on a large photo is not calibrated.

Whether PSCC-Net can be used on full-size photos at all is to be measured on public, untouched phone photos (VISION), never on the case collection: at full size in tiles, and shrunk to 1,024 pixels like the CASIA photos it handled well.

### Lesson

A false-alarm rate measured on one kind of photo does not carry over to another. Before a rule is trusted on the photos a case will hold, it must be measured on untouched photos of the same kind, at the same size.


## Issue 40 - Attachments Show the Date They Were Read, Not the Date They Hold

### Problem

An Enron credit worksheet from 2001 (AltaGas Services ISDA CW.xls) read "PREPARED BY: | DATE | 11/17/2026", the day the mailbox was read. Its date cell holds a formula such as TODAY(), and LibreOffice recalculated it while converting the file. The same happens to date fields in Word files.

### Investigation

Mailboxes read on 2026-11-17: 8 of 257 attachments showed that day's date, 3 in harris-s (two weekly spreadsheets and a Word memo) and 5 in bailey-s (credit worksheets), none in south-s. One of them, sharris1001wk3.xls, was behind a question of Experiment 52.

### Resolution (2026-11-17)

src/ingestion/emails/stored_dates.py, applied to every attachment LibreOffice converts:

- **The stored value is put back.** A spreadsheet keeps, next to each formula, the result it had when it was last calculated and saved. For an .xls, 7-Zip extracts the Workbook stream from a copy and its FORMULA records are read for calls to TODAY() and NOW() (Excel's function numbers 221 and 74) and their stored results; for an .xlsx, the sheet XML gives each formula's saved value. Nothing is recalculated. When the dates showing the day of reading match these cells one for one, each is replaced by the stored date, written the same way, with a note: "11/19/2001 [the value the file stores for its NOW() formula, last calculated 19 Nov 2001 13:00; opening the file showed 11/17/2026]".
- **The last calculation time becomes a part of its own** ("This spreadsheet has 4 cells with TODAY() or NOW() ... last calculated on 19 Nov 2001 13:00"), since it tells roughly when the file was last worked on.
- **Otherwise the date is marked**, for example in a Word file whose date field was updated, or when the counts do not match: "11/17/2026 [the day this file was read: a date formula or date field shows the day the file is opened, not a date the file stores]".
- The count-only check (src/evaluation/mailbox_counts.py) reports how many dates were put back or marked, so a case mailbox can be checked without opening it. Mailboxes are read again for this (mailbox version 7).

Check on the three public mailboxes, read again:

| Mailbox | Stored dates put back | Dates marked | Attachments |
|---|---|---|---|
| harris-s | 2 | 1 (a Word memo's date field) | 3 |
| bailey-s | 18 | 0 | 6 (one attached twice) |
| south-s | 0 | 0 | 0 |

The stored values agree with the mail around them: the AltaGas worksheet, sent on 19 November 2001, was last calculated that day at 13:00, and its own typed date reads 11/19/2001. A Word file's stored field result is not recovered yet; its date is only marked.

### Lesson

Converting a file is not only reading it: a converter can compute values the file does not hold. For evidence, text extracted from a file should be what the file stores, and anything computed on reading must be marked as such.
