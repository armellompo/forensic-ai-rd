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

## 14. Stage Reached on 2026-10-10

The project then supported:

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

## 15. Development Assistant Moved From ChatGPT to Claude (2026-10-16)

Up to mid-October, development was assisted by ChatGPT.

On 2026-10-16 it moved to Claude, working through Claude Code in the Claude desktop app. The earlier context was carried over from a shared conversation, and work continued from where it stood.

Claude Code works directly in the code (src, tests) and documentation (docs) folders. It writes tests before code, and the developer runs the commands on the laptop and reports counts and metrics back. Evidence and outputs stay on the laptop and are not shared with the assistant (Decision 34).

Everything from section 16 onward was developed this way.

---

## 16. Pipeline Runner and Corpus Expansion (2026-10-17 to 2026-10-18)

A single pipeline runner (`python -m src.run_pipeline`) now runs every stage in order, in groups: ingest, entities, relationships, timeline, search, audits, and the optional photo stages.

Each run:

- forces offline mode for the language and search models;
- records the Git commit and warns when the code had uncommitted changes;
- writes a run log under outputs/pipeline_runs.

New document readers:

- image documents (screenshots, scanned figures) read with OCR: 6 / 6 files with text;
- legacy Word and RTF files converted with LibreOffice on a working copy: 7 / 7 files;
- PDF annotations (reviewer comments) read as their own evidence, with page stamps such as watermarks left out: 9 comment occurrences;
- DOCX files read folder by folder.

The searchable corpus grew from 91 to 104 documents.

A corpus-wide duplicate audit checked 204 records (documents and photos):

- 203 distinct files;
- 1 extra identical copy (same SHA-256);
- 3 groups of different files with the same text (reviewed and plain versions of the same PDF).

The full entity re-extraction for the larger corpus took 21,232 seconds (about 5.9 hours) on the laptop, against a much shorter estimate.

---

## 17. Email Ingestion (2026-10-20)

A PST reader writes one record per message (sender, recipients, subject, sent and received times, folder, message class, message ID and reply chain), linked to the PST file's SHA-256, and saves attachments separately.

It read the sample PST cleanly: 1 message, 0 failures.

The mentor's mailbox has not been received yet; email analysis waits for it.

---

## 18. Image Phase: Photo Ingestion and Description (2026-10-16 to 2026-10-18)

The mentor's direction for the image phase: identify faces, or search for specific subjects such as dog, cat or person.

A 100-photo collection was ingested:

- EXIF metadata, GPS, capture and modification times, camera and software;
- SHA-256 and a difference hash for duplicate and near-duplicate detection;
- metadata flags such as NO_EXIF, EDITING_SOFTWARE_TAG and MODIFIED_AFTER_CAPTURE;
- HEIC photos read with pillow-heif.

Every photo was described by a local vision-language model, Qwen2.5-VL-7B (GGUF, llama.cpp, on the laptop's integrated GPU): 100 / 100 photos, about 50 seconds each, 0 failures.

Descriptions are stored as structured JSON (description, visible text, setting, objects, people count) and indexed for search.

---

## 19. Image Phase: Faces, Objects and Photo Search (2026-10-19 to 2026-10-20)

Faces: OpenCV YuNet (detection) and SFace (matching). Faces are grouped into likely persons; a reviewer names groups in a CSV, and names attach to individual faces.

On the collection: 3 faces in 2 photos, 2 person groups.

Objects: YOLOX-S (80 COCO object types), stored with confidence scores.

Photo search filters by subject (description, detector or both agreeing), person name, face count, time of day, distance from a GPS point and recurring places.

---

## 20. Image Phase: Benchmarks on Public Data (2026-10-19 to 2026-10-20)

Every photo component was measured on public datasets with known answers:

- LFW (faces);
- COCO 2017 validation (subject search);
- Open Images V7 (guns, knives, phones, raccoons, deer);
- VISION (camera identification and re-save detection).

Results are in EXPERIMENTS.md, and in full in the shared write-up "Image Phase Evaluation".

Camera identification from the sensor noise fingerprint (PRNU) was added: a photo can be matched to the phone unit that took it.

---

## 21. Image Phase: Altered-Photo Detection (2026-10-20 to 2026-10-21)

Three kinds of alteration are now checked:

- re-saving: a JPEG's compression tables and file sections compared with other photos from the same camera model;
- copy-move: a region copied within the same photo, found by SIFT keypoint matching (Amerini et al., 2011);
- splicing: a region pasted in from another photo.

For splicing, two classical checks (JPEG block-grid misalignment and noise level) did no better than guessing on spliced COCO photos.

A small convolutional network was therefore trained on the laptop's CPU:

- 28,448 training pieces cut from 1,800 COCO photos spliced with random histories;
- 10 passes, about 70 seconds each;
- best pass chosen on 200 held-back photos.

On held-out spliced COCO photos it reached AUC 0.94-0.98.

Each check also runs over the photo collection and stores its result in the photo's record, as a pipeline stage.

Held-out tests on hand-made forgeries:

- CoMoFoD: the copy-move detector caught 49%, with 7.1% false alarms;
- CASIA v2: the copy-move detector caught 31% of copy-moves, with 0.7% false alarms; the splice network did no better than chance (AUC 0.50 on JPEG files).

The splice network is therefore reported as experimental. The next step for splicing is training on realistic forgeries, or adopting a published detector.

On 2026-10-24 a published detector was adopted for testing: the pre-trained PSCC-Net (Liu et al., 2022; MIT licence), chosen because its authors trained it on synthetic forgeries only, so CASIA v2 is an unseen test for it (Decision 40). It runs offline on the CPU, its weights are checked by SHA-256, and on the authors' own sample images it reproduced their results. On a large photo it proved unreliable once shrunk, but at full resolution it marked a pasted region almost exactly (Issue 38). Its CASIA v2 test is Experiment 29.

On CASIA v2 (2026-10-27), PSCC-Net reached AUC 0.79 on JPEG files, against 0.50 for the project's own network, and flagged only 0.7% of untouched JPEG photos. At its authors' rule it still missed 85% of JPEG splices, but its most suspicious point fell in the pasted region 79% of the time, against 16% by chance. It became the splice check, reported as a lead with a place to look (Decision 41). Large photos are now checked in full-resolution tiles by default. From now on, every test and training run also produces figures from its saved results (Decision 42), starting with this one. PSCC-Net then replaced the old splice network in the pipeline and on the question page; on the page a photo is checked at full resolution up to about 25 megapixels, and "not flagged" is never shown as clear. Run over the 100 project photos (2026-10-28), the tiled check flagged 81, against 0.7% of untouched CASIA photos (Experiment 30). PSCC-Net is now used only on photos up to 1,024 pixels, the size it was measured at; larger photos need a rule set on public phone photos first (Decision 43). At best, about 1 in 16 of its 81 flags could have pointed at a real edit (Issue 39). The tile counts then showed why: half of all 1,877 tiles were flagged, and a flagged photo was marked as edited over 90% of its area, so the network reacts to full-size phone photos themselves, not to local edits. On 70 untouched public phone photos from VISION (2026-10-29), shrinking to 1,024 pixels did not help: 67 were flagged, and 13 of 14 at full size (Experiment 31). PSCC-Net cannot yet be used on phone photos; the next test checks whether the network's training scale (256 pixels) is the cause. It is not: shrunk to 256, 384 and 512 pixels, 66 to 68 of the 70 photos were still flagged (Experiment 32). The remaining suspect is compression: PSCC-Net may read the absence of visible JPEG compression as editing. Confirmed: saving the shrunk photos as JPEG (quality 75) before the check took the false alarms from 66-68 of 70 to 0 of 70 at 256-512 pixels (Experiment 33). Whether that recipe still finds real splices is tested next on CASIA. It does not: through the recipe, PSCC-Net caught 3% of CASIA JPEG splices (AUC 0.56, near chance), against 15% (AUC 0.79) on the photos as stored (Experiment 34). PSCC-Net cannot separate editing from compression, so it was withdrawn from the page and the pipeline (Decision 44); splices in camera photos remain unsolved. The next approach measures the camera rather than learning from examples: a pasted region lacks the host camera's sensor fingerprint (PRNU), which the project already builds for camera identification. Its first test, on VISION photos with splices made for it, is Experiment 35. It ranked splices well (AUC 0.86, and 0.81 after a JPEG save, where PSCC-Net fell to 0.56), and its flags pointed at the pasted square, but at a level with about 5% false alarms it caught only 14%: textured and dark areas of untouched photos also look as if the fingerprint were missing. The next version predicts how strong the fingerprint should be in each block. That second version is Experiment 36, tested on VISION photos not used before. On 70 new photos it flagged none of the untouched ones (against 6 for the first version), and all 14 of its flags pointed inside the pasted square, also after a JPEG save; it found 20% of the splices. It became the project's splice approach, not yet on the page (Decision 45). Splice work was then paused (2026-11-03): the image phase continues with the photo-description grading, the paper and, once a mailbox is available, the e-mail phase. Grading in Excel proved slow, so a local grading page was added (2026-11-04): `photo_description_eval review` shows one photo at a time next to its description, takes the grades with buttons or keys, and saves them into the same review sheet after each photo. On the 30 randomly sampled photos the main subject was right in all 30 (95% interval 89-100%) and 27 descriptions were fully accurate (74-97%), with 3 invented and 2 wrong details in total (Experiment 37). That completes the image phase's evaluation, apart from the paused splice work.

The e-mail phase started on 2026-11-04 with public data while the real mailbox is awaited: two Enron mailboxes in Outlook PST (CC BY 3.0, privacy-reduced), checked by SHA-256. The PST reader read 2,782 messages in seconds; the 6 it could not read are most likely leftovers of messages the dataset deleted for privacy, and each is recorded. Two traits of real mailboxes surfaced: placeholder dates (145 items dated 1 January 1980) and almost no reply headers, so threads must be rebuilt from conversation topics (Experiment 38). Mailboxes then became questionable on the page and with ask_file (src/rag/mailbox.py): every passage cites its message (sender, recipient, date, subject), threads are rebuilt from conversation topics, placeholder dates are shown as not recorded, a mailbox card goes with every question, and counts of messages from, to or mentioning someone are computed from the headers and text. An 18-question development set on the harris-s mailbox is Experiment 39: 10 of 18 on the first run, the misses mostly caused by passages cut from e-mails too small to show who wrote what. The model now reads whole messages, ranked by meaning and by shared words with the sender's name weighted, and the score rose to 16 of 18. On a second mailbox kept aside for testing it scored 13 of 18 (Experiment 41): facts were found as well as before, but the mailbox card named no topic and counted unknown senders, one count merged a bare first name into a full name, and follow-up questions failed. Counts now give the messages with the full name and, apart, those with only part of it, so the investigator decides (Decision 46). The mailbox card then listed items without a sender apart and the names and terms the messages use most, follow-up questions were read with the previous turn, and the model was told how the e-mails show who wrote what (Experiment 42). On a third public mailbox, never used before, the question path answered 17 of 18 (Experiment 43); the one miss gave a capacity from an earlier notice that a later one had replaced. E-mail attachments are now read for their text (old Word, Excel and PowerPoint files through LibreOffice, PDF, RTF, text and links): 886 of 891 on the three public mailboxes, so questions reach what attachments say (Experiment 44). Image attachments now give their size, photo metadata and any text OCR finds in them, with tiny logos skipped and OCR noise from photographs left out (Experiment 45). E-mail then joined the pipeline: a mailboxes stage reads every PST in the evidence folder, attachments included, into the records the entity, search and timeline stages read, and an email_network stage lists who wrote to whom and when, with a timeline of messages (Experiment 47). Run on the evidence folder, the entity and later stages took about 11 minutes for 205 records, and the regression test, now checking the 104 documents apart from the e-mails, confirmed every count found before e-mail was added. The NIST CFReDS Data Leakage Case then served as a test written by others: the PST reader recovered 11 of the 12 e-mails NIST lists from the suspect's Outlook file, and the question page gave NIST's answer to 8 of 12 questions about them; 54 of NIST's 60 questions concern operating-system traces the assistant does not read (Experiment 49). Questions whose answers are only in attachments were answered in 9 of 12 cases (Experiment 46). On public scans, OCR found 75% of a receipt's words and the exact total in 81% of receipts, and the OCR filter kept no noise from 200 photographs but dropped 4% of readable documents (Experiment 48). The supervisor sent a small sample mailbox the same day; read on a count-only check (Experiment 40), it gave 100 messages, all readable, but 19 empty bodies, so the reader now also reads bodies Outlook keeps only as RTF; a second count run found all 19 were RTF-only and now have text.

---

## 22. Offline Question Answering on a Single File (2026-10-20 to 2026-10-21)

An ask command answers questions about one PDF, DOCX or photo:

- documents are read, indexed on their own and answered by the existing cited RAG;
- photos get every photo check (metadata, file structure, faces matched to labelled persons, objects, copy-move, splice), and the question then goes to the vision model with the photo and the check results.

One local model server answers both, from local model files, so no internet connection is needed.

It is the basis of the offline demonstration planned for 2026-10-22.

An offline readiness check (`python -m src.rag.offline_check`) confirms that every package, model file and program is present, that the search models load from the local cache alone, and that the model server answers. It also prints the exact server command with the local model paths.

A local web page (`python -m src.rag.ask_page`, http://127.0.0.1:8765) puts the ask command in a chat-style browser interface: open files (button or drag and drop), ask questions, and see each answer with its citations as clickable chips and the cited passages, or, for a photo, the check results and the photo with boxes where they found something. It follows the system's light or dark theme. It is built on Python's standard library, listens on this computer only and loads nothing from the internet. Follow-up questions about the same file reuse its index or photo checks.

Rehearsals on public files found problems that were fixed one at a time: every question refused (Issue 33), role questions such as "who is the main perpetrator" missed, misspellings and everyday wordings missed, and "Thank you" answered as a question (Issue 34). Because each fix covered only the wording that failed (Issue 35), the page was changed on 2026-10-21 so that any question can be handled:

- the model reads each question first, with the file's document card and the last two turns, and rewrites it as one standalone question with search words (Decision 37); word rules remain as the fallback;
- each file gets a document card (its opening, and the names and dates across the whole document, with pages), sent with every answer;
- each open file keeps its conversation, so follow-ups such as "what was he convicted of?" are understood.

On a fixed set of 30 everyday questions about the three public demo files, 30 passed (95% range 89-100%), with a median of 42 s per question (Experiment 26). It is a development set, so the score shows that everyday questions work, not that any question will (Decision 38).

A rehearsal that evening found noisy names and dates in the document card, a misworded role answer and two wrong inferences on an edited photo (Issue 36); they were fixed the same night. On a fictional DOCX the page had never seen, 11 of 12 questions were answered correctly, and the 30 questions scored 29 of 30 on the new code (Experiment 27).

On 2026-10-22 the page was redesigned around the evidence: hovering a citation shows the cited passage and its page; sources sit under each answer as cards, and clicking a citation opens its card; photo checks are status tiles (Clear, Found, Worth a look, Flagged); the boxes on a photo can be shown or hidden by kind, their labels no longer cover each other, and the photo opens full screen; a switch sets a light or dark theme for projectors; and "New chat" starts a new conversation about a file (its photo checks are kept). It was checked in the browser with canned answers, in light and dark themes and at phone width.
The sidebar followed: a tinted panel of its own, file-type icons with each file's question count, the open file shown as a raised card, and the offline status and privacy note together in one footer.

The demonstration on 2026-10-22 went well. Its one problem was counting: asked how many times a name was mentioned, the model said "twice" and listed 6 sources, 4 of them unrelated (Issue 37). Counting is now done by the code over the whole file, with every place quoted, and agreed with an independent count on 9 of 9 questions (Experiment 28); answers now show only the passages they cite, with the rest folded away (Decision 39).

On 2026-11-15, after the onsite supervisor's suggestion, the page gained timelines and files on request (Experiment 53, Decision 47). "Create a timeline of the discussion between A and B" is answered by code from the message headers and drawn by day, with each sender's own words and partial names marked; a document's timeline is the model's reading of its dated passages. Adding "in a spreadsheet", "as a PDF" or "in a Word document" to a question, or asking "Put that in a spreadsheet" after it, also gives the answer as a file to download, with its sources and the reminder that it is a lead to verify. A first run on the fictional report cited a passage that did not exist, gave one event twice and put 07:40 before 02:10; the code now checks such timelines before they are shown (Experiment 54).

---

## 23. Current Stage

The project currently supports:

Evidence
→ integrity hashing
→ document, image-document, legacy-document, annotation and email ingestion
→ OCR
→ search and cited RAG
→ entity extraction, validation, normalization and disambiguation
→ relationships and timelines
→ duplicate audit
→ photo metadata, descriptions, faces, objects and photo search
→ camera identification
→ altered-photo checks (re-save, copy-move, splice)
→ offline question answering on a single file
→ timelines of messages and files made on request (spreadsheet, CSV, PDF, Word)

Every image component has a measured accuracy on public data, with 95% confidence ranges.

---

## Documentation Rule Going Forward

Whenever a significant experiment, problem, fix, architectural decision, or measurable result occurs, it should be recorded in the appropriate file under docs/.

The documentation itself is considered part of the research output.
