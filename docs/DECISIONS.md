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

---

## Decision 20 - Enforce Offline Operation at Run Time

Decision 5 is now enforced rather than assumed.

The pipeline runner and the ask command set offline mode for the search and language models, and the local model server starts from model files on disk rather than downloading them.

Reason:

The system must work, and be demonstrable, with the computer disconnected from the internet.

---

## Decision 21 - One Local Vision-Language Model

Qwen2.5-VL-7B (GGUF, llama.cpp) describes photos and answers questions about both photos and documents.

The laptop's integrated GPU shares about 8 GB of memory, which cannot hold two 7B models at once.

Qwen3-4B remains available for text-only work; per Decision 6, the model stays replaceable.

---

## Decision 22 - Record What Code Produced Each Result

Every pipeline run records the Git commit and warns when the code had uncommitted changes.

Reason:

A result that cannot be tied to the exact code that produced it cannot be reproduced or audited.

---

## Decision 23 - Tests First, With a Regression Baseline

New code is written test-first: failing tests, then the code that makes them pass.

A regression test pins the corpus-level counts, guarded by the expected document count, so that new documents and code changes are told apart.

Tests use only synthetic data and never read evidence.

---

## Decision 24 - Measure Every Component on Data With Known Answers

Each image component is evaluated on public datasets whose correct answers are known (LFW, COCO, Open Images, VISION, CoMoFoD, CASIA v2) before it is trusted on evidence.

Every rate is reported with its 95% confidence range (Wilson interval), because samples of tens to hundreds of photos give wide margins.

---

## Decision 25 - Separate Development and Test Data

Settings may be chosen on a development set, never on the test set.

Examples:

- the copy-move rule was chosen on COCO forgeries and then run unchanged on CoMoFoD;
- the splice network's best training pass was chosen on held-back validation photos, never on the benchmark photos.

When a development estimate does not carry over (copy-move false alarms rose from 0% on COCO to 7.1% on CoMoFoD), the gap is reported, not tuned away.

---

## Decision 26 - Photo Checks Produce Leads, Not Findings

Faces, objects, re-save, copy-move and splice results are reported as leads for a person to verify.

Preferred wording includes:

- suspected;
- weak (worth a look);
- the check suggests.

Avoid:

- edited;
- forged;
- identified as;

unless confirmed by a person.

This extends Decision 16 to photos.

---

## Decision 27 - Several Stages May Write One Record; Each Re-Reads Before Saving

Photo records are enriched by several stages that can run at the same time (descriptions, objects, checks).

Each stage re-reads the record from disk and writes only its own fields.

Re-running metadata extraction carries later-stage results over when the photo's SHA-256 is unchanged.

---

## Decision 28 - Names Attach to Faces Only Through a Reviewer

The system groups faces; a person names the groups.

A new face is matched to a named person only at the cosine-similarity threshold validated on LFW (0.363).

---

## Decision 29 - Compare a Photo With Its Own Camera

There is no set of known-original photos for the collection, so the re-save check compares each JPEG with the other JPEGs from the same camera model, leaving itself and exact copies out.

Camera models with too few other photos are reported as such rather than guessed at.

---

## Decision 30 - Flag Rules for the Forgery Detectors

Copy-move:

- suspected at 10 or more matched points agreeing on one shift, rotation and scale;
- weak (for review) at 6-9.

Splice network:

- flagged when its most suspicious 64 x 64 piece reaches the score that flagged 5% of untouched COCO photos (0.9952).

Both rules were set on development data before any held-out test.

---

## Decision 31 - Train a Model Only After a Measured Baseline

The splice network was trained because classical splice checks were measured first and did no better than guessing.

Its training photos are COCO photos kept apart from the benchmark sample, so the benchmark remains a fair test.

---

## Decision 32 - Guard Against Dataset Shortcuts

In CASIA v2 many forgeries are TIFF while the untouched photos are JPEG, so a detector can succeed by telling formats apart.

The splice network is therefore also scored on JPEG files only.

Similarly, HEIC and PNG photos are reported apart from JPEGs, since the network was trained on JPEG splices.

---

## Decision 33 - Research Datasets Only Where Their Terms Allow

CoMoFoD and CASIA v2 are used for internship research, as confirmed by the mentor.

Each dataset is cited when its results are reported.

---

## Decision 34 - Keep Case Content Away From the Cloud Coding Assistant

Development is assisted by a cloud AI coding assistant (ChatGPT until mid-October 2026, Claude since 2026-10-16), while evidence processing runs entirely on the local computer.

The assistant works only in the code and documentation folders, and asks for counts, metrics and error messages rather than document text, photos or names from the case.

---

## Decision 35 - The Splice Network Is Experimental

The splice network found splices made like its training ones (AUC 0.94-0.98) but was at chance on hand-made CASIA v2 splices (AUC 0.50 on JPEG files).

It stays in the pipeline as an experiment. Its results are shown with that warning, and the question-answering model is told to give them little weight.

It is not presented as a working splice detector until it passes a held-out test on hand-made forgeries.

---

## Decision 36 - Single-File Questions Get Their Own Answering Step

Questions about one file use a prompt and passage selection suited to one document and to the vision-language model; the corpus RAG and its evaluation are left unchanged.

Every answer still cites its passages. Where the model gives no citations, sentences are matched to their closest passage, only above a similarity threshold, and the answer says so; a sentence with no close passage stays uncited rather than being given a source it does not have.

---

## Decision 37 - The Model Reads Each Question Before the Search

Word rules alone could not keep up with how people ask: every rehearsal turned up a new wording, misspelling or follow-up that the rules missed, and each fix covered only that wording.

So before searching, the model now reads each question together with the document card and the last two questions and answers. It returns three things as JSON: the kind of question, one standalone rewrite of it (spelling fixed, "he" or "it" resolved from the conversation), and search words phrased the way a document would phrase them.

The word rules stay, for two reasons:

- they still decide clear cases (a summary or a who-is-named question);
- if the model's reply cannot be read, they take over and the question as typed is searched, so a question is always answered.

When the rewrite differs from what was typed, the page shows "Understood as: ..." so a wrong reading can be seen.

This costs a second, short model call on every question (a JSON reply of at most 150 tokens).

---

## Decision 38 - A Fixed Question Set Judges Changes to the Question Page

Changes to the question page are judged on a fixed set of 30 everyday questions about the three public demo files, not on the question that last failed.

The words a right answer must contain were written down before the first run.

The set was written for the demo and is used to improve it, so it is a development set: a high score shows that everyday questions work, not that any question will. The test of unseen questions is the demo itself, and later a second set that is not used for changes.

---

## Decision 39 - Counts Are Computed, Not Generated; Sources Show Only What Is Cited

How often a word or name appears in a file is counted by the code over the whole file, with every place listed and quoted, and never left to the model, which sees only a few passages.

Answers list as sources only the passages they cite; the other passages the model read are kept, folded away, as "Also read, not cited", so they cannot be mistaken for evidence.

---

## Decision 40 - A Published Splice Detector Must Never Have Seen the Test Set

To replace the experimental splice network, a published, pre-trained detector was looked for that runs offline on the CPU, has weights and a licence that can be used, and was not trained on the data it will be tested on.

- CAT-Net (Kwon et al.): the best licence (code Apache 2.0, weights CC-BY 4.0), but trained on CASIA v2, so a CASIA v2 test would measure memory, not generalisation.
- TruFor (Guillaro et al., CVPR 2023): strong, but licensed for informational and non-profit use only, and trained on a set that includes CASIA v2.
- ManTra-Net (Wu et al., CVPR 2019): trained on synthetic data only, but academic and non-commercial use only, and written for TensorFlow 1.
- PSCC-Net (Liu et al., IEEE TCSVT 2022): chosen. MIT licence, PyTorch, about 3.6 million parameters (15 MB of weights) and runs on the CPU. The paper states that the pre-trained model learned only from a synthetic dataset of about 380,000 images (COCO, KCMI, VISION and Dresden), and that CASIA v2 was used only for a separately fine-tuned version.

The repository does not state in words which version its released weights are; its test lists (CASIA-D, NIST16 "for pretrained") point to the pre-trained one. This is recorded as an uncertainty.

PSCC-Net is judged by its authors' own decision rule (probability 0.5 or more), with nothing set on CASIA. Its code is kept in src/ingestion/images/pscc with its MIT licence; its weights are downloaded once from a pinned commit and checked against their SHA-256 hashes.

---

## Decision 41 - PSCC-Net Is the Splice Check, as a Lead with a Place to Look

On CASIA v2 (Experiment 29), PSCC-Net reached AUC 0.79 on JPEG files, against 0.50 for the project's own splice network, and flagged 0.7% of untouched JPEG photos. It replaced that network in the pipeline (the splice stage now runs pscc_check collection, skipping photos already checked) and on the question page (2026-10-27).

- The authors' rule (0.5 or more) is kept; nothing was set on CASIA.
- A flag is a lead, shown with its box and most suspicious point (in the pasted region 79% of the time, 5 times chance). "Not flagged" never clears a photo: 85% of JPEG splices were missed.
- Photos larger than 1,024 pixels are checked in full-resolution tiles by default, with the number of tiles flagged. Shrinking was never measured and proved unstable (Issue 38); it remains only as a quick look (`--shrink`), marked unreliable. A 12-megapixel photo takes about 2-3 minutes (9-14 s per tile). The question page runs it only up to 24 tiles (about 25 megapixels, about 5 minutes); a larger photo shows the check as not run, with the command that checks it. Superseded for photos larger than 1,024 pixels by Decision 43.
- A flag on a file that is not a JPEG is labelled weaker: on CASIA, uncompressed files were flagged far more often, edited or not (TIFF splices 77%, untouched BMP 2 / 10).
- On the page, "not flagged" shows as a grey "Not flagged", never as "Clear".
- Copy-moves stay with the project's own detector, which caught as many (31% against 28%) and shows what was copied where.

---

## Decision 42 - Every Test and Training Run Gets Figures

Results are drawn as well as tabled, so they can be understood at a glance and reused in reports. The figures are made by code from the saved results, never by hand, using the shared style in src/evaluation/charts.py: two colours from a validated palette, plus line styles or hatching so they still read in black and white, 95% intervals on rates, and IEEE column widths.

Figures of public datasets go into docs/figures/<dataset>. Figures about the case collection stay in outputs/, like everything else about it.

The first set is the CASIA v2 test (Experiment 29): `python -m src.evaluation.casia_benchmark figures`.

Every command that draws charts opens them at the end in the computer's own image viewer (offline), so results are seen as soon as a run finishes; `--no-show` saves them without opening. This is done so far for casia_benchmark (score, score-pscc and figures) and pscc_check stats; the older benchmarks get charts when they are next run.

---

## Decision 43 - PSCC-Net Only on Photos the Size It Was Measured At

In full-resolution tiles, PSCC-Net flagged 81 of the 100 project photos (Experiment 30). Its rule was measured on CASIA photos of at most 1,024 pixels, each checked whole.

- The question page runs it only on photos up to 1,024 pixels. On a larger photo the check shows as not run, with the reason.
- The pipeline checks only photos up to 1,024 pixels, unless `--all-sizes` is given (for research).
- Before it is used on larger photos again, a rule must be set for them on public, untouched phone photos (for example VISION's), never on the case collection. A rule on how many tiles are flagged cannot work: half of all tiles of the project photos were flagged (Experiment 30).
- The single-photo command still tiles a large photo, and warns that the result is not calibrated.

Update (2026-10-29): on untouched VISION phone photos, shrinking to 1,024 pixels did not help (67 of 70 flagged, Experiment 31). The 1,024-pixel limit is therefore safe only for photos like CASIA's; a phone photo of that size would most likely be flagged too.

---

## Decision 44 - PSCC-Net Is Withdrawn as a Splice Check

PSCC-Net's verdict depends on compression more than on editing (Experiments 31 to 34):

- untouched camera photos without a fresh JPEG save are flagged at almost every size (94-97% of VISION photos);
- after one JPEG save at quality 75, false alarms vanish, but so does detection: 3% of CASIA JPEG splices caught, AUC 0.56.

So:

- The question page no longer runs it; the splice check shows as unavailable, with the reason.
- The pipeline no longer has a splice stage.
- The code, the single-photo command and the benchmarks stay, for research and for the paper.

The project has no reliable splice check for camera photos. Copy-move detection and the re-save check are unaffected. Decisions 41 and 43 are superseded.

---

## Decision 45 - The Camera Fingerprint Is the Project's Splice Approach

The fingerprint check with a predictor (Experiment 36) is the only splice check tested here whose flags were right on new photos: 0 of 70 false alarms and 14 of 14 flags inside the pasted region, including after a JPEG save. It is kept as the project's splice approach, as a lead with a place to look, and "not flagged" never clears a photo (it finds about 20% of splices).

It is not on the question page yet. Three things come first:

- fingerprints of the whole sensor, not only the central 1,024 pixels (now 13-21% of a photo);
- a test on realistic, hand-made forgeries with known camera fingerprints, such as Korus and Huang's Realistic Tampering dataset (access on request; its terms to be checked);
- a way to build a phone's fingerprint from ordinary photos in a case, since flat photos of walls or sky are rarely available.

Any change to the method is developed on development photos only; the new VISION photos of Experiment 36 have now been seen.

Update (2026-11-03): splice work is paused here. The project keeps the re-save, copy-move and metadata checks, and the fingerprint check stays a research result; the three steps above wait until edit detection is asked for again.

---

## Decision 46 - A Count Never Merges Part of a Name Into the Full Name

When the question page counts messages from or to a person, a header entry that holds only part of the name asked about ("stephanie", "panus" or "harris" for a full name) is no longer added to the count. The answer gives the messages with the full name, then, apart, the messages with only part of it, which header forms they were and how many, so the investigator decides whether they are the same person.

Before, both were added together: on the test mailbox, 76 messages "sent to Stephanie Panus" included 22 addressed only to "stephanie" or "panus", which nothing in the headers ties to her (Experiment 41). A tool for evidence must not make that call silently.

Update (2026-11-12): listings follow the same rule. Asked to list the messages between the owner of a public mailbox and Mary Kay Miller, the listing code took 10 messages with the owner's full name and left out the 2 in which he is stored only as "harris"; for a named person it took partial matches in without saying so (Experiment 51). A listing now gives the messages where every name matches in full, then, apart, those where a name matches only in part, with the forms found. On the NIST mailbox, the suspect's 5 e-mails addressed to a bare "spy" are listed apart from the 6 sent from spy.conspirator@nist.gov.


## Decision 47 - Files and Timelines Are Made From the Answer's Own Rows

A file made on request holds what the page answered, written by code: a list or a timeline as the rows the code found in the headers, any other answer as its text and cited sources. The language model does not rewrite the answer for the file, so the file cannot say more, or other, than the answer that was checked. Every file names the file asked about, the question, when it was made and its sources, and says that it is a lead to verify.

A timeline of messages is built from the headers by code, like counts and listings (Decisions 39 and 46), because times, senders and recipients are exact there; only "what was said" comes from the message itself, as the sender's first words. A timeline of a document is the model's reading of dated passages, and is labelled so.

No new package was added: the spreadsheet is written as Office Open XML directly, the CSV file with a byte-order mark so Excel reads its accents, the PDF with PyMuPDF and the Word file with python-docx, all already used by the project.

Update (2026-11-15): a document's timeline stays the model's reading, but what code can check is checked before it is shown: citations must name a passage that was given, times are taken from the cited passage, an event given twice is merged, and the events are put in date and time order (Experiment 54). An answer that repeats itself is not shown at all. Each event's date must be given by the passage it cites; an event whose date no passage gives is shown marked, not removed, since the model may have worked it out (Experiment 55).

## Decision 48 - The Internship Covers Documents, Images and E-mail

The onsite supervisor confirmed on 2026-11-17 that the internship's scope is the one planned at the start: documents, images and e-mail. Traces kept by the operating system (registry, browser history, USB device records, deleted files, cloud sync logs) are out of scope. The NIST Data Leakage case (Experiment 49) showed that 54 of its 60 questions need such traces; that gap is a finding about what the assistant covers, not unfinished work, and reading them may be taken up after the internship.

## Decision 49 - The Question Page Works Like a Chat Assistant

On 2026-11-26 the question page (src/rag/ask_page.html) was redesigned to work the way investigators know from chat assistants, without changing what it does or what it sends anywhere: nothing is loaded from the internet, and the server, its routes and the answers are the same.

- **A start like a chat assistant:** a greeting ("How can I help you?") and one rounded message box in the middle of the page, with + to attach a file (PDF, Word, Outlook mailbox or photo), shown as a chip in the box. A question typed before a file is attached is sent with the file once it is chosen. After the first question, the box moves to the bottom of the page.
- **Chats in the sidebar:** each opened file is a chat, titled by its first question, most recent first, with a search box; "New chat" returns to the start, and the sidebar can be closed. A chat can be started again (earlier questions forgotten), as before.
- **The top bar names the chat:** "New chat" at the start, then the file's name and kind (for example "zl_harris-s_000.pst · Outlook mailbox").
- **The local model's state in the sidebar's offline badge:** "Local model ready" with a green dot, or "Model not running" in red, from a new route, `/status`, which asks the model server for its health and settings, checked every 30 seconds; the model's name and settings ("Qwen2.5-VL-7B-Instruct", "Q4_K_M · 4,096-token window") are in the badge's tooltip.
- **Replies:** the answer as plain text in paragraphs, with numbered citations that show their passage on hover; notes, cited sources, passages read but not cited, timelines, files made on request and photo checks are kept as before; "Thinking" with the time elapsed while the answer is written; a row with Copy, "a lead to verify, not a finding", and the time taken.
- **Dark, light or the system's theme**, remembered in the browser, as before.

Checked in the browser with a stand-in for the model (answers with citations, a mailbox timeline, a spreadsheet made on request), in both themes, and the status route against the running model server; 626 tests pass, 2 of them new for the status route.

