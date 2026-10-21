# Forensic AI Research & Development

A local forensic AI research project focused on ingesting, analyzing, searching, and reporting on digital evidence using machine learning, deep learning, and large language models.

Everything runs on one Windows laptop, offline. The system assists an investigator: its outputs are evidence-backed leads with their sources, never conclusions.

## What it does

**Documents and email**

- PDF (native text, OCR only where needed), DOCX, legacy Word and RTF (converted with LibreOffice), image documents (OCR) and PDF reviewer annotations
- PST mailboxes: one record per message, attachments saved separately
- Every record keeps its file's SHA-256 and the page, paragraph or message it came from

**Analysis**

- Entities: spaCy candidates, regex, GLiNER validation, domain rules, conservative normalization and context-aware disambiguation
- Relationships: entities in the same sentence (`CO_OCCURS_WITH`), with duplicate evidence counted once
- Timelines: dates normalized, uncertain ones kept for review rather than forced onto the timeline
- Duplicate audit across documents and photos

**Search and questions**

- Keyword, exact phrase, semantic and hybrid search, with cross-encoder reranking
- Question answering (RAG) that cites its sources and refuses when the evidence does not answer
- Ask about a single file: a PDF, DOCX or photo, answered offline

**Photos**

- Metadata (EXIF, GPS, times, camera, software) and duplicate detection
- Descriptions by a local vision-language model (Qwen2.5-VL-7B)
- Faces grouped into persons (YuNet, SFace) and named by a reviewer; objects (YOLOX)
- Photo search by subject, person, face count, time of day and place
- Camera identification from the sensor's noise fingerprint (PRNU)
- Altered-photo checks: re-saving (JPEG structure), copy-move (SIFT keypoints) and splicing (a network trained here)

Every photo component is measured on public datasets with known answers (LFW, COCO, Open Images, VISION, CoMoFoD, CASIA v2), with 95% confidence ranges; see `docs/EXPERIMENTS.md`.

## Folders

| Folder | Holds | Shared? |
|---|---|---|
| `evidence/` | Case files | No: stays on this computer |
| `outputs/` | Everything the pipeline produces, derived from the evidence | No: stays on this computer |
| `src/` | The code: `ingestion`, `analysis`, `search`, `rag`, `evaluation` and `run_pipeline.py` | Yes |
| `tests/` | Automated tests, using synthetic data only | Yes |
| `docs/` | Project log, decisions, experiments, issues and fixes | Yes |

## Setup

1. Python 3.12 and a virtual environment:

   ```
   python -m venv .venv
   .venv\Scripts\activate
   python -m pip install -r requirements.txt
   ```

   This also installs spaCy's `en_core_web_sm` language model.

2. Programs that must be on the system PATH:

   - Tesseract OCR (with its `tessdata` folder), for scanned pages and image documents
   - LibreOffice (`soffice`), for legacy Word and RTF files
   - llama.cpp (`llama-server`), to run the local language models

3. Models, downloaded once while online and then used offline:

   - Hugging Face cache: `sentence-transformers/all-MiniLM-L6-v2` (search), `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranking), `urchade/gliner_medium-v2.1` (entities), `ggml-org/Qwen2.5-VL-7B-Instruct-GGUF` (photos and questions) and `ggml-org/Qwen3-4B-GGUF` (text questions)
   - `~/.cache/forensic-ai-rd/models`: `face_detection_yunet_2023mar.onnx`, `face_recognition_sface_2021dec.onnx` and `object_detection_yolox_2022nov.onnx`, from the OpenCV model zoo
   - `outputs/models/splice_cnn.pt`: made by `python -m src.evaluation.splice_training` (download, patches, train)

## Running

Run the whole pipeline (offline mode is enforced; `--allow-online` lifts it):

```
python -m src.run_pipeline
python -m src.run_pipeline --with-photos
python -m src.run_pipeline --only photos
python -m src.run_pipeline --list
```

`--from` restarts at a stage or group, and `--dry-run` shows what would run. Each run logs its Git commit to `outputs/pipeline_runs`.

Start the vision-language model from its local files (port 8081), in a separate window:

```
llama-server -m <Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf> --mmproj <mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf> --port 8081 -ngl 99 -c 4096 -np 1 --no-mmproj-offload
```

Check that everything is in place and works offline (it also prints the exact server command with the local model paths):

```
python -m src.rag.offline_check
```

Or use the local web page: open a file, ask questions, and see answers with their sources, and photos with boxes where the checks found something. It runs on this computer only and loads nothing from the internet:

```
python -m src.rag.ask_page
```

Then open http://127.0.0.1:8765 in the browser.

Ask about one file in the terminal (type questions one after another; an empty line stops):

```
python -m src.rag.ask_file "C:\path\to\file.pdf"
python -m src.rag.ask_file "C:\path\to\photo.jpg" "Who is in this photo?"
```

Ask about the whole document corpus (a text model on port 8080 by default; `--server-url` points it at the 8081 server instead):

```
python -m src.rag.forensic_rag "question"
python -m src.rag.forensic_rag "question" --server-url http://127.0.0.1:8081/v1/chat/completions
```

Search photos:

```
python -m src.search.photo_search --query "dog with a cat"
python -m src.search.photo_search --object knife --require-agreement
```

Benchmarks live in `src/evaluation` (`face_benchmark`, `coco_benchmark`, `openimages_benchmark`, `vision_benchmark`, `resave_benchmark`, `copy_move_benchmark`, `comofod_benchmark`, `splice_benchmark`, `casia_benchmark`); each file's docstring gives its steps.

## Tests

```
python -m unittest discover -s tests
```

New code is written test-first. The tests never read `evidence/` or `outputs/`.

## Documentation

- `docs/PROJECT_LOG.md`: what was built, in order
- `docs/DECISIONS.md`: design decisions and their reasons
- `docs/EXPERIMENTS.md`: measurements and conclusions
- `docs/ISSUES_AND_FIXES.md`: problems found and how they were fixed

Every significant result, decision or fix is recorded there as it happens.

## Datasets

Public research datasets are used for evaluation only, under their terms, and cited when reported: LFW, COCO 2017, Open Images V7, VISION (Shullani et al., 2017), CoMoFoD (Tralic et al., 2013) and CASIA v2 (Dong, Wang and Tan, 2013; corrected version by namtpham/casia2groundtruth).
