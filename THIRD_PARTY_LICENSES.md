# Third-Party Licenses & Dataset Redistribution Policy

## Project License Status

No open-source license has been adopted for the VisionAssistant codebase yet pending joint contributor approval (**Ayushi Chutani** and **Vedant**). Until a root `LICENSE` file is approved and committed by the contributors, all rights to original project source code remain reserved.

Note that before selecting a public project license, contributors must account for **Ultralytics (`ultralytics`)**, which is distributed under **AGPL-3.0** (unless a separate commercial license is obtained from Ultralytics) or replaced with a permissively licensed detector.

---

## 1. Runtime & ML Library Dependencies

| Component | Package / Project | Upstream License | Redistribution in This Repo | Notes & Obligations |
| --- | --- | --- | --- | --- |
| **Object Detection** | `ultralytics` (`YOLO11n`) | **AGPL-3.0** (or commercial license) | **Code dependency only** (`yolo11n.pt` excluded via `.gitignore`) | Copyleft obligation under AGPL-3.0 applies to network-deployed derivative works using Ultralytics unless licensed commercially. |
| **Local VLM Runtime & Weights** | Ollama + `qwen2.5vl:3b` (Qwen2.5-VL) | **MIT** (Ollama) / **Apache-2.0** (Qwen2.5-VL 3B weights) | **External runtime only** (user runs `ollama pull qwen2.5vl:3b`) | Retain Apache-2.0 notice if weights are ever redistributed. |
| **Multilingual OCR** | `tesserocr` + Tesseract (`eng`, `hin`, `tam` `tessdata_fast`) | **MIT** (`tesserocr`) / **Apache-2.0** (Tesseract & `tessdata_fast`) | **Code dependency only** (`*.traineddata` excluded via `.gitignore`) | Users install Tesseract and `tessdata_fast` language files locally. |
| **Offline Speech-to-Text** | `faster-whisper` + OpenAI Whisper (`base`) + CTranslate2 | **MIT** | **Optional dependency only** (weights downloaded locally) | Permissive MIT license. |
| **Agent Orchestration** | `langgraph`, `langchain-core` | **MIT** | Dependency pin (`backend/requirements-agent.txt`) | External tracing (`LANGSMITH_TRACING`, `LANGCHAIN_TRACING_V2`) disabled by default. |
| **Deep Learning Framework** | `torch`, `torchvision` (`MobileNetV3-Small`) | **BSD-3-Clause** | Dependency pin (`*.pth` weights excluded via `.gitignore`) | Permissive BSD-3-Clause license. |
| **Web API & Validation** | `fastapi`, `uvicorn`, `starlette`, `pydantic`, `httpx` | **MIT** / **BSD-3-Clause** | Dependency pin (`backend/requirements.txt`) | Permissive licenses. |
| **Computer Vision & Imaging** | `opencv-python`, `pillow`, `numpy` | **Apache-2.0** (OpenCV) / **MIT-CMU** (Pillow) / **BSD-3-Clause** (NumPy) | Dependency pin (`backend/requirements.txt`) | Permissive licenses. |

---

## 2. Datasets & Private Assets (Strictly Excluded From Repository)

No raw image datasets, private currency photographs, or trained binary checkpoints are committed to this repository (enforced by `.gitignore` and verified across Git history):

| Dataset / Asset | Rights Status | Repository Policy |
| --- | --- | --- |
| **Self-Captured Indian Banknote Photographs (`171` photos)** | Private author-owned project photographs | **Excluded** from Git and public redistribution; stored strictly on local machine. |
| **Meshram et al. Indian & Thai Banknotes v1** (`DOI: 10.17632/2kfz5yc7pt.1`) | **CC BY 4.0** (requires author attribution, DOI, license link, and change log on redistribution) | **Excluded** from Git (`ml/datasets/*` ignored); cited in documentation only. |
| **Vishal Mane Kaggle 2020** (`indian-currency-note-images-dataset-2020`) | Listed CC0 on Kaggle, but contains mixed third-party origins without per-image provenance clearance | **Excluded** from Git and public redistribution. |
| **Roboflow v1 Export** (`yagniks-workspace/indian-currency-notes-q41gc`) | Export metadata lists CC BY 4.0, but manual screening found watermarked/specimen images without photo-level clearance | **Excluded** from Git, public redistribution, and model training. |
| **Wikimedia Commons CC0 Negatives** (2 resized household photos used in local A1.4 dev negatives) | **CC0** | **Excluded** from Git (`ml/datasets/*` ignored). |
| **Trained Model Weights** (`*.pt`, `*.pth`, `*.onnx`, `*.traineddata`) | Upstream / local training artifacts | **Excluded** from Git via `.gitignore`; users download upstream base models locally. |
