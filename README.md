# AI Hematology Analyzer & Voice Assistant

An end-to-end web application that automates Complete Blood Count (CBC) analysis from microscopic blood smear slides, combines cell counts with manual laboratory findings, persists scan history, and provides an interactive **AI Hematology Voice Assistant & Report Bot**.

## Features

- **YOLOv11 + Computer Vision Cell Detection**:
  - Uses custom-trained YOLOv11 BCCD weights (`training/runs/detect/yolov11_bccd/weights/best.pt`) when available to detect and annotate **RBCs**, **WBCs**, and **Platelets**.
  - Automatically falls back to an OpenCV HSV/contour-based blood smear detector (`backend/cell_detector.py`) when custom weights aren't trained or yield no blood cell detections.
- **Comprehensive Lab Data & Patient Intake**:
  - Captures patient details (`patient_name`, `blood_group`), **Coagulation/Hematology** (`PT`, `BT`, `CT`, `ESR`), and **Screening/Biochemistry** (`HIV 1&2`, `HBsAG`, `RBS`, `CRP`, `Serum Ferritin`, `HbA1C`).
- **AI Hematology Voice Assistant & Mini-Bot**:
  - **Report Briefing Card**: Inline spoken audio summary (`gTTS`) and one-click follow-up questions directly beneath generated scan reports.
  - **Interactive Voice & Text Chat**: Dedicated **Voice Assistant** page supporting browser microphone input and speech synthesis (HTML5 Web Speech API), native audio recording (`st.audio_input` + `SpeechRecognition`), and text chat.
  - **Clinical Reference Interpretation**: Evaluates CBC counts and lab values against reference ranges and surfaces categorized warning/alert flags.
  - **Hybrid Intelligence**: Uses a built-in rule-based hematology engine out of the box, with optional **Google Gemini** (`gemini-2.5-flash` / `gemini-1.5-flash`) integration when an API key is provided in Assistant Settings.
  - **Demo Report Mode**: Load a sample blood report from the sidebar or Voice Assistant page to test the workflow without uploading a slide.
- **FastAPI Backend**:
  - Exposes REST endpoints for slide analysis (`/analyze`), report history (`/reports`), voice assistant chat (`/assistant/chat`), report interpretation (`/assistant/interpret`), and health checks (`/`, `/health`).
- **Flexible Persistence (MongoDB + Local JSON Fallback)**:
  - Connects to MongoDB (`MONGO_URI`, default `mongodb://localhost:27017`) and gracefully falls back to persistent local JSON storage (`backend/data/reports.json`) if MongoDB is unreachable.
- **Streamlit Multi-Page Dashboard**:
  - Three integrated views: **New Scan & Analysis**, **Voice Assistant & Mini-Bot**, and **Scan History** (including loading historical reports back into the Voice Assistant).

## Project Structure

```text
.
├── backend/
│   ├── main.py               # FastAPI server, YOLO/CV inference & assistant endpoints
│   ├── database.py           # Async MongoDB client (Motor) with local JSON fallback
│   ├── cell_detector.py      # OpenCV fallback detector for RBC, WBC, and Platelets
│   └── assistant_engine.py   # Report interpreter, rule-based/Gemini QA, and gTTS audio
├── frontend/
│   ├── app.py                # Streamlit dashboard (New Scan, Voice Assistant, Scan History)
│   └── assistant_ui.py       # Voice Assistant page, Web Speech widget & briefing card
├── training/
│   ├── download_dataset.py   # Roboflow BCCD dataset downloader
│   └── train_yolo.py         # YOLOv11 training and ONNX export script
├── start_servers.bat         # Windows launcher for Backend (8001) & Frontend (8501)
├── deploy.sh                 # Ubuntu EC2 deployment setup script
├── requirements.txt          # Python dependencies
└── yolo11n.pt                # Base YOLOv11 nano weights
```

## Setup and Running Locally

1. **Create a Virtual Environment & Install Dependencies**
   ```bash
   python -m venv venv
   # Windows (PowerShell/CMD):
   venv\Scripts\activate
   # Linux/macOS:
   source venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Database Setup (Optional MongoDB)**
   - If MongoDB is running locally on port `27017` (or configured via the `MONGO_URI` environment variable), reports are stored in the `hematology_db.scan_reports` collection.
   - If MongoDB is not running, the backend automatically saves and loads reports from `backend/data/reports.json`.

3. **Train Custom YOLOv11 Weights (Optional)**
   If you want to train your own YOLOv11 model on the BCCD dataset instead of relying on the OpenCV fallback:
   ```bash
   cd training
   # Linux/macOS:
   export ROBOFLOW_API_KEY="your_api_key_here"
   # Windows (PowerShell):
   # $env:ROBOFLOW_API_KEY="your_api_key_here"

   python download_dataset.py
   python train_yolo.py
   ```

4. **Run the Application**

   **Quick Start (Windows):**
   Double-click or run `start_servers.bat` to launch both services in separate terminals:
   - FastAPI Backend: `http://localhost:8001`
   - Streamlit Frontend: `http://localhost:8501`

   **Manual Start (All Platforms):**
   - Terminal 1 (Backend API — port `8001` to match `API_URL` in `frontend/app.py`):
     ```bash
     uvicorn backend.main:app --host 0.0.0.0 --port 8001 --reload
     ```
   - Terminal 2 (Frontend Dashboard):
     ```bash
     streamlit run frontend/app.py --server.port 8501
     ```

   Open `http://localhost:8501` in your browser to use the analyzer and Voice Assistant.

5. **Optional: Enable Google Gemini in the Voice Assistant**
   - In the **Voice Assistant** page, open **Assistant Settings** and enter your Google Gemini API key to switch from the built-in rule-based hematology engine to Gemini (`gemini-2.5-flash` / `gemini-1.5-flash`).

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | API status and active storage backend |
| `GET` | `/health` | Health check and database connection status |
| `POST` | `/analyze` | Analyze blood slide image + optional lab inputs and save report |
| `GET` | `/reports` | Retrieve historical scan reports |
| `POST` | `/assistant/chat` | Query the hematology assistant with optional report context and Gemini key |
| `POST` | `/assistant/interpret` | Interpret a report against clinical reference ranges and generate audio script |

## AWS EC2 Deployment
See `deploy.sh` for setting up the environment on a fresh Ubuntu 22.04 LTS EC2 instance. (Note: update the uvicorn port in `deploy.sh` or `frontend/app.py` so both use the same backend port.)
