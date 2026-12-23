import sys
import os

# Ensure root directory is in sys.path
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

try:
    from backend.database import Database
    from backend.cell_detector import detect_and_count_cells
    from backend.assistant_engine import get_assistant_response, interpret_report, generate_audio_script
except ImportError:
    from database import Database
    from cell_detector import detect_and_count_cells
    from assistant_engine import get_assistant_response, interpret_report, generate_audio_script

import uvicorn
import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv
import base64
from typing import Optional, Dict, Any
from pydantic import BaseModel


# Lifespan context manager for modern FastAPI
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    await Database.connect()
    yield
    # Shutdown
    Database.close()


app = FastAPI(title="AI Hematology Analyzer API", lifespan=lifespan)

# Setup CORS for the Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Root endpoint verifying API is active and healthy."""
    return {
        "status": "online",
        "service": "AI Hematology Analyzer API",
        "version": "1.0.0",
        "docs_url": "/docs",
        "database": "MongoDB" if Database.mongo_available else "Local Persistent JSON Storage"
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "database_connected": Database.mongo_available,
        "storage": "MongoDB" if Database.mongo_available else "Local JSON Fallback"
    }


# Load YOLO Model (Fallback to basic yolo11n.pt if custom trained one isn't found)
TRAINED_WEIGHTS_PATH = os.path.join(
    os.path.dirname(__file__), "..", "training", "runs", "detect", "yolov11_bccd", "weights", "best.pt"
)

has_custom_weights = False
try:
    if os.path.exists(TRAINED_WEIGHTS_PATH):
        print(f"Loading trained weights from: {TRAINED_WEIGHTS_PATH}")
        model = YOLO(TRAINED_WEIGHTS_PATH)
        has_custom_weights = True
    else:
        print("Trained blood cell weights not found. Loading base yolo11n.pt with CV cell detector fallback.")
        model = YOLO('yolo11n.pt')
except Exception as e:
    print(f"Error loading model: {e}")
    model = None


@app.post("/analyze")
async def analyze_blood_slide(
    file: UploadFile = File(...),
    patient_name: Optional[str] = Form(None),
    blood_group: Optional[str] = Form(None),
    pt: Optional[str] = Form(None),
    bt: Optional[str] = Form(None),
    ct: Optional[str] = Form(None),
    hiv: Optional[str] = Form(None),
    hbsag: Optional[str] = Form(None),
    rbs: Optional[str] = Form(None),
    crp: Optional[str] = Form(None),
    ferritin: Optional[str] = Form(None),
    hba1c: Optional[str] = Form(None),
    esr: Optional[str] = Form(None),
):
    # 1. Read the image file correctly
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file or format.")

    class_counts = {}
    annotated_image = None

    # 2. Run Inference with YOLO if custom trained BCCD weights are available
    if model is not None and has_custom_weights:
        try:
            results = model(image)[0]
            detections = sv.Detections.from_ultralytics(results)
            box_annotator = sv.BoxAnnotator()
            label_annotator = sv.LabelAnnotator()

            labels = [
                f"{model.names[class_id]} {confidence:.2f}"
                for class_id, confidence in zip(detections.class_id, detections.confidence)
            ]

            annotated_image = box_annotator.annotate(scene=image.copy(), detections=detections)
            annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections, labels=labels)

            for class_id in detections.class_id:
                class_name = model.names[class_id]
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
        except Exception as yolo_err:
            print(f"YOLO inference fallback: {yolo_err}")

    # 3. If no custom weights or YOLO found 0 blood cells, run our Computer Vision Hematology Cell Detector
    if not class_counts or not any(k in class_counts for k in ["RBC", "WBC", "Platelets"]):
        annotated_image, class_counts = detect_and_count_cells(image)

    # 4. Diagnostic Impression
    analysis = "Normal"
    rbc_c = class_counts.get("RBC", 0)
    wbc_c = class_counts.get("WBC", 0)

    if rbc_c < 10:
        analysis = "Possible Anemia (Low RBC Count Detected)"
    elif wbc_c > 5:
        analysis = "Possible Infection (High WBC Detected)"

    # 5. Encode annotated image back to base64
    if annotated_image is not None:
        _, buffer = cv2.imencode('.jpg', annotated_image)
        b64_image = base64.b64encode(buffer).decode('utf-8')
    else:
        b64_image = None

    # Construct the full lab data object
    lab_data = {
        "pt": pt, "bt": bt, "ct": ct,
        "hiv": hiv, "hbsag": hbsag,
        "rbs": rbs, "crp": crp, "ferritin": ferritin,
        "hba1c": hba1c, "esr": esr
    }

    report = {
        "filename": file.filename,
        "patient_name": patient_name or "Unnamed Patient",
        "blood_group": blood_group or "Unknown",
        "counts": class_counts,
        "lab_results": lab_data,
        "analysis": analysis,
        "annotated_image_base64": b64_image
    }

    # 6. Save to Database (MongoDB or local persistent JSON storage)
    try:
        report_id = await Database.save_report({
            "filename": file.filename,
            "patient_name": patient_name or "Unnamed Patient",
            "blood_group": blood_group or "Unknown",
            "counts": class_counts,
            "lab_results": lab_data,
            "analysis": analysis
        })
        if report_id:
            report["id"] = report_id
    except Exception as e:
        print(f"Database save error: {e}")

    return report


@app.get("/reports")
async def get_reports():
    """Returns historical scan reports from MongoDB or local storage."""
    try:
        return await Database.get_all_reports()
    except Exception as e:
        print(f"Error getting reports: {e}")
        return []


class ChatRequest(BaseModel):
    query: str
    report: Optional[Dict[str, Any]] = None
    gemini_api_key: Optional[str] = None


@app.post("/assistant/chat")
async def assistant_chat(request: ChatRequest):
    """Voice assistant chat endpoint with hematology reasoning and audio synthesis."""
    try:
        response = get_assistant_response(
            query=request.query,
            report=request.report,
            gemini_api_key=request.gemini_api_key
        )
        return response
    except Exception as e:
        print(f"Assistant endpoint error: {e}")
        raise HTTPException(status_code=500, detail=f"Assistant processing error: {str(e)}")


class InterpretRequest(BaseModel):
    report: Dict[str, Any]


@app.post("/assistant/interpret")
async def assistant_interpret(request: InterpretRequest):
    """Interprets a report against medical reference ranges and returns summary audio script."""
    try:
        info = interpret_report(request.report)
        script = generate_audio_script(info)
        return {"interpretation": info, "audio_script": script}
    except Exception as e:
        print(f"Interpret endpoint error: {e}")
        raise HTTPException(status_code=500, detail=f"Interpretation error: {str(e)}")


if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8001, reload=True)
