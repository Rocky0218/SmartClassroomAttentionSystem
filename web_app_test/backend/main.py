import os
from datetime import datetime
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import pandas as pd

# Try loading reportlab for PDF generation
try:
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

# Try loading CNN model
try:
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress tensorflow warnings
    from tensorflow.keras.models import load_model
    import numpy as np
    import cv2
    CNN_MODEL_PATH = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "SmartClassroomAttentionSystem", "models", "attention_model.h5"
    )
    if os.path.exists(CNN_MODEL_PATH):
        cnn_model = load_model(CNN_MODEL_PATH)
        HAS_CNN = True
        print(f"[INFO] Backend loaded CNN model successfully: {CNN_MODEL_PATH}")
    else:
        HAS_CNN = False
        print("[INFO] CNN model file not found. Running in heuristic/MediaPipe-only backup mode.")
except Exception as e:
    HAS_CNN = False
    print(f"[INFO] CNN model could not be loaded: {e}. Running in heuristic/MediaPipe-only backup mode.")

app = FastAPI(title="AURA - Attention Monitoring API", version="1.0.0")

# Enable CORS for frontend compatibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-Memory DB
current_session = {}
logged_events = []
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
LOGS_CSV_PATH = os.path.join(RESULTS_DIR, "session_logs.csv")

# Models
class SessionStart(BaseModel):
    mode: str
    start_time: str

class SessionEnd(BaseModel):
    logs_count: int
    end_time: str

class LogEvent(BaseModel):
    timestamp: str
    faceId: str
    status: str
    confidence: float
    ear: float
    mar: float
    yaw: float

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "has_cnn": HAS_CNN,
        "has_reportlab": HAS_REPORTLAB,
        "timestamp": datetime.now().isoformat()
    }

@app.post("/api/session/start")
def start_session(data: SessionStart):
    global logged_events
    logged_events = []
    current_session["mode"] = data.mode
    current_session["start_time"] = data.start_time
    current_session["active"] = True
    
    # Initialize CSV
    df = pd.DataFrame(columns=["Timestamp", "FaceID", "Status", "Confidence", "EAR", "MAR", "Yaw"])
    df.to_csv(LOGS_CSV_PATH, index=False)
    
    return {"message": "Session registered successfully", "session": current_session}

@app.post("/api/session/log")
def log_event(data: LogEvent):
    if not current_session.get("active", False):
        current_session["active"] = True
        current_session["start_time"] = datetime.now().isoformat()
        current_session["mode"] = "unknown"

    logged_events.append(data.dict())
    
    # Append to CSV
    new_row = pd.DataFrame([{
        "Timestamp": data.timestamp,
        "FaceID": data.faceId,
        "Status": data.status,
        "Confidence": data.confidence,
        "EAR": data.ear,
        "MAR": data.mar,
        "Yaw": data.yaw
    }])
    new_row.to_csv(LOGS_CSV_PATH, mode="a", header=False, index=False)
    
    return {"status": "success"}

@app.post("/api/session/end")
def end_session(data: SessionEnd):
    current_session["active"] = False
    current_session["end_time"] = data.end_time
    return {"message": "Session closed and saved", "total_records": len(logged_events)}

@app.get("/api/report/generate")
def generate_report():
    if not logged_events:
        raise HTTPException(status_code=400, detail="No session logs available. Start and run a session first.")
    
    pdf_path = os.path.join(RESULTS_DIR, "aura_attention_report.pdf")
    
    # Calculate stats
    total = len(logged_events)
    attentive = len([e for e in logged_events if e["status"] == "attentive"])
    distracted = len([e for e in logged_events if e["status"] == "distracted"])
    sleepy = len([e for e in logged_events if e["status"] == "sleepy"])
    
    att_pct = (attentive / total * 100) if total > 0 else 100
    dist_pct = (distracted / total * 100) if total > 0 else 0
    slp_pct = (sleepy / total * 100) if total > 0 else 0

    if HAS_REPORTLAB:
        # Build beautiful PDF
        doc = SimpleDocTemplate(pdf_path, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
        story = []
        styles = getSampleStyleSheet()
        
        # Colors
        PRIMARY = colors.HexColor("#0B0C10")
        CYAN = colors.HexColor("#00F2FE")
        LIGHT_GREY = colors.HexColor("#F3F4F6")
        GREEN = colors.HexColor("#00FF87")
        RED = colors.HexColor("#FF3366")
        ORANGE = colors.HexColor("#FFB300")
        
        title_style = ParagraphStyle(
            'TitleStyle',
            parent=styles['Heading1'],
            fontName='Helvetica-Bold',
            fontSize=24,
            textColor=PRIMARY,
            spaceAfter=15
        )
        
        body_style = ParagraphStyle(
            'BodyStyle',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=10,
            textColor=colors.HexColor("#333333"),
            spaceAfter=10
        )
        
        # Header Box
        header_data = [[
            Paragraph("AURA ENGAGEMENT & ATTENTION ANALYTICS", ParagraphStyle('HText', parent=title_style, textColor=colors.white, fontSize=16)),
            Paragraph(f"Date: {datetime.now().strftime('%Y-%m-%d')}<br/>Mode: {current_session.get('mode', 'Webcam').upper()}", ParagraphStyle('RText', parent=body_style, textColor=colors.white, alignment=2))
        ]]
        header_table = Table(header_data, colWidths=[380, 160])
        header_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), PRIMARY),
            ('PADDING', (0,0), (-1,-1), 15),
            ('ALIGN', (1,0), (1,0), 'RIGHT'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('BOTTOMPADDING', (0,0), (-1,-1), 15),
        ]))
        story.append(header_table)
        story.append(Spacer(1, 20))
        
        # Summary Grid
        summary_data = [
            [
                Paragraph("<b>ATTENTIVE RATE</b>", body_style),
                Paragraph("<b>DISTRACTED RATE</b>", body_style),
                Paragraph("<b>SLEEPINESS RATE</b>", body_style)
            ],
            [
                Paragraph(f"<font size=16 color='{GREEN.hexval()}'><b>{att_pct:.1f}%</b></font>", body_style),
                Paragraph(f"<font size=16 color='{RED.hexval()}'><b>{dist_pct:.1f}%</b></font>", body_style),
                Paragraph(f"<font size=16 color='{ORANGE.hexval()}'><b>{slp_pct:.1f}%</b></font>", body_style)
            ]
        ]
        summary_table = Table(summary_data, colWidths=[180, 180, 180])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), LIGHT_GREY),
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('PADDING', (0,0), (-1,-1), 12),
            ('LINEBELOW', (0,0), (-1,0), 1, colors.HexColor("#DDDDDD")),
        ]))
        story.append(summary_table)
        story.append(Spacer(1, 25))
        
        # Table list
        story.append(Paragraph("<b>SESSION EVENT LOGS (REPRESENTATIVE SAMPLES)</b>", ParagraphStyle('Sub', parent=styles['Heading2'], fontSize=12, spaceAfter=8)))
        
        table_headers = [["Timestamp", "Face Profile ID", "Status", "EAR", "MAR", "Yaw"]]
        table_rows = []
        # Sample logs for printing
        for e in logged_events[-20:]:  # Print last 20 samples
            table_rows.append([
                e["timestamp"],
                e["faceId"],
                e["status"].upper(),
                f"{e['ear']:.2f}",
                f"{e['mar']:.2f}",
                f"{int(e['yaw'])}°"
            ])
            
        logs_table = Table(table_headers + table_rows, colWidths=[80, 100, 100, 80, 80, 100])
        logs_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), PRIMARY),
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('PADDING', (0,0), (-1,-1), 8),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, LIGHT_GREY]),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#E5E7EB")),
        ]))
        story.append(logs_table)
        
        doc.build(story)
        return FileResponse(pdf_path, media_type="application/pdf", filename=f"aura_session_report_{int(datetime.now().timestamp())}.pdf")
    else:
        # Fallback to CSV if reportlab is not available
        csv_path = os.path.join(RESULTS_DIR, "aura_session_report.csv")
        df = pd.DataFrame(logged_events)
        df.to_csv(csv_path, index=False)
        return FileResponse(csv_path, media_type="text/csv", filename="aura_session_report.csv")

# Serve frontend static assets from parent directory
frontend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
