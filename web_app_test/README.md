# AURA - Intelligent Attention & Meeting Analytics Web Application

Aura is a futuristic, browser-based attention tracking dashboard converted from the offline Python Smart Classroom Attention System. 

It executes AI face mesh tracking **directly in the client's browser** via WebAssembly (WASM), making it extremely easy to host as a static link and share with others. 

---

## 🌟 Key Features

1. **Client-Side Face Mesh**: Runs MediaPipe Face Landmarker on client CPU/GPU. Zero video data is sent to external servers, preserving privacy and eliminating lag.
2. **Webcam Mode**: Monitors the local user's camera feed for single-person engagement.
3. **Screen Share / Meeting Mode**: Uses the Screen Capture API (`getDisplayMedia`) to ingest Zoom or Google Meet windows. Processes up to **10 faces in a grid simultaneously**, tracking engagement scores independently for each participant.
4. **Futuristic Glassmorphic Dashboard**: A neon-accented, responsive UI displaying live biometric dials (EAR, MAR, Head Yaw), real-time rolling charts, and historical logs.
5. **Standalone Mode (Shareable)**: Run it fully offline or client-only. Generates CSV logs and compiles PDF report print views directly in the browser.
6. **Backend Server Integration**: Syncs session event data with a python FastAPI backend and downloads professional branded PDF reports.

---

## 🚀 How to Run the Application (Unified Server)

Modern web browsers block JavaScript files using ES Modules (like `app.js`) when you double-click `index.html` directly from your file explorer due to **CORS Security Policies** (Cross-Origin Resource Sharing). Doing so will cause the interface to remain stuck on *"Initializing MediaPipe FaceMesh..."* and prevent buttons from responding.

To run the application correctly, follow these simple unified steps:

### Step 1: Install Dependencies
Open your terminal (CMD or PowerShell), navigate to the `backend` folder, and run:
```bash
cd d:\Projects\web_app_test\backend
pip install -r requirements.txt
```

### Step 2: Start the Server
Run the FastAPI backend server (which is pre-configured to host the frontend user interface alongside the API routes):
```bash
python main.py
```

### Step 3: Open the Dashboard in your Browser
Open your web browser and navigate to:
👉 **[http://localhost:8000](http://localhost:8000)**

*Running the application from this URL bypasses browser CORS locks completely, enables full feature sets, and automatically integrates the frontend with the backend!*

---

### 3. Connect Frontend & Backend

1. In the sidebar of the Aura web dashboard, look at the **Backend API** widget.
2. Ensure the URL is set to `http://localhost:8000` (or your custom server link).
3. Click the **Connect** button. The status dot will turn **Green (Connected)**.
4. If the server is offline, the status widget will fall back to **Standalone (Local Cache)**, allowing you to use local exports.

---

## 📂 Code Layout

* `index.html` — Responsive dashboard structure.
* `style.css` — Custom glassmorphism variables, panels, grids, and keyframe animations.
* `app.js` — Core controller loading MediaPipe WASM and managing multi-face coordinates.
* `web_app_prompt.md` — The original technical design prompt used to generate this project.
* `backend/main.py` — Python FastAPI app managing logs and compiling reports.
