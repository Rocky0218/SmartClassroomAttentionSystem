# Prompt: Build a Premium Web-Based Attention Detection and Meeting Analytics System

Use the following detailed prompt in any AI coding assistant (like Cursor, ChatGPT, Claude, or Copilot) to build the complete, production-grade, premium web application with client-side detection and Zoom/Google Meet screen-share tracking.

---

```markdown
# Instructions for AI Coding Assistant: Build the Attention Monitoring Web App

You are an expert full-stack developer and UI/UX designer. Your task is to build a premium, high-fidelity **AI-Powered Attention Detection and Meeting Analytics Web Application**. 

This system translates an offline Python-based attention monitoring system (using MediaPipe Face Mesh for EAR, MAR, Head Yaw, and a secondary CNN model) into a modern, shareable, client-side web application with a separate Python backend.

---

## 1. Core Architecture & Shareability

### Front-End (Client-Side Detection)
- **Framework**: Single Page Application (Vite + React OR Vanilla HTML5/JS/CSS). Ensure all assets (styles, icons, scripts) compile into a portable bundle that can be hosted on static platforms like GitHub Pages, Vercel, or Netlify.
- **Client-Side Inference**: All MediaPipe processing (Face Landmarker, blendshapes) must run *in the browser* using WebAssembly (WASM) via `@mediapipe/tasks-vision` or CDN links. This allows the application to work out of the box when the link is shared, without requiring a server to stream video.
- **Standalone Mode**: If the backend is offline or disconnected, the frontend must fall back gracefully to a fully functional client-only mode. In this mode, session reports are compiled locally and downloaded directly from the browser as CSV/PDF files, with session history stored in `LocalStorage`.
- **Integrated Mode**: If a backend API is available (configured via an environment variable or settings panel), session data must be synchronized, and the backend will generate advanced reports.

### Back-End (Python FastAPI Server)
- **Framework**: FastAPI (running on port `8000` or a deployed URL).
- **Core Responsibilities**:
  1. Receive frame crops via `/api/predict` for secondary CNN-based verification (using the trained `attention_model.h5` model).
  2. Handle session lifecycle endpoints: `/api/session/start`, `/api/session/log`, `/api/session/end`.
  3. Generate and return professional reports (PDF, CSV, Excel) using `reportlab` and `pandas`.

---

## 2. Advanced Features

### Feature A: Webcam Monitoring Mode (Individual)
- Captures the local user's camera feed using `navigator.mediaDevices.getUserMedia`.
- Overlays a Canvas to draw:
  - Face bounding box.
  - Active landmark points (eyes, mouth, nose, chin).
  - A real-time floating status label: `Attentive` (Green), `Distracted` (Red), `Sleepy` (Orange/Yellow).

### Feature B: Meeting Monitoring Mode (Zoom / Google Meet)
- Captures a shared window or browser tab using the Screen Capture API:
  ```javascript
  const stream = await navigator.mediaDevices.getDisplayMedia({ video: true });
  ```
- The user can select their Zoom client window, a Google Meet browser tab, or their entire screen.
- **Multi-Face Parsing**: 
  - The MediaPipe Face Landmarker must detect up to **10 faces** simultaneously in the screen-captured stream.
  - Track each detected face with a unique ID (based on spatial coordinates and bounding box overlap tracking over frames).
  - Compute EAR, MAR, and Yaw for *each* participant visible in the meeting stream grid.
  - Display a grid dashboard showing:
    - Overall meeting attentiveness score.
    - List of active participants and their individual attention states.
    - Alerts when a participant is sleepy or distracted.

### Feature C: Advanced Report Generator
- **Visual Charts**: Interactive line charts showing attention score over time, donut charts showing attention category distribution, and engagement heatmaps.
- **Download Formats**:
  - **CSV**: Standard logs containing Timestamp, Face ID, Status, EAR, MAR, Yaw.
  - **PDF**: A beautiful, branded classroom/meeting report with session metadata, average attention scores, a list of disengaged intervals, and summary graphs.

---

## 3. Math & Detection Logic (JavaScript Implementation)

Implement the exact logic from the Python attention detector in JavaScript:

### Landmarks Indices
- **Left Eye Verticals**: `[(385, 380), (387, 373), (386, 374)]`, **Horizontal**: `(362, 263)`
- **Right Eye Verticals**: `[(160, 144), (158, 153), (159, 145)]`, **Horizontal**: `(33, 133)`
- **Mouth Verticals**: `[(13, 14), (81, 178), (311, 402)]`, **Horizontal**: `(61, 291)`
- **SolvePnP (Head Yaw) Landmarks**: Nose Tip (`1`), Chin (`152`), Left Eye Corner (`263`), Right Eye Corner (`33`), Left Mouth Corner (`291`), Right Mouth Corner (`61`).

### Calculations & Thresholds
1. **Eye Aspect Ratio (EAR)**:
   $$\text{EAR} = \frac{\sum_{i=1}^{3} \text{dist}(V_{i, \text{top}}, V_{i, \text{bottom}})}{3 \times \text{dist}(H_{\text{left}}, H_{\text{right}})}$$
   - Threshold: `EAR < 0.20` or blendshape `eyeBlink > 0.4` indicates **Sleepy** (eyes closing).
2. **Mouth Aspect Ratio (MAR)**:
   $$\text{MAR} = \frac{\sum_{i=1}^{3} \text{dist}(M_{i, \text{top}}, M_{i, \text{bottom}})}{3 \times \text{dist}(M_{\text{left}}, M_{\text{right}})}$$
   - Threshold: `MAR > 0.55` or blendshape `jawOpen > 0.35` indicates **Sleepy** (yawning).
3. **Head Yaw (Looking Away)**:
   - Approximate Yaw using the horizontal symmetry of nose and outer eye corners:
     $$\text{Yaw Ratio} = \frac{\text{dist}(\text{Nose}, \text{LeftEyeCorner})}{\text{dist}(\text{Nose}, \text{RightEyeCorner})}$$
     Alternatively, implement a lightweight P3P solver in JS or use OpenCV.js (`cv.solvePnP`) with a 3D face model template.
   - Threshold: Yaw Angle `> 22°` (or Yaw Ratio `< 0.6` / `> 1.6`) indicates **Distracted**.

### Priority Order & Smoothing
- **Priority**: Sleepy > Distracted > Attentive.
- **Temporal Smoothing**: Maintain a rolling queue of the last `7` frames per tracked face. Use a majority vote to output the final smoothed state to prevent label flickering.

---

## 4. UI/UX Design System (Aesthetic Requirements)

The application must look like a premium, state-of-the-art SaaS dashboard. Avoid basic styling. Use the following design tokens:

### Color Palette
- **Background**: Sleek dark slate `#0B0C10` (primary) and `#1F2833` (cards).
- **Accents**: Neon Cyan `#66FCF1`, Soft Violet `#8A2BE2`, Electric Blue `#45B6FE`.
- **States**: Attentive 🟢 (`#00E676`), Sleepy 🟡 (`#FFD600` or `#FF9100`), Distracted 🔴 (`#FF1744`).

### Styling Effects
- **Glassmorphism**: Use semi-transparent backgrounds with backdrop blur and thin glowing borders:
  ```css
  background: rgba(31, 40, 51, 0.45);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border: 1px solid rgba(102, 252, 241, 0.15);
  box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
  ```
- **Modern Typography**: Import Google Fonts (`Inter` for body, `Outfit` or `Rajdhani` for headers).
- **Responsive Layout**:
  - **Sidebar**: Toggle modes (Webcam vs. Screen Share), adjust thresholds (sliders), input backend URL, and view status.
  - **Main Area**: Grid layout featuring:
    1. **Live Camera Feed**: Standard viewport with rounded corners, a subtle neon border glow, and canvas overlays.
    2. **Real-Time Indicators Panel**: Live meters (glowing radial progress bars) for EAR, MAR, and Yaw.
    3. **Analytics Widget**: A scrolling line chart (Attention score %) and a live donut chart.
    4. **Session Log History Table**: Sleek table with row-hover transitions and status badges.

---

## 5. Development Steps Checklist

### Step 1: Frontend Setup
1. Scaffold project structure. Create `index.html`, `style.css`, and `app.js`.
2. Include CDN links for:
   - MediaPipe Face Mesh: `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.8/wasm`
   - Charting: Chart.js or ApexCharts.
   - Icons: Lucide Icons or FontAwesome.
3. Configure the CSS variables, layout grid, and glassmorphic classes.

### Step 2: MediaPipe & Webcam Integration
1. Request camera access and pipe stream to a hidden `<video>` element.
2. Initialize MediaPipe FaceLandmarker with options (`numFaces: 10`, `outputFaceBlendshapes: true`).
3. Create an active render loop (`requestAnimationFrame`) that draws the video frame and landmarks to an overlay canvas.
4. Add state-smoothing logic.

### Step 3: Screen Share & Meeting Analytics
1. Implement the screen capture flow.
2. When screen sharing is active, feed the shared stream to the landmarker instead of the webcam.
3. Implement a spatial-tracking array to keep track of multiple coordinates over frames so attention statistics are associated with the correct face grids.

### Step 4: Backend API & Report Generation
1. Write a FastAPI app in Python containing session log models.
2. Create endpoints to start, log, and end sessions.
3. Implement the PDF generator using `reportlab.platypus` with structured tables, custom header banners, and aggregated attention graphs.

### Step 5: Standalone Sync & Verification
1. Ensure the UI includes an "Export Report" button that creates a client-side CSV or compiles PDF summaries directly if no backend is present.
2. Validate webcam and meeting canvas resize responsiveness, ensuring bounding boxes scale accurately with different resolutions.

---

Please build the application files based on these detailed instructions. Start by implementing the CSS theme and layout, then move to MediaPipe and video processing.
```
