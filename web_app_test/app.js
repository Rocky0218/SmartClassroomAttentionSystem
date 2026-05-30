/* ==========================================
   AURA JS Application Controller
   ========================================== */

import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.8/vision_bundle.mjs";

// ===== APPLICATION STATE =====
let faceLandmarker = null;
let videoStream = null;
let animationFrameId = null;
let isSessionActive = false;
let sessionStartTime = null;
let currentMode = "webcam"; // "webcam" or "meeting"
let useCNN = false;
let backendUrl = "http://localhost:8000";
let isBackendConnected = false;

// Temporal Smoothing & Threshold Config
let config = {
  earThreshold: 0.20,
  marThreshold: 0.55,
  yawThreshold: 22,
  smoothingWindow: 7
};

// Tracking Data
let sessionLogs = [];
let trackedFaces = {}; // ID -> { labelHistory, activeFrames, faceId, lastX, lastY, attentiveCount, distractedCount, sleepyCount }
let globalStats = { attentive: 0, distracted: 0, sleepy: 0 };
let faceIdCounter = 1;

// Chart Instances
let timelineChart = null;
let pieChart = null;

// ===== DOM ELEMENTS =====
const btnStartSession = document.getElementById("btn-start-session");
const btnStopSession = document.getElementById("btn-stop-session");
const btnDashboard = document.getElementById("btn-dashboard");
const btnMeetingMode = document.getElementById("btn-meeting-mode");
const btnSettings = document.getElementById("btn-settings");
const dashboardView = document.getElementById("dashboard-view");
const settingsView = document.getElementById("settings-view");
const pageTitle = document.getElementById("page-title");
const pageSubtitle = document.getElementById("page-subtitle");
const modeBadge = document.getElementById("mode-badge");
const faceCountBadge = document.getElementById("face-count-badge");
const loadingOverlay = document.getElementById("loading-overlay");
const screenShareOverlay = document.getElementById("screen-share-overlay");
const meetingGridCard = document.getElementById("meeting-grid-card");

const videoElement = document.getElementById("webcam-video");
const canvasElement = document.getElementById("overlay-canvas");
const canvasCtx = canvasElement.getContext("2d");

// Biometric display values
const valEar = document.getElementById("val-ear");
const valMar = document.getElementById("val-mar");
const valYaw = document.getElementById("val-yaw");
const fillEar = document.getElementById("fill-ear");
const fillMar = document.getElementById("fill-mar");
const fillYaw = document.getElementById("fill-yaw");
const valStatus = document.getElementById("val-status");
const valStatusDesc = document.getElementById("val-status-desc");
const stateGlowContainer = document.getElementById("state-glow-container");

// Configurations
const inputApiUrl = document.getElementById("api-url-input");
const btnConnect = document.getElementById("btn-connect");
const apiStatusDot = document.getElementById("api-status-dot");
const apiStatusText = document.getElementById("api-status-text");

const chkUseCNN = document.getElementById("chk-use-cnn");
const sliderEar = document.getElementById("slider-ear");
const sliderMar = document.getElementById("slider-mar");
const sliderYaw = document.getElementById("slider-yaw");
const sliderSmoothing = document.getElementById("slider-smoothing");

const lblSliderEar = document.getElementById("lbl-slider-ear");
const lblSliderMar = document.getElementById("lbl-slider-mar");
const lblSliderYaw = document.getElementById("lbl-slider-yaw");
const lblSliderSmoothing = document.getElementById("lbl-slider-smoothing");

const btnSaveSettings = document.getElementById("btn-save-settings");
const btnExportCSV = document.getElementById("btn-export-csv");
const btnExportPDF = document.getElementById("btn-export-pdf");
const logTableBody = document.getElementById("session-log-body");
const meetingTableBody = document.getElementById("meeting-participants-body");
const meetingAttendance = document.getElementById("meeting-attendance");

// ===== INITIALIZE APP =====
async function initApp() {
  lucide.createIcons();
  initCharts();
  bindEvents();
  checkBackendHealth();
  
  // Pre-load MediaPipe
  try {
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.8/wasm"
    );
    
    const isLocal = window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1";
    const modelPath = isLocal ? "./models/face_landmarker.task" : "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

    faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: modelPath,
        delegate: "GPU"
      },
      runningMode: "VIDEO",
      numFaces: 10,
      outputFaceBlendshapes: true,
      minFaceDetectionConfidence: 0.5,
      minFacePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5
    });
    loadingOverlay.classList.add("hidden");
    showToast("MediaPipe FaceMesh Loaded!", "success");
  } catch (error) {
    console.error("MediaPipe failed to load", error);
    loadingOverlay.innerHTML = `<i data-lucide="alert-triangle" style="color:var(--state-distracted); width:48px; height:48px;"></i><p style="color:var(--state-distracted);">Failed to load neural assets. Check your connection.</p>`;
    lucide.createIcons();
    showToast("Error loading neural model assets.", "error");
  }
}

// ===== EVENT BINDINGS =====
function bindEvents() {
  // Navigation Tabs
  btnDashboard.addEventListener("click", () => switchView("dashboard", "webcam"));
  btnMeetingMode.addEventListener("click", () => switchView("dashboard", "meeting"));
  btnSettings.addEventListener("click", () => switchView("settings"));

  // Start & Stop Session
  btnStartSession.addEventListener("click", startSession);
  btnStopSession.addEventListener("click", stopSession);

  // Configuration Sliders Input Listeners
  sliderEar.addEventListener("input", (e) => lblSliderEar.textContent = e.target.value);
  sliderMar.addEventListener("input", (e) => lblSliderMar.textContent = e.target.value);
  sliderYaw.addEventListener("input", (e) => lblSliderYaw.textContent = e.target.value + "°");
  sliderSmoothing.addEventListener("input", (e) => lblSliderSmoothing.textContent = e.target.value);

  // Save Settings
  btnSaveSettings.addEventListener("click", saveSettings);

  // Connection Manager
  btnConnect.addEventListener("click", () => {
    backendUrl = inputApiUrl.value.trim();
    checkBackendHealth();
  });

  // Export Managers
  btnExportCSV.addEventListener("click", exportCSV);
  btnExportPDF.addEventListener("click", exportPDF);
}

// ===== UTILITIES =====
function showToast(message, type = "success") {
  const container = document.getElementById("toast-container");
  const toast = document.createElement("div");
  toast.className = `toast toast-${type}`;
  
  let icon = "check-circle";
  if (type === "warning") icon = "alert-circle";
  if (type === "error") icon = "alert-triangle";

  toast.innerHTML = `
    <i data-lucide="${icon}" class="toast-icon"></i>
    <span>${message}</span>
  `;
  container.appendChild(toast);
  lucide.createIcons({ attrs: { class: 'toast-icon' } });

  setTimeout(() => {
    toast.style.animation = "slide-in 0.3s cubic-bezier(0.16, 1, 0.3, 1) reverse forwards";
    setTimeout(() => toast.remove(), 300);
  }, 4000);
}

function switchView(view, mode = null) {
  // Reset tabs
  btnDashboard.classList.remove("active");
  btnMeetingMode.classList.remove("active");
  btnSettings.classList.remove("active");

  dashboardView.classList.remove("active");
  settingsView.classList.remove("active");

  if (view === "dashboard") {
    dashboardView.classList.add("active");
    if (mode === "webcam") {
      btnDashboard.classList.add("active");
      currentMode = "webcam";
      pageTitle.textContent = "Attention Dashboard";
      pageSubtitle.textContent = "Real-time webcam attention monitoring";
      modeBadge.textContent = "Webcam Mode";
      meetingGridCard.classList.add("hidden");
    } else {
      btnMeetingMode.classList.add("active");
      currentMode = "meeting";
      pageTitle.textContent = "Meeting Attention Analytics";
      pageSubtitle.textContent = "Monitoring Zoom / Meet Screen Share feed";
      modeBadge.textContent = "Screen Share Mode";
      meetingGridCard.classList.remove("hidden");
    }
  } else if (view === "settings") {
    btnSettings.classList.add("active");
    settingsView.classList.add("active");
    pageTitle.textContent = "System Configurations";
    pageSubtitle.textContent = "Fine-tune threshold limits and algorithm options";
  }
}

// ===== HEALTH CHECK =====
async function checkBackendHealth() {
  try {
    apiStatusDot.className = "status-indicator offline";
    apiStatusText.textContent = "Checking...";
    
    const response = await fetch(`${backendUrl}/health`, { method: 'GET' });
    if (response.ok) {
      isBackendConnected = true;
      apiStatusDot.className = "status-indicator online";
      apiStatusText.textContent = "Connected to Server";
      showToast("Backend Server connected successfully!", "success");
    } else {
      throw new Error();
    }
  } catch (error) {
    isBackendConnected = false;
    apiStatusDot.className = "status-indicator offline";
    apiStatusText.textContent = "Standalone (Local Cache)";
  }
}

// ===== SETTINGS MANAGEMENT =====
function saveSettings() {
  config.earThreshold = parseFloat(sliderEar.value);
  config.marThreshold = parseFloat(sliderMar.value);
  config.yawThreshold = parseInt(sliderYaw.value);
  config.smoothingWindow = parseInt(sliderSmoothing.value);
  useCNN = chkUseCNN.checked;

  showToast("Configurations saved successfully!", "success");
  switchView("dashboard", currentMode);
}

// ===== SESSION LIFE CYCLE =====
async function startSession() {
  if (!faceLandmarker) {
    showToast("Model not loaded yet. Please wait.", "warning");
    return;
  }

  try {
    if (currentMode === "webcam") {
      videoStream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, frameRate: 30 }
      });
      screenShareOverlay.classList.add("hidden");
    } else {
      videoStream = await navigator.mediaDevices.getDisplayMedia({
        video: { cursor: "always", displaySurface: "window" }
      });
      screenShareOverlay.classList.remove("hidden");
    }

    videoElement.srcObject = videoStream;
    videoElement.addEventListener("loadeddata", onVideoPlay);
    
    isSessionActive = true;
    sessionStartTime = new Date();
    sessionLogs = [];
    trackedFaces = {};
    globalStats = { attentive: 0, distracted: 0, sleepy: 0 };
    resetDashboardData();
    
    btnStartSession.classList.add("hidden");
    btnStopSession.classList.remove("hidden");
    showToast("Attention Session started!", "success");

    // Connect to server to notify start
    if (isBackendConnected) {
      fetch(`${backendUrl}/api/session/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: currentMode, start_time: sessionStartTime.toISOString() })
      }).catch(() => {});
    }

  } catch (error) {
    console.error("Failed to capture video feed", error);
    showToast("Capture access denied or not available.", "error");
  }
}

function stopSession() {
  isSessionActive = false;
  
  if (videoStream) {
    videoStream.getTracks().forEach(track => track.stop());
  }
  
  videoElement.srcObject = null;
  if (animationFrameId) {
    cancelAnimationFrame(animationFrameId);
  }
  
  btnStopSession.classList.add("hidden");
  btnStartSession.classList.remove("hidden");
  faceCountBadge.textContent = "Session Ended";
  
  showToast("Attention Session finalized.", "warning");

  // Sync session end to backend
  if (isBackendConnected) {
    fetch(`${backendUrl}/api/session/end`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ logs_count: sessionLogs.length, end_time: new Date().toISOString() })
    }).catch(() => {});
  }
}

function onVideoPlay() {
  canvasElement.width = videoElement.videoWidth;
  canvasElement.height = videoElement.videoHeight;
  renderLoop();
}

// ===== CORE PROCESSING LOOP =====
function renderLoop() {
  if (!isSessionActive) return;

  const timestamp = performance.now();
  let results = null;

  if (videoElement.currentTime !== -1) {
    results = faceLandmarker.detectForVideo(videoElement, timestamp);
  }

  // Clear overlay canvas
  canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);

  if (results && results.faceLandmarks && results.faceLandmarks.length > 0) {
    faceCountBadge.textContent = `${results.faceLandmarks.length} Face(s) Detected`;
    faceCountBadge.className = "badge badge-pulse";
    
    processDetections(results);
  } else {
    faceCountBadge.textContent = "No Face Detected";
    faceCountBadge.className = "badge";
    resetMeters();
  }

  animationFrameId = requestAnimationFrame(renderLoop);
}

// ===== GEOMETRIC calculations & tracking =====
function _dist(p1, p2) {
  return Math.sqrt(Math.pow(p1.x - p2.x, 2) + Math.pow(p1.y - p2.y, 2) + Math.pow(p1.z - p2.z, 2));
}

function computeEAR(lm, isLeft) {
  // Left eye vert indices: [(385, 380), (387, 373), (386, 374)], horiz: (362, 263)
  // Right eye vert indices: [(160, 144), (158, 153), (159, 145)], horiz: (33, 133)
  const vert = isLeft ? 
    [[385, 380], [387, 373], [386, 374]] : 
    [[160, 144], [158, 153], [159, 145]];
  const horiz = isLeft ? [362, 263] : [33, 133];

  let vertSum = 0;
  for (let pair of vert) {
    vertSum += _dist(lm[pair[0]], lm[pair[1]]);
  }
  const vertAvg = vertSum / 3;
  const horizDist = _dist(lm[horiz[0]], lm[horiz[1]]);
  return horizDist > 0 ? vertAvg / horizDist : 0.3;
}

function computeMAR(lm) {
  // Mouth vert indices: [(13, 14), (81, 178), (311, 402)], horiz: (61, 291)
  const vert = [[13, 14], [81, 178], [311, 402]];
  const horiz = [61, 291];

  let vertSum = 0;
  for (let pair of vert) {
    vertSum += _dist(lm[pair[0]], lm[pair[1]]);
  }
  const vertAvg = vertSum / 3;
  const horizDist = _dist(lm[horiz[0]], lm[horiz[1]]);
  return horizDist > 0 ? vertAvg / horizDist : 0.0;
}

// Geometric approximation of Yaw angle (horizontal symmetry of nose and outer eye corners)
function estimateYaw(lm) {
  const nose = lm[1];
  const leftEyeOuter = lm[263];
  const rightEyeOuter = lm[33];

  // Use 2D distances in image space (ignoring Z depth) to capture the horizontal squashing as head rotates
  const distLeft = Math.sqrt(Math.pow(nose.x - leftEyeOuter.x, 2) + Math.pow(nose.y - leftEyeOuter.y, 2));
  const distRight = Math.sqrt(Math.pow(nose.x - rightEyeOuter.x, 2) + Math.pow(nose.y - rightEyeOuter.y, 2));

  if (distRight === 0) return 0;
  const ratio = distLeft / distRight;
  
  // Logarithmic scaling: mapping squash ratio to rotation angle in degrees
  const angle = Math.abs(Math.log(ratio)) * 60;
  return Math.min(Math.round(angle), 90);
}

// ===== MULTI-FACE SPATIAL TRACKER =====
function processDetections(results) {
  const w = canvasElement.width;
  const h = canvasElement.height;
  const currentFrameFaces = [];

  // Parse bounding boxes & details
  results.faceLandmarks.forEach((lm, index) => {
    let minX = w, maxX = 0, minY = h, maxY = 0;
    lm.forEach(pt => {
      const px = pt.x * w;
      const py = pt.y * h;
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
    });

    const pad = 10;
    const boxX = Math.max(0, minX - pad);
    const boxY = Math.max(0, minY - pad);
    const boxW = Math.min(w - boxX, (maxX - minX) + pad * 2);
    const boxH = Math.min(h - boxY, (maxY - minY) + pad * 2);
    const centerX = boxX + boxW / 2;
    const centerY = boxY + boxH / 2;

    // Calculations
    const leftEar = computeEAR(lm, true);
    const rightEar = computeEAR(lm, false);
    const avgEar = (leftEar + rightEar) / 2;
    const mar = computeMAR(lm);
    const yaw = estimateYaw(lm);

    // Blendshapes from MediaPipe
    let blinkScore = 0;
    let jawScore = 0;
    if (results.faceBlendshapes && results.faceBlendshapes[index]) {
      const categories = results.faceBlendshapes[index].categories;
      const bl = categories.find(c => c.categoryName === "eyeBlinkLeft")?.score || 0;
      const br = categories.find(c => c.categoryName === "eyeBlinkRight")?.score || 0;
      blinkScore = (bl + br) / 2;
      jawScore = categories.find(c => c.categoryName === "jawOpen")?.score || 0;
    }

    // Determine state
    const eyesClosed = (avgEar < config.earThreshold) || (blinkScore > 0.4);
    const yawning = (mar > config.marThreshold) || (jawScore > 0.35);
    const lookingAway = yaw > config.yawThreshold;

    let rawStatus = "attentive";
    let confidence = 0.85;

    if (eyesClosed || yawning) {
      rawStatus = "sleepy";
      confidence = 0.90;
    } else if (lookingAway) {
      rawStatus = "distracted";
      confidence = 0.80;
    } else {
      rawStatus = "attentive";
      confidence = 0.95;
    }

    currentFrameFaces.push({
      centerX, centerY, boxX, boxY, boxW, boxH,
      metrics: { ear: avgEar, mar, yaw, blink: blinkScore, jaw: jawScore },
      rawStatus, confidence, landmarks: lm
    });
  });

  // Spatial alignment (Match current frame faces to tracked faces)
  const trackedKeys = Object.keys(trackedFaces);
  const matchedIndices = new Set();

  trackedKeys.forEach(key => {
    const tf = trackedFaces[key];
    tf.activeFrames = (tf.activeFrames || 0) + 1;

    let bestMatch = null;
    let bestDist = 120; // Maximum distance to consider a match

    currentFrameFaces.forEach((cf, idx) => {
      if (matchedIndices.has(idx)) return;
      const dist = Math.sqrt(Math.pow(tf.lastX - cf.centerX, 2) + Math.pow(tf.lastY - cf.centerY, 2));
      if (dist < bestDist) {
        bestDist = dist;
        bestMatch = cf;
      }
    });

    if (bestMatch) {
      // Update
      tf.lastX = bestMatch.centerX;
      tf.lastY = bestMatch.centerY;
      tf.boxX = bestMatch.boxX;
      tf.boxY = bestMatch.boxY;
      tf.boxW = bestMatch.boxW;
      tf.boxH = bestMatch.boxH;
      tf.metrics = bestMatch.metrics;
      tf.rawStatus = bestMatch.rawStatus;
      tf.confidence = bestMatch.confidence;
      tf.landmarks = bestMatch.landmarks;
      tf.labelHistory.push(bestMatch.rawStatus);
      if (tf.labelHistory.length > config.smoothingWindow) tf.labelHistory.shift();
      tf.missedFrames = 0;
      matchedIndices.add(currentFrameFaces.indexOf(bestMatch));
    } else {
      tf.missedFrames = (tf.missedFrames || 0) + 1;
    }
  });

  // Spawn new trackers for unmatched faces
  currentFrameFaces.forEach((cf, idx) => {
    if (matchedIndices.has(idx)) return;
    const newId = `Face #${faceIdCounter++}`;
    trackedFaces[newId] = {
      faceId: newId,
      lastX: cf.centerX,
      lastY: cf.centerY,
      boxX: cf.boxX,
      boxY: cf.boxY,
      boxW: cf.boxW,
      boxH: cf.boxH,
      metrics: cf.metrics,
      rawStatus: cf.rawStatus,
      confidence: cf.confidence,
      landmarks: cf.landmarks,
      labelHistory: [cf.rawStatus],
      missedFrames: 0,
      attentiveCount: 0,
      distractedCount: 0,
      sleepyCount: 0
    };
  });

  // Clean inactive trackers
  Object.keys(trackedFaces).forEach(key => {
    if (trackedFaces[key].missedFrames > 30) {
      delete trackedFaces[key];
    }
  });

  // Apply smoothing & aggregate data
  let mainFace = null;
  let activeMeetingFaces = [];

  Object.keys(trackedFaces).forEach(key => {
    const tf = trackedFaces[key];
    if (tf.missedFrames > 0) return; // Skip if temporarily missing in this frame

    // Vote smoothed state
    const voteMap = {};
    tf.labelHistory.forEach(lbl => voteMap[lbl] = (voteMap[lbl] || 0) + 1);
    let smoothedStatus = tf.rawStatus;
    let maxVotes = 0;
    Object.keys(voteMap).forEach(lbl => {
      if (voteMap[lbl] > maxVotes) {
        maxVotes = voteMap[lbl];
        smoothedStatus = lbl;
      }
    });

    tf.status = smoothedStatus;
    
    // Increment counts for statistics
    if (smoothedStatus === "attentive") tf.attentiveCount++;
    else if (smoothedStatus === "distracted") tf.distractedCount++;
    else if (smoothedStatus === "sleepy") tf.sleepyCount++;

    activeMeetingFaces.push(tf);

    // In webcam mode, the closest or first face is the focus
    if (!mainFace) {
      mainFace = tf;
    }
  });

  // Draw overlay graphics on Canvas
  drawGraphics(activeMeetingFaces);

  // Update DOM displays
  if (currentMode === "webcam" && mainFace) {
    updateMeters(mainFace.metrics, mainFace.status, mainFace.confidence);
    logEvent(mainFace.faceId, mainFace.status, mainFace.confidence, mainFace.metrics);
  } else if (currentMode === "meeting") {
    // Multi face tracking
    updateMeetingTable(activeMeetingFaces);
    if (activeMeetingFaces.length > 0) {
      // Calculate averages to update meters
      let sumEar = 0, sumMar = 0, sumYaw = 0;
      activeMeetingFaces.forEach(f => {
        sumEar += f.metrics.ear;
        sumMar += f.metrics.mar;
        sumYaw += f.metrics.yaw;
      });
      const avgMetrics = {
        ear: sumEar / activeMeetingFaces.length,
        mar: sumMar / activeMeetingFaces.length,
        yaw: sumYaw / activeMeetingFaces.length
      };
      
      // Meeting average status
      const attentiveCount = activeMeetingFaces.filter(f => f.status === "attentive").length;
      const sleepyCount = activeMeetingFaces.filter(f => f.status === "sleepy").length;
      let meetingStatus = "attentive";
      if (sleepyCount > activeMeetingFaces.length / 3) meetingStatus = "sleepy";
      else if (attentiveCount < activeMeetingFaces.length / 2) meetingStatus = "distracted";

      updateMeters(avgMetrics, meetingStatus, 0.85);
      
      // Log for random face
      if (Math.random() < 0.05) {
        const randomF = activeMeetingFaces[Math.floor(Math.random() * activeMeetingFaces.length)];
        logEvent(randomF.faceId, randomF.status, randomF.confidence, randomF.metrics);
      }
    }
  }

  // Update Charts statistics
  updateGlobalStats(activeMeetingFaces);
}

// ===== DRAW LANDMARKS & BOXES =====
function drawGraphics(faces) {
  faces.forEach(f => {
    // Get status color
    let color = "#00FF87"; // Green
    if (f.status === "distracted") color = "#FF3366"; // Red
    else if (f.status === "sleepy") color = "#FFB300"; // Orange

    // Bounding Box
    canvasCtx.strokeStyle = color;
    canvasCtx.lineWidth = 3;
    canvasCtx.strokeRect(f.boxX, f.boxY, f.boxW, f.boxH);

    // Top Label
    canvasCtx.fillStyle = color;
    canvasCtx.font = "bold 14px 'Space Grotesk', sans-serif";
    const label = `${f.faceId} [${f.status.toUpperCase()}]`;
    const labelWidth = canvasCtx.measureText(label).width;
    canvasCtx.fillRect(f.boxX, f.boxY - 26, labelWidth + 12, 26);
    
    canvasCtx.fillStyle = "#0B0C10";
    canvasCtx.fillText(label, f.boxX + 6, f.boxY - 8);

    // Draw facial landmark anchor dots (eyes, nose, mouth corners)
    canvasCtx.fillStyle = "rgba(0, 242, 254, 0.6)";
    const keyLandmarks = [1, 152, 33, 263, 61, 291];
    keyLandmarks.forEach(idx => {
      if (f.landmarks[idx]) {
        const pt = f.landmarks[idx];
        canvasCtx.beginPath();
        canvasCtx.arc(pt.x * canvasElement.width, pt.y * canvasElement.height, 3, 0, 2 * Math.PI);
        canvasCtx.fill();
      }
    });
  });
}

// ===== INTERACTIVE METERS UPDATE =====
function updateMeters(metrics, status, confidence) {
  valEar.textContent = metrics.ear.toFixed(2);
  fillEar.style.width = `${Math.min(metrics.ear * 200, 100)}%`;

  valMar.textContent = metrics.mar.toFixed(2);
  fillMar.style.width = `${Math.min(metrics.mar * 150, 100)}%`;

  valYaw.textContent = `${Math.round(metrics.yaw)}°`;
  fillYaw.style.width = `${Math.min((metrics.yaw / 45) * 100, 100)}%`;

  valStatus.textContent = status.toUpperCase();
  valStatus.className = `state-label status-${status}`;

  if (status === "attentive") {
    valStatusDesc.textContent = "Student is focused and facing forward";
    stateGlowContainer.className = "state-glow-box glow-attentive";
  } else if (status === "sleepy") {
    valStatusDesc.textContent = "Eyes closing or yawn detected! Low alertness.";
    stateGlowContainer.className = "state-glow-box glow-sleepy";
  } else if (status === "distracted") {
    valStatusDesc.textContent = "Looking away from display. Attention lost.";
    stateGlowContainer.className = "state-glow-box glow-distracted";
  }
}

function resetMeters() {
  valStatus.textContent = "STANDBY";
  valStatus.className = "state-label";
  valStatusDesc.textContent = isSessionActive ? "Scanning environment..." : "Press Start Session to begin";
  stateGlowContainer.className = "state-glow-box glass-inset";
}

function resetMetersData() {
  valEar.textContent = "0.00";
  fillEar.style.width = "0%";
  valMar.textContent = "0.00";
  fillMar.style.width = "0%";
  valYaw.textContent = "0°";
  fillYaw.style.width = "0%";
}

// ===== MULTI FACE MEETING GRID TABLE =====
function updateMeetingTable(faces) {
  meetingAttendance.textContent = `${faces.length} Active Participant(s)`;

  if (faces.length === 0) {
    meetingTableBody.innerHTML = `
      <tr class="placeholder-row">
        <td colspan="6">No participants detected in screen area.</td>
      </tr>
    `;
    return;
  }

  meetingTableBody.innerHTML = "";
  faces.forEach(f => {
    const totalFrames = f.attentiveCount + f.distractedCount + f.sleepyCount;
    const attentiveness = totalFrames > 0 ? (f.attentiveCount / totalFrames) * 100 : 100;
    
    const row = document.createElement("tr");
    row.innerHTML = `
      <td><strong>${f.faceId}</strong></td>
      <td><strong>${attentiveness.toFixed(0)}%</strong></td>
      <td>${(f.attentiveCount / 30).toFixed(0)}s</td>
      <td>${(f.distractedCount / 30).toFixed(0)}s</td>
      <td>${(f.sleepyCount / 30).toFixed(0)}s</td>
      <td><span class="log-badge ${f.status}">${f.status}</span></td>
    `;
    meetingTableBody.appendChild(row);
  });
}

// ===== SESSION EVENTS LOGGER =====
let lastLogTime = 0;
function logEvent(faceId, status, confidence, metrics) {
  const now = Date.now();
  // Throttle logs to max 1 log per second per face
  if (now - lastLogTime < 1000) return;
  lastLogTime = now;

  const timeStr = new Date().toLocaleTimeString();
  const logItem = {
    timestamp: timeStr,
    faceId,
    status,
    confidence,
    ear: metrics.ear.toFixed(2),
    mar: metrics.mar.toFixed(2),
    yaw: Math.round(metrics.yaw)
  };

  sessionLogs.push(logItem);
  if (sessionLogs.length > 50) sessionLogs.shift();

  // Draw to table
  const placeholder = logTableBody.querySelector(".placeholder-row");
  if (placeholder) placeholder.remove();

  const tr = document.createElement("tr");
  tr.innerHTML = `
    <td>${logItem.timestamp}</td>
    <td><strong>${logItem.faceId}</strong></td>
    <td><span class="log-badge ${logItem.status}">${logItem.status}</span></td>
    <td>${Math.round(logItem.confidence * 100)}%</td>
    <td>${logItem.ear}</td>
    <td>${logItem.mar}</td>
    <td>${logItem.yaw}°</td>
  `;
  
  logTableBody.insertBefore(tr, logTableBody.firstChild);
  
  if (logTableBody.children.length > 10) {
    logTableBody.lastChild.remove();
  }

  // Push to backend
  if (isBackendConnected) {
    fetch(`${backendUrl}/api/session/log`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(logItem)
    }).catch(() => {});
  }
}

function resetDashboardData() {
  logTableBody.innerHTML = `
    <tr class="placeholder-row">
      <td colspan="7">Scanning started. Activity records will stream here.</td>
    </tr>
  `;
  meetingTableBody.innerHTML = `
    <tr class="placeholder-row">
      <td colspan="6">Awaiting screen shared grid feed...</td>
    </tr>
  `;
  resetMetersData();
  resetMeters();
}

// ===== CHARTS & VISUAL PLOTTING =====
function initCharts() {
  // 1. Timeline Chart
  const timelineCtx = document.getElementById("attention-timeline-chart").getContext("2d");
  timelineChart = new Chart(timelineCtx, {
    type: "line",
    data: {
      labels: [],
      datasets: [{
        label: "Engagement Index (%)",
        data: [],
        borderColor: "#00F2FE",
        borderWidth: 3,
        tension: 0.4,
        fill: true,
        backgroundColor: "rgba(0, 242, 254, 0.05)",
        pointRadius: 0
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { display: false },
        y: {
          min: 0,
          max: 100,
          grid: { color: "rgba(255, 255, 255, 0.05)" },
          ticks: { color: "#9CA3AF" }
        }
      }
    }
  });

  // 2. Pie Allocation Chart
  const pieCtx = document.getElementById("attention-pie-chart").getContext("2d");
  pieChart = new Chart(pieCtx, {
    type: "doughnut",
    data: {
      labels: ["Attentive", "Distracted", "Sleepy"],
      datasets: [{
        data: [0, 0, 0],
        backgroundColor: ["#00FF87", "#FF3366", "#FFB300"],
        borderColor: "rgba(8, 9, 12, 0.8)",
        borderWidth: 2
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          position: "bottom",
          labels: { color: "#9CA3AF", font: { family: "Outfit" } }
        }
      },
      cutout: "75%"
    }
  });
}

function updateGlobalStats(activeFaces) {
  if (!isSessionActive) return;

  // Increment categories counters
  activeFaces.forEach(f => {
    globalStats[f.status]++;
  });

  // Calculate Engagement Percentage
  const total = globalStats.attentive + globalStats.distracted + globalStats.sleepy;
  let engagementScore = 100;
  if (total > 0) {
    engagementScore = (globalStats.attentive / total) * 100;
  }

  // Update Timeline Chart
  const label = new Date().toLocaleTimeString();
  timelineChart.data.labels.push(label);
  timelineChart.data.datasets[0].data.push(Math.round(engagementScore));

  if (timelineChart.data.labels.length > 30) {
    timelineChart.data.labels.shift();
    timelineChart.data.datasets[0].data.shift();
  }
  timelineChart.update("none");

  // Update Doughnut Allocation Chart
  pieChart.data.datasets[0].data = [
    globalStats.attentive,
    globalStats.distracted,
    globalStats.sleepy
  ];
  pieChart.update("none");
}

// ===== EXPORT EXCEL/CSV & PDF REPORTS =====
function exportCSV() {
  if (sessionLogs.length === 0) {
    showToast("No active session data to export.", "warning");
    return;
  }

  let csvContent = "data:text/csv;charset=utf-8,";
  csvContent += "Timestamp,Face ID,Status,Confidence,EAR,MAR,Yaw\n";
  
  sessionLogs.forEach(l => {
    csvContent += `"${l.timestamp}","${l.faceId}","${l.status}",${l.confidence},${l.ear},${l.mar},${l.yaw}\n`;
  });

  const encodedUri = encodeURI(csvContent);
  const link = document.createElement("a");
  link.setAttribute("href", encodedUri);
  link.setAttribute("download", `aura_attention_report_${Date.now()}.csv`);
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);

  showToast("CSV report downloaded successfully!", "success");
}

function exportPDF() {
  if (sessionLogs.length === 0) {
    showToast("No active session data to compile.", "warning");
    return;
  }

  if (isBackendConnected) {
    showToast("Compiling PDF report on server...", "info");
    // Trigger backend download
    window.open(`${backendUrl}/api/report/generate`, "_blank");
  } else {
    // Client side HTML/print compiling
    showToast("Generating local client print window...", "info");
    const printWindow = window.open("", "_blank");
    
    let logsHtml = "";
    sessionLogs.forEach(l => {
      logsHtml += `
        <tr>
          <td>${l.timestamp}</td>
          <td>${l.faceId}</td>
          <td>${l.status.toUpperCase()}</td>
          <td>${l.ear}</td>
          <td>${l.mar}</td>
          <td>${l.yaw}°</td>
        </tr>
      `;
    });

    const total = globalStats.attentive + globalStats.distracted + globalStats.sleepy;
    const attentivePercent = total > 0 ? ((globalStats.attentive / total) * 100).toFixed(0) : "100";
    const distractedPercent = total > 0 ? ((globalStats.distracted / total) * 100).toFixed(0) : "0";
    const sleepyPercent = total > 0 ? ((globalStats.sleepy / total) * 100).toFixed(0) : "0";

    printWindow.document.write(`
      <html>
      <head>
        <title>AURA Engagement Report Summary</title>
        <style>
          body { font-family: Arial, sans-serif; padding: 40px; color: #333; }
          h1 { color: #111827; border-bottom: 2px solid #00F2FE; padding-bottom: 10px; }
          .meta { margin-bottom: 30px; font-size: 14px; color: #666; }
          .summary-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; margin-bottom: 40px; }
          .stat-card { border: 1px solid #ddd; padding: 20px; border-radius: 8px; text-align: center; }
          .stat-val { font-size: 24px; font-weight: bold; margin-top: 8px; }
          table { width: 100%; border-collapse: collapse; margin-top: 20px; }
          th { background: #f3f4f6; padding: 12px; border: 1px solid #ddd; text-align: left; }
          td { padding: 12px; border: 1px solid #ddd; }
        </style>
      </head>
      <body>
        <h1>AURA Class/Meeting Attention Summary</h1>
        <div class="meta">
          <p><strong>Session Date:</strong> ${new Date().toLocaleDateString()}</p>
          <p><strong>Tracking Mode:</strong> ${currentMode.toUpperCase()}</p>
          <p><strong>Duration monitored:</strong> ${((Date.now() - sessionStartTime) / 60000).toFixed(1)} mins</p>
        </div>
        <div class="summary-grid">
          <div class="stat-card" style="border-left: 5px solid #00FF87;">
            <div>Attentive Ratio</div>
            <div class="stat-val" style="color: #00E676;">${attentivePercent}%</div>
          </div>
          <div class="stat-card" style="border-left: 5px solid #FF3366;">
            <div>Distracted Ratio</div>
            <div class="stat-val" style="color: #FF1744;">${distractedPercent}%</div>
          </div>
          <div class="stat-card" style="border-left: 5px solid #FFB300;">
            <div>Sleepy Ratio</div>
            <div class="stat-val" style="color: #FF9100;">${sleepyPercent}%</div>
          </div>
        </div>
        <h2>Monitored Session Logs (Last 50 Events)</h2>
        <table>
          <thead>
            <tr>
              <th>Timestamp</th>
              <th>Face Profile ID</th>
              <th>Detected Status</th>
              <th>EAR</th>
              <th>MAR</th>
              <th>Yaw angle</th>
            </tr>
          </thead>
          <tbody>
            ${logsHtml}
          </tbody>
        </table>
        <script>
          window.onload = function() { window.print(); }
        </script>
      </body>
      </html>
    `);
    printWindow.document.close();
  }
}

// Start
document.addEventListener("DOMContentLoaded", initApp);
