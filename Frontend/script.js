let video = document.getElementById("video");
let preview = document.getElementById("preview");
let overlay = document.getElementById("overlay");
let stream = null;
let frameCount = 0;
let timerInterval = null;
let timeLeft = 0;
let isAnalyzing = false;
let isRealtimeMonitoring = false;
let realtimeInterval = null;
let stressHistory = [];
let analysisInterval = null;
let facialScores = [];
let analysisDuration = 10; // 10 second analysis window

// API configuration
const API_BASE = "http://127.0.0.1:5001";

// WebSocket connection for real-time physiological data
let socket = null;
let realtimePhysioData = {
    hr: null,
    connected: false
};

// Initialize chart
const ctx = document.getElementById('stressChart').getContext('2d');
const stressChart = new Chart(ctx, {
    type: 'line',
    data: {
        labels: [],
        datasets: [{
            label: 'Stress Score',
            data: [],
            borderColor: 'rgb(255, 99, 132)',
            backgroundColor: 'rgba(255, 99, 132, 0.2)',
            tension: 0.1
        }]
    },
    options: {
        responsive: true,
        scales: {
            y: {
                beginAtZero: true,
                max: 100
            }
        }
    }
});

// Initialize WebSocket connection for real-time physiological data
function initWebSocket() {
    console.log('🔌 Attempting to initialize WebSocket connection...');
    
    try {
        if (typeof io === 'undefined') {
            console.error('❌ Socket.IO library not loaded! Check internet connection or CDN.');
            updateConnectionStatus('❌ Socket.IO not loaded - Check network');
            // Try to load Socket.IO dynamically as fallback
            loadSocketIOFallback();
            return;
        }
        
        console.log('✅ Socket.IO library found, connecting to backend...');
        socket = io(API_BASE, {
            transports: ['websocket', 'polling'],
            timeout: 5000,
            reconnection: true,
            reconnectionAttempts: 5
        });

        socket.on('connect', function() {
            console.log('✅ Connected to stress detection server');
            realtimePhysioData.connected = true;
            updateConnectionStatus('🟢 Connected');
            
            // Update HR status when connected
            if (realtimePhysioData.hr !== null) {
                document.getElementById('hrStatus').textContent = '🟢 Connected - Waiting for data';
            } else {
                document.getElementById('hrStatus').textContent = '🟢 Connected - No HR data yet';
            }
        });

        socket.on('disconnect', function() {
            console.log('Disconnected from server');
            realtimePhysioData.connected = false;
            updateConnectionStatus('🔴 Disconnected');
            
            // Clear HR display when disconnected
            document.getElementById('currentHR').textContent = '--';
            document.getElementById('hrStatus').textContent = 'Waiting for connection...';
        });

        socket.on('physiological_update', function(data) {
            console.log('📊 Received physiological data:', data);
            if (data.hr !== null && data.hr !== undefined) {
                console.log('💓 Updating HR display to:', data.hr);
                realtimePhysioData.hr = data.hr;
                document.getElementById('inputHR').value = data.hr.toFixed(1);
                
                // Update the prominent HR display
                document.getElementById('currentHR').textContent = data.hr.toFixed(0);
                document.getElementById('hrStatus').textContent = '🟢 Live data received';
            }
            updateDataSourceStatus('🟢 Connected - Live Data');
        });

        socket.on('status', function(data) {
            console.log('Server status:', data.message);
        });

        socket.on('error', function(data) {
            console.error('Server error:', data.message);
            updateConnectionStatus('❌ Error: ' + data.message);
        });

    } catch (error) {
        console.error('❌ WebSocket initialization failed:', error);
        updateConnectionStatus('❌ WebSocket init failed: ' + error.message);
    }
}

function loadSocketIOFallback() {
    console.log('🔄 Attempting to load Socket.IO as fallback...');
    
    const script = document.createElement('script');
    script.src = 'https://cdn.socket.io/4.7.2/socket.io.min.js';
    script.onload = function() {
        console.log('✅ Socket.IO loaded via fallback, retrying connection...');
        setTimeout(initWebSocket, 500);
    };
    script.onerror = function() {
        console.error('❌ Failed to load Socket.IO fallback');
        updateConnectionStatus('❌ Cannot load Socket.IO - Check internet');
    };
    document.head.appendChild(script);
}

function updateLiveIndicator(indicatorId, isLive) {
    const indicator = document.getElementById(indicatorId);
    if (indicator) {
        if (isLive) {
            indicator.textContent = '🟢 Live';
            indicator.className = 'live-indicator live';
        } else {
            indicator.textContent = '🔴 Manual';
            indicator.className = 'live-indicator manual';
        }
    }
}

function submitManualHR() {
    const hrValue = document.getElementById('inputHR').value;
    
    if (!hrValue || isNaN(hrValue)) {
        updateStatus('⚠️ Please enter a valid heart rate value to submit', 'status-stress');
        return;
    }
    
    const hr = parseFloat(hrValue);
    
    if (hr < 30 || hr > 220) {
        updateStatus('⚠️ Heart rate should be between 30-220 bpm', 'status-stress');
        return;
    }
    
    // Send manual HR to backend
    fetch(`${API_BASE}/manual_hr`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ hr: hr })
    })
    .then(res => res.json())
    .then(data => {
        if (data.status === 'success') {
            updateStatus(`✅ HR ${hr} bpm recorded`, 'status-calm');
            document.getElementById('currentHR').textContent = hr.toFixed(0);
            document.getElementById('hrStatus').textContent = '🔴 Manual entry';
            console.log('Manual HR submitted:', hr);
        } else {
            updateStatus('❌ Failed to submit HR', 'status-stress');
        }
    })
    .catch(err => {
        console.error('HR submission error:', err);
        updateStatus('❌ Error submitting HR', 'status-stress');
    });
}

// Initialize WebSocket when page loads
document.addEventListener('DOMContentLoaded', function() {
    initWebSocket();
    
    // Add event listeners for buttons
    document.getElementById('startCameraBtn').addEventListener('click', startCamera);
    document.getElementById('stopCameraBtn').addEventListener('click', stopCamera);
    document.getElementById('checkStressBtn').addEventListener('click', checkStress);
    document.getElementById('startRealtimeBtn').addEventListener('click', startRealtimeMonitoring);
    document.getElementById('startTimerBtn').addEventListener('click', checkStress);
    document.getElementById('clearResultBtn').addEventListener('click', clearResult);
    document.getElementById('submitHRBtn').addEventListener('click', submitManualHR);
    
    // Add event listener for file upload
    document.getElementById('upload').addEventListener('change', uploadImage);
    
    // Initialize timer display
    timeLeft = analysisDuration;
    updateTimerDisplay();
});

// Try to initialize WebSocket immediately (before DOMContentLoaded)
if (document.readyState === 'loading') {
    // Document still loading, wait for it
    document.addEventListener('DOMContentLoaded', function() {
        setTimeout(initWebSocket, 100); // Small delay to ensure scripts are loaded
    });
} else {
    // Document already loaded
    setTimeout(initWebSocket, 100);
}

function startCamera() {
    console.log("📷 Starting camera...");
    
    navigator.mediaDevices.getUserMedia({ 
        video: { 
            width: { ideal: 640 }, 
            height: { ideal: 480 },
            facingMode: "user"
        } 
    })
        .then(s => {
            console.log("✅ Camera access granted");
            stream = s;
            video.srcObject = stream;
            video.style.display = "block";
            preview.style.display = "none";
            
            // Wait for video to be ready
            video.onloadedmetadata = function() {
                console.log("🎥 Video metadata loaded - dimensions:", video.videoWidth, "x", video.videoHeight);
                // Ensure video starts playing
                video.play().then(() => {
                    console.log("▶️ Video playing");
                    updateStatus("📹 Camera Active - Ready to Analyze", "status-waiting");
                    document.getElementById("metricMode").textContent = "Live Camera";
                }).catch(err => {
                    console.error("❌ Video play failed:", err);
                    updateStatus("❌ Video play failed", "status-stress");
                });
            };
            
            updateStatus("📹 Camera starting...", "status-waiting");
        })
        .catch(err => {
            console.error("❌ Camera error:", err);
            updateStatus("❌ Camera Error: " + err.message, "status-stress");
        });
}

function stopCamera() {
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
    }
    video.style.display = "none";
    
    // Stop any ongoing analysis
    if (isAnalyzing) {
        clearInterval(timerInterval);
        clearInterval(analysisInterval);
        isAnalyzing = false;
        updateStatus("⏸️ Analysis Stopped", "status-waiting");
    }
    
    // Stop real-time monitoring
    if (isRealtimeMonitoring) {
        clearInterval(realtimeInterval);
        realtimeInterval = null;
        isRealtimeMonitoring = false;
        document.getElementById('startRealtimeBtn').innerHTML = '<span>📊</span> Real-Time Monitor';
        updateStatus("⏸️ Real-time monitoring stopped", "status-waiting");
    } else {
        updateStatus("⏸️ Camera Stopped", "status-waiting");
    }
}

function checkStress() {
    // Check if camera is active or image is uploaded
    let cameraActive = video.srcObject && stream;
    let imageUploaded = preview.src && preview.style.display !== "none";
    
    if (!cameraActive && !imageUploaded) {
        updateStatus("⚠️ Please start camera or upload image", "status-stress");
        return;
    }
    
    // Validate physiological inputs if provided
    if (!validatePhysioInputs()) {
        return;
    }
    
    // Start 10-second analysis
    startMinuteAnalysis();
}

function startRealtimeMonitoring() {
    // Check if camera is active
    let cameraActive = video.srcObject && stream;
    
    if (!cameraActive) {
        updateStatus("⚠️ Please start camera for real-time monitoring", "status-stress");
        return;
    }
    
    if (isRealtimeMonitoring) {
        // Stop monitoring
        clearInterval(realtimeInterval);
        realtimeInterval = null;
        isRealtimeMonitoring = false;
        document.getElementById('startRealtimeBtn').innerHTML = '<span>📊</span> Real-Time Monitor';
        updateStatus("⏸️ Real-time monitoring stopped", "status-waiting");
        return;
    }
    
    // Start real-time monitoring
    isRealtimeMonitoring = true;
    document.getElementById('startRealtimeBtn').innerHTML = '<span>⏹️</span> Stop Monitoring';
    updateStatus("📊 Real-time stress monitoring active...", "status-waiting");
    
    // Start continuous frame capture every 1 second
    realtimeInterval = setInterval(() => {
        if (!isRealtimeMonitoring) return;
        
        captureAndAnalyzeFrame();
    }, 1000);
}

function startMinuteAnalysis() {
    if (isAnalyzing) return;
    
    isAnalyzing = true;
    facialScores = [];
    timeLeft = analysisDuration;
    frameCount = 0;
    
    updateStatus(`🔍 Analyzing for ${analysisDuration} seconds...`, "status-waiting");
    document.getElementById("probability").textContent = "---%";
    
    // Update timer display
    updateTimerDisplay();
    
    // Signal Android app to start sending HR data
    if (socket && socket.connected) {
        console.log('🚀 Signaling Android app to start HR monitoring...');
        socket.emit('start_analysis', { duration: analysisDuration });
    }
    
    // Start timer countdown
    timerInterval = setInterval(() => {
        timeLeft--;
        updateTimerDisplay();
        
        if (timeLeft <= 0) {
            finishAnalysis();
        }
    }, 1000);
    
    // Start capturing frames every 1 second during analysis (more real-time)
    analysisInterval = setInterval(() => {
        if (!isAnalyzing) return;
        
        captureAndAnalyzeFrame();
    }, 1000); // Capture every 1 second for ~10 frames over 10 seconds
}

function captureAndAnalyzeFrame() {

    let cameraActive = video.srcObject && stream;
    let imageUploaded = preview.src && preview.style.display !== "none";

    if (cameraActive) {

        // Ensure video is ready and playing
        if (video.videoWidth === 0 || video.videoHeight === 0) {
            console.log("⚠ Video not ready yet - width:", video.videoWidth, "height:", video.videoHeight);
            return;
        }
        
        if (video.paused || video.ended) {
            console.log("⚠ Video is not playing - paused:", video.paused, "ended:", video.ended);
            return;
        }
        
        // Check if video element is visible
        let videoRect = video.getBoundingClientRect();
        if (videoRect.width === 0 || videoRect.height === 0) {
            console.log("⚠ Video element not visible on screen");
            return;
        }

        console.log("📹 Capturing frame from video - dimensions:", video.videoWidth, "x", video.videoHeight, "visible size:", videoRect.width, "x", videoRect.height);

        let canvas = document.createElement("canvas");
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        let ctx = canvas.getContext("2d");
        if (!ctx) {
            console.error("❌ Could not get canvas context");
            return;
        }
        
        console.log("🎨 Drawing video frame to canvas");
        ctx.drawImage(video, 0, 0);
        
        // Check if canvas has content (not all black)
        let imageData = ctx.getImageData(0, 0, 1, 1);
        let isBlack = imageData.data[0] === 0 && imageData.data[1] === 0 && imageData.data[2] === 0;
        if (isBlack) {
            console.log("⚠️ Canvas appears to be black/empty - video might not be displaying properly");
        }

        canvas.toBlob(function(blob){

            if(!blob){
                console.log("❌ Blob generation failed - canvas might be empty or tainted");
                return;
            }

            console.log("📸 Frame captured successfully, blob size:", blob.size, "bytes, type:", blob.type);
            analyzeFrame(blob);

        }, "image/jpeg", 0.9);

    } 
    else if (imageUploaded && isAnalyzing) {

        if (facialScores.length === 0) {

            fetch(preview.src)
            .then(res => res.blob())
            .then(blob => {
                console.log("📷 Uploaded image sent for analysis");
                analyzeFrame(blob);
            });

        }

    }
}

function analyzeFrame(blob) {
    console.log("🔍 Starting frame analysis, blob size:", blob.size);
    
    // Send frame for facial analysis and combine with physiological data
    let formData = new FormData();
    formData.append("image", blob);
    
    console.log("📡 Sending request to:", `${API_BASE}/predict`);
    
    fetch(`${API_BASE}/predict`, {
        method: "POST",
        body: formData
    })
    .then(res => {
        console.log("📥 Response received, status:", res.status);
        if (!res.ok) {
            throw new Error(`HTTP ${res.status}: ${res.statusText}`);
        }
        return res.json();
    })
    .then(data => {
        console.log("✅ Analysis result:", data);
        
        if (data.facial_score !== undefined) {
            // if smile detected we may have adjusted probability in backend
            if (data.smile_detected) {
                console.log("🙂 Smile detected, backend scaled stress down");
                updateStatus("😊 Smile detected – stress reduced", "status-waiting");
            }

            // Only accumulate scores during 10-second analysis, not real-time monitoring
            if (isAnalyzing) {
                facialScores.push(data.facial_score);
                frameCount++;
                document.getElementById("frameCounter").textContent = `Frame #${frameCount}`;
                
                // Update live facial probability
                if (facialScores.length > 0) {
                    let avgScore = facialScores.reduce((a, b) => a + b) / facialScores.length;
                    document.getElementById("probability").textContent = avgScore.toFixed(1) + "%";
                }
            } else if (isRealtimeMonitoring) {
                // For real-time monitoring, just show current facial score
                document.getElementById("probability").textContent = data.facial_score.toFixed(1) + "%";
                document.getElementById("frameCounter").textContent = `Real-time`;
            }
            
            // Update real-time stress prediction if available
            if (data.final_stress_score !== undefined) {
                // show final stress on main probability display as well
                document.getElementById("probability").textContent = data.final_stress_score;
                updateStatus(`🔴 ${data.stress_level}`, getStatusClass(data.stress_level));
                
                // Update chart with new data point
                addToChart(data.final_stress_score);
            } else if (data.facial_score !== undefined) {
                // Fallback to facial-only if no HR data
                updateStatus(`📊 Facial Score: ${data.facial_score.toFixed(1)}`, "status-waiting");
            }
        }
    })
    .catch(err => {
        console.error("❌ Frame analysis error:", err);
        console.error("❌ Error details:", err.message);
        updateStatus("⚠️ Frame analysis failed: " + err.message, "status-stress");
    });
}

function finishAnalysis() {
    clearInterval(timerInterval);
    clearInterval(analysisInterval);
    isAnalyzing = false;
    
    if (facialScores.length === 0) {
        updateStatus("❌ No frames analyzed", "status-stress");
        return;
    }
    
    // Calculate average facial score
    let avgFacialScore = facialScores.reduce((a, b) => a + b) / facialScores.length;
    
    // Now send final analysis with physiological data
    let hrVal = document.getElementById("inputHR").value;
    
    let payload = {
        facial_score: avgFacialScore,
        frame_count: facialScores.length
    };
    
    if (hrVal) payload.hr = parseFloat(hrVal);
    
    fetch(`${API_BASE}/analyze_minute`, {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify(payload)
    })
    .then(res => res.json())
    .then(data => {
        updateUI(data);
        updateStatus("✅ Analysis Complete", "status-calm");
    })
    .catch(err => {
        updateStatus("⚠️ Analysis Error", "status-stress");
        console.error(err);
    });
}

function uploadImage() {
    let file = document.getElementById("upload").files[0];
    preview.src = URL.createObjectURL(file);
    preview.style.display = "block";
    video.style.display = "none";
    
    updateStatus("📷 Image Uploaded - Click Analyze", "status-waiting");
    document.getElementById("metricMode").textContent = "Static Image";
}

function validatePhysioInputs() {
    const hr = document.getElementById("inputHR").value;
    
    // HR is optional - only validate if user entered a value
    if (hr) {
        if (hr < 30 || hr > 220) {
            alert("Heart Rate should be between 30-220 bpm");
            return false;
        }
    }
    
    return true;
}

function startTimedAnalysis() {
    if (!stream && !preview.src) {
        updateStatus("⚠️ Please start camera or upload image first", "status-stress");
        return;
    }
    
    // Start the 10-second analysis
    checkStress();
    updateStatus("⏱️ Timed Analysis Started", "status-waiting");
}

function stopTimedAnalysis() {
    // Clear any remaining timers from old implementation
    if (timerInterval) {
        clearInterval(timerInterval);
        timerInterval = null;
    }
    if (analysisInterval) {
        clearInterval(analysisInterval);
        analysisInterval = null;
    }
    isAnalyzing = false;
}

function updateTimerDisplay() {
    const minutes = Math.floor(timeLeft / 60);
    const seconds = timeLeft % 60;
    document.getElementById("timerDisplay").textContent = 
        `${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')}`;
}

function addToChart(score) {
    const now = new Date().toLocaleTimeString();
    stressChart.data.labels.push(now);
    stressChart.data.datasets[0].data.push(score);
    
    // Keep only last 20 points
    if (stressChart.data.labels.length > 20) {
        stressChart.data.labels.shift();
        stressChart.data.datasets[0].data.shift();
    }
    
    stressChart.update();
}

function sendToBackend(imageBlob) {
    let formData = new FormData();
    formData.append("image", imageBlob);
    // Attach physiological inputs if present
    let hrVal = document.getElementById("inputHR").value;

    if (hrVal) formData.append("hr", hrVal);

    fetch(`${API_BASE}/predict`, {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        // Only increment counter on successful analysis
        frameCount++;
        document.getElementById("frameCounter").textContent = `Analysis #${frameCount}`;
        updateUI(data);
    })
    .catch(err => {
        updateStatus("⚠️ Connection Error", "status-stress");
        console.error(err);
    });
}

function updateUI(data) {
    // Support new fused response shape
    let facialProb = data.facial_probability !== undefined ? data.facial_probability : null;
    let facialScore = data.facial_score !== undefined ? data.facial_score : null;
    let finalScore = data.final_stress_score !== undefined ? data.final_stress_score : null;
    let level = data.stress_level || data.stress_level || data.stress_level || data.stress_level; // safe

    let prob = facialProb !== null ? Math.round(facialProb * 100) : "N/A";
    let isStressed = level === "HIGH STRESS";
    
    // Update main status
    if (isStressed) {
        updateStatus("🔴 STRESS DETECTED", "status-stress");
    } else {
        updateStatus("🟢 NO STRESS", "status-calm");
    }
    
    // Update displays
    document.getElementById("probability").textContent = facialScore !== null ? facialScore.toFixed(1) + "%" : "---";

    if (finalScore !== null) {
        document.getElementById("metricProb").textContent = finalScore.toFixed(1) + "%";
        document.getElementById("metricStatus").textContent = level;
        document.getElementById("metricConfidence").textContent = "Fused";
        document.getElementById("facialScore").textContent = facialScore !== null ? facialScore.toFixed(1) : "N/A";
        document.getElementById("hrScore").textContent = data.hr_score !== undefined ? data.hr_score : "N/A";
        updateSuggestions(level, finalScore);
        addToChart(finalScore);
    } else if (facialScore !== null) {
        document.getElementById("metricProb").textContent = facialScore.toFixed(1) + "%";
        document.getElementById("metricStatus").textContent = "FACIAL ONLY";
        document.getElementById("metricConfidence").textContent = "Supplemental";
        document.getElementById("facialScore").textContent = facialScore.toFixed(1);
        document.getElementById("hrScore").textContent = "N/A";
        updateSuggestions("FACIAL_ONLY", facialScore);
        addToChart(facialScore);
    }
}

function updateSuggestions(isStressed, prob) {
    let sug = document.getElementById("suggestions");
    if (isStressed === "HIGH STRESS" || isStressed === true) {
        sug.innerHTML = `
        <h3>💡 Stress Relief Recommendations</h3>
        <ul>
            <li><strong>🧘 Deep Breathing:</strong> Take 5 slow, deep breaths</li>
            <li><strong>😌 Facial Relaxation:</strong> Relax your jaw and forehead</li>
            <li><strong>☕ Take a Break:</strong> Step away for 5-10 minutes</li>
            <li><strong>💧 Hydrate:</strong> Drink a glass of water</li>
            <li><strong>🎵 Listen to Music:</strong> Play calming sounds</li>
            <li><strong>🚶 Move Around:</strong> Light stretching or walking</li>
        </ul>
        <p style="margin-top:15px; color:#dc3545; font-weight:bold;">
            Stress Level: ${prob}% - High Risk
        </p>`;
    } else if (isStressed === "MODERATE STRESS") {
        sug.innerHTML = `
        <h3>💡 Moderate Stress Guidance</h3>
        <ul>
            <li><strong>🧘 Breathing:</strong> 3 minutes of paced breathing</li>
            <li><strong>💤 Short Break:</strong> 5 minutes rest</li>
            <li><strong>💧 Hydrate:</strong> Drink water</li>
        </ul>
        <p style="margin-top:15px; color:#ffc107; font-weight:bold;">
            Stress Level: ${prob}% - Moderate
        </p>`;
    } else {
        sug.innerHTML = `
        <h3>💡 Wellness Maintenance</h3>
        <ul>
            <li><strong>✅ Great Job:</strong> You're maintaining calm</li>
            <li><strong>🧘 Continue Relaxation:</strong> Keep your current state</li>
            <li><strong>💧 Stay Hydrated:</strong> Regular water intake</li>
        </ul>
        <p style="margin-top:15px; color:#28a745; font-weight:bold;">
            Stress Level: ${prob}% - Low Risk
        </p>`;
    }
}

function updateStatus(text, className) {
    let status = document.getElementById("status");
    if (!status) {
        console.warn("updateStatus: #status element not found");
        return;
    }
    status.textContent = text;
    status.className = "";
    status.classList.add(className);
}

function clearResult() {
    // Stop camera
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
    }
    
    // Stop any ongoing analysis
    if (isAnalyzing) {
        clearInterval(timerInterval);
        clearInterval(analysisInterval);
        isAnalyzing = false;
    }
    
    // Stop timer
    stopTimedAnalysis();
    
    updateStatus("⏳ Ready to Analyze", "status-waiting");
    
    document.getElementById("probability").textContent = "---%";
    document.getElementById("metricProb").textContent = "N/A";
    document.getElementById("metricStatus").textContent = "Waiting...";
    document.getElementById("metricConfidence").textContent = "N/A";
    document.getElementById("metricMode").textContent = "Real-time";
    document.getElementById("facialScore").textContent = "N/A";
    document.getElementById("hrScore").textContent = "N/A";
    document.getElementById("frameCounter").textContent = "Analysis #0";
    
    frameCount = 0;

    document.getElementById("suggestions").innerHTML = `
        <h3>💡 Recommendations</h3>
        <p class="suggestions-placeholder">Start camera or upload an image to receive personalized wellness recommendations...</p>
    `;

    // Clear chart
    stressChart.data.labels = [];
    stressChart.data.datasets[0].data = [];
    stressChart.update();
}

function getStatusClass(stressLevel) {
    switch(stressLevel) {
        case "NO STRESS":
            return "status-calm";
        case "MODERATE STRESS":
            return "status-waiting";
        case "HIGH STRESS":
            return "status-stress";
        default:
            return "status-waiting";
    }
}
