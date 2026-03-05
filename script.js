// Initialize Socket.IO connection to the backend
const socket = io('http://192.168.1.4:5000');

console.log('🔌 Attempting to initialize WebSocket connection...');

// Check if Socket.IO is available
if (typeof io !== 'undefined') {
    console.log('✅ Socket.IO library found, connecting to backend...');
} else {
    console.error('❌ Socket.IO library not found');
}

// Handle connection event
socket.on('connect', function() {
    console.log('✅ Connected to stress detection server');
});

// Handle status updates from backend
socket.on('status', function(data) {
    console.log('Server status:', data.message);
    updateConnectionStatus(data.message);  // Call the function to update UI
});

// Handle physiological data updates
socket.on('physiological_update', function(data) {
    console.log('Received physiological update:', data);
    // Update UI with HR data, e.g., display in an element
    if (data.hr !== null) {
        document.getElementById('hr-display').innerText = `Heart Rate: ${data.hr}`;
    }
});

// Handle disconnection
socket.on('disconnect', function() {
    console.log('🔌 Disconnected from server');
    updateConnectionStatus('Disconnected');
});

// Define the missing function to update connection status in the UI
function updateConnectionStatus(status) {
    // Example: Update a DOM element with id 'connection-status'
    const statusElement = document.getElementById('connection-status');
    if (statusElement) {
        statusElement.innerText = `Connection Status: ${status}`;
        // Optional: Change color based on status
        if (status.includes('Connected')) {
            statusElement.style.color = 'green';
        } else {
            statusElement.style.color = 'red';
        }
    } else {
        console.warn('Element with id "connection-status" not found in DOM');
    }
}
