#!/usr/bin/env python3
"""
IP Address Finder for Android Integration
Run this to get your PC's IP address for Android app connection
"""

import socket
import subprocess
import platform

def get_ip_address():
    """Get the local IP address of this machine"""
    try:
        # Create a socket to get the local IP
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))  # Connect to Google DNS
        ip_address = s.getsockname()[0]
        s.close()
        return ip_address
    except Exception as e:
        print(f"❌ Error getting IP: {e}")
        return None

def get_network_info():
    """Get detailed network information"""
    print("🌐 Network Information for Android Integration")
    print("=" * 50)

    # Get IP address
    ip = get_ip_address()
    if ip:
        print(f"📡 Your PC IP Address: {ip}")
        print(f"🔗 Backend URL: http://{ip}:5000")
        print(f"📱 Android Connection URL: http://{ip}:5000/send_physio_data")
    else:
        print("❌ Could not determine IP address")
        print("💡 Make sure you're connected to a network")

    print("\n📋 Integration Checklist:")
    print("✅ Android device on same Wi-Fi network")
    print("✅ Backend server running (python backend/app.py)")
    print("✅ Firewall allows port 5000")
    print("✅ No VPN active")

    print("\n🧪 Test Commands:")
    print(f"curl -X POST http://{ip or 'YOUR_IP'}:5000/send_physio_data \\")
    print('  -H "Content-Type: application/json" \\')
    print('  -d \'{"hr": 75.5, "spo2": 98.2}\'')

    print("\n📏 Update your client code to connect to backend:")
    print("Backend URL:")
    print(f'api_url = "http://{ip or "YOUR_IP"}:5000/send_physio_data"')

def main():
    print("🔍 Finding your IP address for backend integration...\n")

    # Detect OS and provide specific instructions
    os_name = platform.system()
    if os_name == "Windows":
        print("💻 Windows detected - Alternative method:")
        print("Open Command Prompt and run: ipconfig")
        print("Look for 'IPv4 Address' under your network adapter\n")
    elif os_name == "Darwin":  # macOS
        print("🍎 macOS detected - Alternative method:")
        print("System Settings > Network > Select active connection\n")
    elif os_name == "Linux":
        print("🐧 Linux detected - Alternative method:")
        print("Terminal: hostname -I or ip addr\n")

    get_network_info()

if __name__ == "__main__":
    main()