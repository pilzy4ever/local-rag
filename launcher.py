import os
import sys
import subprocess
import time
import webbrowser
from pathlib import Path

def setup_env():
    print("Checking dependencies...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt", "--quiet"])
    
    # Automatically ensure the desktop icon exists
    try:
        from create_desktop_icon import create_shortcut
        create_shortcut()
    except Exception as e:
        print(f"Warning: Could not verify desktop shortcut: {e}")

def start_server():
    print("Starting Pilzys Headspace...")
    try:
        # Start server as a separate process
        process = subprocess.Popen([sys.executable, "server.py"])
        
        # Give the server 2 seconds to boot before opening browser
        time.sleep(2)
        webbrowser.open("http://localhost:8000")
        
        return process
    except Exception as e:
        print(f"Error starting server: {e}")
        return None

def main():
    setup_env()
    
    server_process = start_server()
    
    if not server_process:
        print("Failed to start server. Exiting.")
        return

    print("\n-------------------------------------------")
    print("  PILZYS HEADSPACE at http://localhost:8000")
    print("  The UI should have opened in your browser.")
    print("  Close this window to stop the server.")
    print("-------------------------------------------\n")

    try:
        server_process.wait()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server_process.terminate()

if __name__ == "__main__":
    main()
