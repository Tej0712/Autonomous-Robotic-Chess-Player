#!/usr/bin/env python3
"""
Quick system status checker for the Chess Robot System
"""
import subprocess
import sys
import socket
import platform

def check_port(port):
    system = platform.system()
    
    if system == "Windows":
        try:
            result = subprocess.run(
                ["netstat", "-ano"], capture_output=True, text=True
            )
            for line in result.stdout.splitlines():
                if f":{port}" in line and "LISTENING" in line:
                    return True
            return False
        except:
            return False
    else:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(1)
            result = sock.connect_ex(('localhost', port))
            sock.close()
            return result == 0
        except:
            return False

def check_process_running(process_name):
    system = platform.system()
    
    if system == "Windows":
        try:
            result = subprocess.run(
                ["tasklist", "/FI", f"IMAGENAME eq {process_name}.exe"],
                capture_output=True, text=True
            )
            return process_name in result.stdout
        except:
            return False
    else:
        try:
            result = subprocess.run(
                ['pgrep', '-f', process_name],
                capture_output=True
            )
            return result.returncode == 0
        except:
            try:
                result = subprocess.run(
                    ['ps', 'aux'], capture_output=True, text=True
                )
                return process_name in result.stdout
            except:
                return False

def main():
    print("Chess Robot System Status Check")
    print("=" * 50)
    
    websocket_running = check_port(8765)
    webserver_running = check_port(8080)
    
    print(f"\n[{'OK' if websocket_running else 'NO'}] WebSocket Bridge (port 8765): {'Running' if websocket_running else 'Not Running'}")
    print(f"[{'OK' if webserver_running else 'NO'}] Web Server (port 8080): {'Running' if webserver_running else 'Not Running'}")
    
    vision_running = check_process_running('run.py')
    
    print(f"[{'OK' if vision_running else 'NO'}] Vision Pipeline: {'Running' if vision_running else 'Not Running'}")
    
    print("\n" + "=" * 50)
    if websocket_running and webserver_running:
        print("Core services are running!")
        print("\nNext Steps:")
        if not vision_running:
            print("  1. Start vision: python3 run.py --live")
        print("  2. Open browser: http://localhost:8080")
        print("  3. Click 'Start Game' in web interface")
        print("\nThe camera feed will appear automatically in the Vision section!")
    else:
        print("Some services are not running")
        print("\nTo start all services:")
        print("  Terminal 1: python3 src/websocket/vision_gameplay_bridge.py")
        print("  Terminal 2: cd src/web_interface && python3 -m http.server 8080")
        print("  Terminal 3: python3 run.py --live")

if __name__ == "__main__":
    main()

