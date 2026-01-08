#!/usr/bin/env python3
import os
import sys
import subprocess
import time
import tempfile
import platform
from pathlib import Path

def kill_processes_by_name(process_names):
    system = platform.system()
    killed = False
    
    if system == "Windows":
        for name in process_names:
            try:
                subprocess.run(["taskkill", "/F", "/IM", f"{name}.exe"], 
                             capture_output=True, stderr=subprocess.DEVNULL)
                killed = True
            except:
                pass
    else:
        for name in process_names:
            try:
                subprocess.run(["pkill", "-9", name], 
                             capture_output=True, stderr=subprocess.DEVNULL)
                killed = True
            except:
                pass
    
    return killed

def kill_processes_on_port(port):
    system = platform.system()
    killed = False
    
    if system == "Windows":
        try:
            result = subprocess.run(
                ["netstat", "-ano"], capture_output=True, text=True
            )
            for line in result.stdout.splitlines():
                if f":{port}" in line and "LISTENING" in line:
                    parts = line.split()
                    if len(parts) > 4:
                        pid = parts[-1]
                        subprocess.run(
                            ["taskkill", "/F", "/PID", pid],
                            capture_output=True, stderr=subprocess.DEVNULL
                        )
                        killed = True
        except:
            pass
    else:
        try:
            result = subprocess.run(
                ["lsof", "-ti", f":{port}"], capture_output=True, text=True
            )
            if result.returncode == 0 and result.stdout.strip():
                pids = result.stdout.strip().split()
                for pid in pids:
                    subprocess.run(
                        ["kill", "-9", pid],
                        capture_output=True, stderr=subprocess.DEVNULL
                    )
                    killed = True
        except:
            pass
    
    return killed

def main():
    script_dir = Path(__file__).parent.absolute()
    project_root = script_dir
    
    logs_dir = project_root / "logs"
    logs_dir.mkdir(exist_ok=True)
    
    websocket_log = logs_dir / "websocket_bridge.log"
    web_server_log = logs_dir / "web_server.log"
    
    print("Starting Chess Robot System...")
    print("==================================")
    
    print("Cleaning up old processes...")
    kill_processes_by_name(["Python", "python3", "python"])
    kill_processes_on_port(8765)
    kill_processes_on_port(8080)
    time.sleep(2)
    
    print("Starting WebSocket bridge...")
    os.chdir(project_root)
    with open(websocket_log, 'w') as f:
        if platform.system() == "Windows":
            process1 = subprocess.Popen(
                [sys.executable, "src/websocket/vision_gameplay_bridge.py"],
                stdout=f, stderr=subprocess.STDOUT
            )
        else:
            process1 = subprocess.Popen(
                [sys.executable, "src/websocket/vision_gameplay_bridge.py"],
                stdout=f, stderr=subprocess.STDOUT,
                start_new_session=True
            )
    time.sleep(2)
    
    print("Starting web server...")
    web_interface_dir = project_root / "src" / "web_interface"
    os.chdir(web_interface_dir)
    with open(web_server_log, 'w') as f:
        if platform.system() == "Windows":
            process2 = subprocess.Popen(
                [sys.executable, "-m", "http.server", "8080"],
                stdout=f, stderr=subprocess.STDOUT
            )
        else:
            process2 = subprocess.Popen(
                [sys.executable, "-m", "http.server", "8080"],
                stdout=f, stderr=subprocess.STDOUT,
                start_new_session=True
            )
    time.sleep(2)
    
    print("Checking if services started...")
    os.chdir(project_root)
    subprocess.run([sys.executable, "check_system.py"])
    
    print("")
    print("==================================")
    print("Services started!")
    print("")
    print("Now start the vision pipeline:")
    print("   python3 run.py --live --camera 0")
    print("")
    print("Then open: http://localhost:8080")
    print("")
    print("Logs (view with: tail -f logs/websocket_bridge.log):")
    print(f"   WebSocket: {websocket_log}")
    print(f"   Web Server: {web_server_log}")
    print("")
    print("The vision pipeline will automatically stream to the web interface!")
    print("")

if __name__ == "__main__":
    main()

