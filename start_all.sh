#!/bin/bash
# Start all Chess Robot System components

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"

echo "Starting Chess Robot System..."
echo "=================================="

# Kill any existing processes
echo "Cleaning up old processes..."
killall -9 Python python3 2>/dev/null || true
# Kill any processes using our specific ports
lsof -ti:8765 | xargs kill -9 2>/dev/null || true
lsof -ti:8080 | xargs kill -9 2>/dev/null || true
sleep 2

# Create logs directory
mkdir -p "$PROJECT_ROOT/logs"

# Start WebSocket bridge
echo "Starting WebSocket bridge..."
cd "$PROJECT_ROOT"
python3 src/websocket/vision_gameplay_bridge.py > "$PROJECT_ROOT/logs/websocket_bridge.log" 2>&1 &
sleep 2

# Start web server
echo "Starting web server..."
cd "$PROJECT_ROOT/src/web_interface"
python3 -m http.server 8080 > "$PROJECT_ROOT/logs/web_server.log" 2>&1 &
sleep 2

# Check if services started
cd "$PROJECT_ROOT"
python3 check_system.py

echo ""
echo "=================================="
echo "Services started!"
echo ""
echo "Now start the vision pipeline:"
echo "   python3 run.py --live --camera 0"
echo ""
echo "Then open: http://localhost:8080"
echo ""
echo "Logs (view with: tail -f logs/websocket_bridge.log):"
echo "   WebSocket: $PROJECT_ROOT/logs/websocket_bridge.log"
echo "   Web Server: $PROJECT_ROOT/logs/web_server.log"
echo ""
echo "The vision pipeline will automatically stream to the web interface!"
echo ""

