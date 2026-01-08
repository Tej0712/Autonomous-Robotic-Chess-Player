let websocket;
let gameState = {};
let selectedSquare = null;
let gameActive = false;
let currentFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
let detectedPieces = [];
let boardCorners = null;

// Initialize chess board
function initializeBoard() {
    const board = document.getElementById('chessBoard');
    board.innerHTML = '';
    
    for (let row = 0; row < 8; row++) {
        for (let col = 0; col < 8; col++) {
            const square = document.createElement('div');
            square.className = `square ${(row + col) % 2 === 0 ? 'light' : 'dark'}`;
            square.dataset.row = row;
            square.dataset.col = col;
            square.dataset.square = String.fromCharCode(97 + col) + (8 - row);
            square.onclick = () => handleSquareClick(square);
            board.appendChild(square);
        }
    }
    
    // Set up starting position
    renderPosition("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
}

// Render chess position from FEN
function renderPosition(fen) {
    console.log('Rendering position with FEN:', fen);
    
    const pieceMap = {
        'K': '♔', 'Q': '♕', 'R': '♖', 'B': '♗', 'N': '♘', 'P': '♙',
        'k': '♚', 'q': '♛', 'r': '♜', 'b': '♝', 'n': '♞', 'p': '♟'
    };
    
    // Clear all squares first
    const squares = document.querySelectorAll('.square');
    squares.forEach(square => square.innerHTML = '');
    
    const ranks = fen.split(' ')[0].split('/');
    console.log('Ranks:', ranks);
    
    ranks.forEach((rank, rankIndex) => {
        let fileIndex = 0;
        for (let char of rank) {
            if (isNaN(char)) {
                const square = String.fromCharCode(97 + fileIndex) + (8 - rankIndex);
                const squareElement = document.querySelector(`[data-square="${square}"]`);
                if (squareElement && pieceMap[char]) {
                    squareElement.innerHTML = pieceMap[char];
                    console.log(`Placed ${char} on ${square}`);
                }
                fileIndex++;
            } else {
                fileIndex += parseInt(char);
            }
        }
    });
}

// Handle square clicks
function handleSquareClick(square) {
    if (selectedSquare) {
        if (selectedSquare === square) {
            // Deselect
            selectedSquare.classList.remove('selected');
            selectedSquare = null;
        } else {
            // Make move
            const from = selectedSquare.dataset.square;
            const to = square.dataset.square;
            makeMove(from + to);
            selectedSquare.classList.remove('selected');
            selectedSquare = null;
        }
    } else {
        // Select square if it has a piece
        if (square.innerHTML) {
            selectedSquare = square;
            square.classList.add('selected');
        }
    }
}

// WebSocket functions
function connectWebSocket() {
    websocket = new WebSocket('ws://localhost:8765');
    
    websocket.onopen = function() {
        document.getElementById('connectionStatus').className = 'connection-status connected';
        document.getElementById('connectionStatus').textContent = 'Connected';
        addMessage('Connected to chess robot server!');
        
        setTimeout(() => {
            getVisionData();
            refreshWaypoints();
        }, 500);
    };
    
    websocket.onmessage = function(event) {
        const message = JSON.parse(event.data);
        handleMessage(message);
    };
    
    websocket.onclose = function() {
        document.getElementById('connectionStatus').className = 'connection-status disconnected';
        document.getElementById('connectionStatus').textContent = 'Disconnected';
        addMessage('Disconnected from server. Retrying...');
        setTimeout(connectWebSocket, 3000);
    };
}

function handleMessage(message) {
    console.log('Received:', message);
    
    switch (message.type) {
        case 'initial_state':
            updateInitialState(message.data);
            break;
        case 'game_started':
            handleGameStarted(message.data);
            break;
        case 'move_executed':
        case 'vision_move_detected':
        case 'engine_move':
            handleMoveExecuted(message.data);
            break;
        case 'frame_processed':
            handleFrameProcessed(message.data);
            break;
        case 'frame_processing_failed':
            handleFrameProcessingFailed(message.data);
            break;
        case 'no_new_frame':
            handleNoNewFrame(message.data);
            break;
        case 'engine_thinking':
            handleEngineThinking(message.data);
            break;
        case 'engine_suggestion':
            handleEngineSuggestion(message.data);
            break;
        case 'game_state_update':
            updateGameState(message.data);
            break;
        case 'game_reset':
            handleGameReset(message.data);
            break;
        case 'vision_data_update':
            handleVisionDataUpdate(message.data);
            break;
        case 'waypoints_update':
            updateWaypointList(message.data.waypoints);
            break;
        case 'current_position':
            updateCurrentPosition(message.data);
            break;
        case 'robot_movement_complete':
            addMessage(`Robot movement completed: ${message.data.waypoint || 'unknown'}`);
            break;
        case 'robot_movement_failed':
            addMessage(`Robot movement failed: ${message.data.error || 'unknown error'}`);
            break;
        case 'robot_enabled':
            robotEnabled = message.data.enabled;
            addMessage(`Robot movement ${robotEnabled ? 'enabled' : 'disabled'}`);
            break;
        case 'robot_sequence_started':
            addMessage(`Robot: ${message.data.message}`);
            break;
        case 'robot_sequence_complete':
            addMessage(`Complete: ${message.data.message}`);
            break;
        case 'robot_sequence_failed':
            addMessage(`Robot sequence failed: ${message.data.message || message.data.error || 'Unknown error'}`, true);
            break;
        case 'engine_error':
            addMessage(`Engine error: ${message.data.message || 'Chess engine encountered an error'}`, true);
            break;
        case 'error':
            addMessage(`Error: ${message.data.message}`, true);
            break;
    }
}

function updateInitialState(data) {
    gameActive = data.game_active;
    currentFen = data.current_fen;
    detectedPieces = data.detected_pieces || [];
    boardCorners = data.board_corners;
    
    renderPosition(currentFen);
    updateDetectedPieces();
    updateBoardCorners();
}

function handleGameStarted(data) {
    gameActive = true;
    currentFen = data.current_fen;
    renderPosition(currentFen);
    
    const turnIndicator = document.getElementById('turnIndicator');
    turnIndicator.textContent = `Game started! You are playing as ${data.user_color}`;
    turnIndicator.className = `turn-indicator ${data.user_color}-turn`;
    
    // Update game status
    const gameStatus = document.getElementById('gameStatus');
    gameStatus.textContent = 'Active';
    gameStatus.className = 'mujoco-status mujoco-active';
    
    const gameInfo = document.getElementById('gameInfo');
    gameInfo.textContent = `You: ${data.user_color} | Engine: ${data.engine_color}`;
    
    addMessage(data.message);
}

function handleMoveExecuted(data) {
    currentFen = data.fen;
    renderPosition(currentFen);
    
    const turnIndicator = document.getElementById('turnIndicator');
    const isWhiteTurn = currentFen.includes(' w ');
    turnIndicator.textContent = `${isWhiteTurn ? 'White' : 'Black'} to move`;
    turnIndicator.className = `turn-indicator ${isWhiteTurn ? 'white' : 'black'}-turn`;
    
    addMessage(data.message);
}

function handleFrameProcessed(data) {
    addMessage(data.message);
    if (data.confidence) {
        addMessage(`Confidence: ${data.confidence.toFixed(2)}`);
    }
    if (data.method_used) {
        addMessage(`Method: ${data.method_used}`);
    }
}

function handleFrameProcessingFailed(data) {
    addMessage(`Frame processing failed: ${data.message}`);
}

function handleNoNewFrame(data) {
    addMessage(data.message);
}

function handleEngineThinking(data) {
    addMessage(data.message);
}

function handleEngineMove(data) {
    currentFen = data.fen;
    renderPosition(currentFen);
    
    const turnIndicator = document.getElementById('turnIndicator');
    const isWhiteTurn = currentFen.includes(' w ');
    turnIndicator.textContent = `${isWhiteTurn ? 'White' : 'Black'} to move`;
    turnIndicator.className = `turn-indicator ${isWhiteTurn ? 'white' : 'black'}-turn`;
    
    addMessage(data.message);
}

function handleEngineSuggestion(data) {
    addMessage(data.message);
}

function handleGameReset(data) {
    gameActive = false;
    currentFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    renderPosition(currentFen);
    
    const turnIndicator = document.getElementById('turnIndicator');
    turnIndicator.textContent = 'Game reset - Click "Start Game" to begin';
    turnIndicator.className = 'turn-indicator';
    
    addMessage(data.message);
}

function handleVisionDataUpdate(data) {
    // Update camera feed - use image element to prevent flickering
    if (data.camera_feed) {
        const cameraFeed = document.getElementById('cameraFeed');
        let img = cameraFeed.querySelector('img');
        if (!img) {
            img = document.createElement('img');
            img.style.maxWidth = '100%';
            img.style.maxHeight = '100%';
            img.style.objectFit = 'contain';
            cameraFeed.innerHTML = '';
            cameraFeed.appendChild(img);
        }
        // Only update src if it's different to prevent unnecessary re-renders
        const newSrc = `data:image/jpeg;base64,${data.camera_feed}`;
        if (img.src !== newSrc) {
            img.src = newSrc;
        }
    }
    
    // Update detected pieces
    if (data.detected_pieces) {
        detectedPieces = data.detected_pieces;
        updateDetectedPieces();
    }
    
    // Update board corners
    if (data.board_corners) {
        boardCorners = data.board_corners;
        updateBoardCorners();
    }
}

function updateGameState(data) {
    gameActive = data.game_active;
    currentFen = data.current_fen;
    detectedPieces = data.detected_pieces || [];
    boardCorners = data.board_corners;
    
    renderPosition(currentFen);
    updateDetectedPieces();
    updateBoardCorners();
}

function updateDetectedPieces() {
    const piecesList = document.getElementById('piecesList');
    if (detectedPieces && detectedPieces.length > 0) {
        piecesList.innerHTML = detectedPieces.map((piece, index) => 
            `<div class="piece-item">${index + 1}. ${piece.label || piece} (conf: ${piece.confidence || 'N/A'})</div>`
        ).join('');
    } else {
        piecesList.innerHTML = 'No pieces detected';
    }
}

function updateBoardCorners() {
    const cornersList = document.getElementById('cornersList');
    if (boardCorners && boardCorners.length > 0) {
        cornersList.innerHTML = boardCorners.map((corner, index) => 
            `<div class="corner-item">${index + 1}. (${corner.x || corner[0]}, ${corner.y || corner[1]})</div>`
        ).join('');
    } else {
        cornersList.innerHTML = 'No corners detected';
    }
}

function sendMessage(type, data = {}) {
    if (websocket && websocket.readyState === WebSocket.OPEN) {
        websocket.send(JSON.stringify({type, data}));
    } else {
        addMessage('Warning: Not connected to server');
    }
}

function addMessage(text, isError = false) {
    const messages = document.getElementById('messages');
    const div = document.createElement('div');
    div.className = isError ? 'message error-message' : 'message';
    div.textContent = `[${new Date().toLocaleTimeString()}] ${text}`;
    messages.appendChild(div);
    messages.scrollTop = messages.scrollHeight;
    
    // Keep only last 50 messages
    while (messages.children.length > 50) {
        messages.removeChild(messages.firstChild);
    }
    
    // Scroll to bottom to show new message
    setTimeout(() => {
        messages.scrollTop = messages.scrollHeight;
    }, 10);
}

// Game control functions
function startGame() {
    const userColor = prompt("Choose your color (white/black):", "white");
    if (userColor && (userColor.toLowerCase() === 'white' || userColor.toLowerCase() === 'black')) {
        sendMessage('start_game', {user_color: userColor.toLowerCase()});
        addMessage('Starting new game...');
    } else {
        addMessage('Invalid color choice. Please choose white or black.');
    }
}

function checkFrame() {
    sendMessage('check_frame');
    addMessage('Checking for new frame data...');
}

function getEngineSuggestion() {
    sendMessage('get_engine_suggestion');
    addMessage('Getting engine suggestion...');
}

function resetGame() {
    sendMessage('reset_game');
    addMessage('Resetting game...');
}

function getVisionData() {
    sendMessage('get_vision_data');
    addMessage('Refreshing vision data...');
}

function makeManualMove() {
    const moveInput = document.getElementById('manualMoveInput');
    const move = moveInput.value.trim();
    
    if (move && move.length >= 4) {
        sendMessage('manual_move', {move: move});
        addMessage(`Making manual move: ${move}`);
        moveInput.value = '';
    } else {
        addMessage('Please enter a valid move (e.g., e2e4)');
    }
}

function makeMove(move) {
    sendMessage('manual_move', {move: move});
    addMessage(`Making move: ${move}`);
    if (robotEnabled) {
        addMessage(`Robot will execute sequence for: ${move}`);
    }
}

// Robot control functions
let waypoints = {};
let robotEnabled = false;

function refreshWaypoints() {
    sendMessage('get_waypoints');
    addMessage('Refreshing waypoints...');
}

function saveCurrentWaypoint() {
    const name = prompt("Enter waypoint name:");
    if (name) {
        sendMessage('save_current_waypoint', {name: name});
        addMessage(`Saving current position as '${name}'...`);
    }
}

function moveToWaypoint(waypointName) {
    sendMessage('move_to_waypoint', {waypoint: waypointName});
    addMessage(`Moving robot to ${waypointName}...`);
}

function moveToSelectedWaypoint() {
    const select = document.getElementById('waypointSelect');
    const waypoint = select.value;
    if (waypoint) {
        moveToWaypoint(waypoint);
    } else {
        addMessage('Please select a waypoint');
    }
}

function testSequence() {
    sendMessage('test_sequence');
    addMessage('Testing robot sequence...');
}

function detectAndMove() {
    sendMessage('detect_and_move');
    addMessage('Detecting pawn and moving robot...');
}

function executePickSequence() {
    const source = prompt("Enter source square (e.g., e2):");
    if (source) {
        const target = prompt("Enter target square (e.g., e4) or press Cancel:", "");
        sendMessage('execute_pick_sequence', {
            source: source,
            target: target || null
        });
        addMessage(`Executing pick sequence: ${source} -> ${target || 'N/A'}`);
    }
}

function getCurrentPosition() {
    sendMessage('get_current_position');
    addMessage('Getting current robot position...');
}

function toggleRobotAuto() {
    const checkbox = document.getElementById('robotAutoCheckbox');
    robotEnabled = checkbox.checked;
    sendMessage('enable_robot', {enabled: robotEnabled});
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function updateWaypointList(waypointsData) {
    waypoints = waypointsData || {};
    const waypointList = document.getElementById('waypointList');
    const waypointSelect = document.getElementById('waypointSelect');
    
    waypointList.innerHTML = '';
    waypointSelect.innerHTML = '<option value="">Select waypoint...</option>';
    
    if (Object.keys(waypoints).length === 0) {
        const emptyMsg = document.createElement('p');
        emptyMsg.textContent = 'No waypoints available';
        waypointList.appendChild(emptyMsg);
        return;
    }
    
    for (const [name, joints] of Object.entries(waypoints)) {
        const item = document.createElement('div');
        item.className = 'waypoint-item';
        item.textContent = `${name}: [${joints.map(j => j.toFixed(3)).join(', ')}]`;
        item.addEventListener('click', () => moveToWaypoint(name));
        waypointList.appendChild(item);
        
        const option = document.createElement('option');
        option.value = escapeHtml(name);
        option.textContent = name;
        waypointSelect.appendChild(option);
    }
}

function updateCurrentPosition(positionData) {
    const positionDisplay = document.getElementById('positionDisplay');
    if (positionData && positionData.joints) {
        positionDisplay.textContent = `Joint Angles:\n[${positionData.joints.map(j => j.toFixed(3)).join(', ')}]`;
    } else {
        positionDisplay.textContent = 'Position data not available';
    }
}

// Initialize everything
document.addEventListener('DOMContentLoaded', function() {
    initializeBoard();
    connectWebSocket();
    
    // Add event listener for Enter key in manual move input
    document.getElementById('manualMoveInput').addEventListener('keypress', function(e) {
        if (e.key === 'Enter') {
            makeManualMove();
        }
    });
    
});
