const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
const wsUrl = `${wsProtocol}//${window.location.host}/ws/${Math.random().toString(36).substr(2, 9)}`;
let socket = null;
let map = null;
let mapImageLayer = null;
let coverageImageLayer = null;
let robotMarker = null;
let frontierMarkers = [];
let objectMarkers = [];
let mapInfo = null;
let coveragePercentage = 0;

const elements = {
    status: document.getElementById('connection-status'),
    statusText: document.querySelector('#connection-status .status-text'),
    feed: document.getElementById('camera-feed'),
    videoOverlay: document.getElementById('video-overlay'),
    input: document.getElementById('instruction-input'),
    sendBtn: document.getElementById('send-btn'),
    pauseBtn: document.getElementById('pause-btn'),
    resumeBtn: document.getElementById('resume-btn'),
    cancelBtn: document.getElementById('cancel-btn'),
    fsmDisplay: document.getElementById('fsm-display'),
    llmThoughts: document.getElementById('llm-thoughts'),
    objectList: document.getElementById('object-list'),
    objectCount: document.getElementById('object-count'),
    logContainer: document.getElementById('log-container'),
    dialogModal: document.getElementById('dialog-modal'),
    dialogQuestion: document.getElementById('dialog-question'),
    dialogInput: document.getElementById('dialog-input'),
    dialogSend: document.getElementById('dialog-send'),
    dialogCancel: document.getElementById('dialog-cancel'),
    coverageValue: document.querySelector('.coverage-value'),
    zoomIn: document.getElementById('zoom-in'),
    zoomOut: document.getElementById('zoom-out'),
    resetView: document.getElementById('reset-view'),
    armFeed: document.getElementById('arm-video-feed'),
    armVideoOverlay: document.getElementById('arm-video-overlay'),
    armStatusText: document.getElementById('arm-status-text')
};

const gasBaseValues = {
    CO2: 400,
    CH2O: 0.05,
    TVOC: 0.3,
    PM25: 35,
    CH4: 2500,
    Tem: 25,
    Hum: 60,
    SF6: 0.01
};

const gasUnits = {
    CO2: 'ppm',
    CH2O: 'mg/m³',
    TVOC: 'mg/m³',
    PM25: 'μg/m³',
    CH4: 'ppm',
    Tem: '℃',
    Hum: '%',
    SF6: 'ppm'
};

let gasValues = {};
let gasElements = {};

function initGasElements() {
    document.querySelectorAll('.gas-item').forEach(item => {
        const key = item.getAttribute('data-gas');
        gasElements[key] = {
            value: item.querySelector('.gas-value'),
            unit: item.querySelector('.gas-unit')
        };
    });
}

function updateGasDisplay(data) {
    if (!data) return;
    Object.keys(data).forEach(key => {
        if (gasElements[key]) {
            const val = data[key];
            gasValues[key] = val;
            let displayVal;
            if (key === 'Tem' || key === 'Hum') {
                displayVal = val.toFixed(1);
            } else if (key === 'CO2' || key === 'PM25' || key === 'CH4') {
                displayVal = val.toFixed(0);
            } else {
                displayVal = val.toFixed(3);
            }
            gasElements[key].value.textContent = displayVal;
        }
    });
}

function simulateGasValues() {
    const simulated = {};
    Object.keys(gasBaseValues).forEach(key => {
        const base = gasBaseValues[key];
        const variation = (Math.random() - 0.5) * 0.1;
        simulated[key] = base * (1 + variation);
    });
    updateGasDisplay(simulated);
}

const actionIcons = {
    'search': '🔍',
    'goto': '🚀',
    'explore': '🧭',
    'dialog': '💬',
    'pick': '🤏',
    'place': '📥',
    'task_complete': '✅',
    'idle': '⏳'
};

const stateIcons = {
    'idle': '⏳',
    'executing': '⚡',
    'completed': '✅',
    'failed': '❌',
    'cancelled': '🚫'
};

function initMap() {
    map = L.map('map-container', {
        center: [0, 0],
        zoom: 1,
        crs: L.CRS.Simple,
        zoomControl: false,
        attributionControl: false
    });

    map.setView([0, 0], 1);
}

function updateMap(imageData, info) {
    mapInfo = info;
    
    const bounds = [
        [0, 0],
        [info.height, info.width]
    ];

    if (mapImageLayer) {
        map.removeLayer(mapImageLayer);
    }

    const imageUrl = 'data:image/png;base64,' + imageData;
    mapImageLayer = L.imageOverlay(imageUrl, bounds).addTo(map);
    
    if (robotMarker === null) {
        map.fitBounds(bounds);
    }
}

function updateCoverage(imageData, percentage, info) {
    coveragePercentage = percentage;
    elements.coverageValue.textContent = `${(percentage * 100).toFixed(1)}%`;

    if (mapInfo) {
        const bounds = [
            [0, 0],
            [info.height, info.width]
        ];

        if (coverageImageLayer) {
            map.removeLayer(coverageImageLayer);
        }

        const imageUrl = 'data:image/png;base64,' + imageData;
        coverageImageLayer = L.imageOverlay(imageUrl, bounds, {
            opacity: 0.6
        }).addTo(map);
    }
}

function worldToPixel(x, y) {
    if (!mapInfo) return [0, 0];
    
    const pixelX = (x - mapInfo.origin_x) / mapInfo.resolution;
    const pixelY = mapInfo.height - (y - mapInfo.origin_y) / mapInfo.resolution;
    
    return [pixelY, pixelX];
}

function updateRobotPose(pose) {
    const pixelCoords = worldToPixel(pose.x, pose.y);
    
    if (robotMarker === null) {
        const robotIcon = L.divIcon({
            className: 'robot-marker',
            html: `<div style="
                width: 24px;
                height: 24px;
                background: #00d4ff;
                border-radius: 50%;
                border: 3px solid white;
                box-shadow: 0 0 15px #00d4ff;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 12px;
                transform: rotate(${pose.z || 0}deg);
            ">🤖</div>`,
            iconSize: [24, 24],
            iconAnchor: [12, 12]
        });
        robotMarker = L.marker(pixelCoords, { icon: robotIcon }).addTo(map);
    } else {
        robotMarker.setLatLng(pixelCoords);
        robotMarker._icon.querySelector('div').style.transform = `rotate(${pose.z || 0}deg)`;
    }
}

function updateFrontiers(frontiers) {
    frontierMarkers.forEach(marker => map.removeLayer(marker));
    frontierMarkers = [];

    frontiers.forEach(frontier => {
        const pixelCoords = worldToPixel(frontier.x, frontier.y);
        
        const frontierIcon = L.divIcon({
            className: 'frontier-marker',
            html: `<div style="
                width: 20px;
                height: 20px;
                background: #f59e0b;
                border-radius: 50%;
                border: 2px solid white;
                box-shadow: 0 0 10px #f59e0b;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 10px;
                font-weight: bold;
            ">${frontier.id}</div>`,
            iconSize: [20, 20],
            iconAnchor: [10, 10]
        });
        
        const marker = L.marker(pixelCoords, { icon: frontierIcon });
        if (frontier.label) {
            marker.bindTooltip(frontier.label, { permanent: false, direction: 'top' });
        }
        marker.addTo(map);
        frontierMarkers.push(marker);
    });
}

function updateSemanticObjects(objects) {
    objectMarkers.forEach(marker => map.removeLayer(marker));
    objectMarkers = [];

    if (!objects || objects.length === 0) {
        elements.objectList.innerHTML = '<div class="empty-message">尚未发现物体</div>';
        elements.objectCount.textContent = '0';
        return;
    }

    elements.objectCount.textContent = objects.length;
    
    elements.objectList.innerHTML = objects.map(obj => `
        <div class="object-item">
            <span class="object-icon">${obj.icon || '📦'}</span>
            <div class="object-info">
                <div class="object-type">${obj.type}</div>
                <div class="object-details">
                    置信度: ${(obj.confidence * 100).toFixed(0)}% | 
                    位置: (${obj.position.x.toFixed(2)}, ${obj.position.y.toFixed(2)})
                </div>
            </div>
        </div>
    `).join('');

    objects.forEach(obj => {
        const pixelCoords = worldToPixel(obj.position.x, obj.position.y);
        
        const objectIcon = L.divIcon({
            className: 'object-marker',
            html: `<div style="
                width: 22px;
                height: 22px;
                background: #10b981;
                border-radius: 6px;
                border: 2px solid white;
                box-shadow: 0 0 8px #10b981;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 12px;
            ">${obj.icon || '📦'}</div>`,
            iconSize: [22, 22],
            iconAnchor: [11, 11]
        });
        
        const marker = L.marker(pixelCoords, { icon: objectIcon });
        marker.bindTooltip(`
            <div style="padding: 8px;">
                <strong>${obj.type}</strong><br>
                置信度: ${(obj.confidence * 100).toFixed(0)}%<br>
                ID: ${obj.id}
            </div>
        `, { permanent: false, direction: 'top' });
        marker.addTo(map);
        objectMarkers.push(marker);
    });
}

let fsmHistory = [];
const maxFsmHistorySize = 50;

function updateFSM(status, action, thought) {
    let icon = stateIcons[status] || '⏳';
    let stateText = '';
    let actionText = action || '等待指令...';
    let className = 'idle';

    switch (status) {
        case 'executing':
            stateText = '执行中';
            className = 'executing';
            icon = actionIcons[action?.toLowerCase()] || '⚡';
            break;
        case 'completed':
            stateText = '已完成';
            className = 'success';
            break;
        case 'failed':
            stateText = '失败';
            className = 'failed';
            break;
        case 'cancelled':
            stateText = '已取消';
            className = 'failed';
            break;
        default:
            stateText = '空闲';
            className = 'idle';
    }

    // 检查是否需要添加新的状态（只有当状态或动作发生变化时才添加
    const lastEntry = {
        status: status,
        action: action,
        thought: thought,
        timestamp: new Date().toLocaleTimeString(),
        icon: icon,
        stateText: stateText,
        className: className
    };
    
    // 检查是否与最后一项相同，如果不同则添加到历史
    if (fsmHistory.length === 0 || 
        fsmHistory[fsmHistory.length - 1].action !== action || 
        fsmHistory[fsmHistory.length - 1].status !== status) {
        fsmHistory.push(lastEntry);
        if (fsmHistory.length > maxFsmHistorySize) {
            fsmHistory.shift();
        }
    }

    // 渲染整个历史
    elements.fsmDisplay.innerHTML = fsmHistory.map((entry, index) => `
        <div class="fsm-item ${entry.className}">
            <span class="fsm-icon">${entry.icon}</span>
            <div class="fsm-info">
                <div class="fsm-state">${entry.stateText}</div>
                <div class="fsm-action">${entry.action || '等待指令...'}</div>
                ${entry.thought ? `<div class="fsm-thought">${entry.thought}</div>` : ''}
                <div class="fsm-time">${entry.timestamp}</div>
            </div>
        </div>
    `).join('');
    
    elements.fsmDisplay.scrollTop = elements.fsmDisplay.scrollHeight;
}

function updateLLMThoughts(thoughts) {
    if (!thoughts || thoughts.length === 0) {
        elements.llmThoughts.innerHTML = '<div class="empty-message">等待 LLM 决策...</div>';
        return;
    }

    elements.llmThoughts.innerHTML = thoughts.map((t, index) => `
        <div class="thought-item">
            <div class="thought-action">${t.action || '思考'} #${thoughts.length - index}</div>
            <div class="thought-text">${t.thought}</div>
            ${t.timestamp ? `<div class="thought-time">${new Date(t.timestamp).toLocaleTimeString()}</div>` : ''}
        </div>
    `).reverse().join('');
    
    elements.llmThoughts.scrollTop = 0;
}

function addLog(type, content, cssClass = "") {
    const entry = document.createElement('div');
    entry.className = `log-entry ${cssClass ? 'log-type-' + cssClass : ''}`;
    const time = new Date().toLocaleTimeString();
    entry.innerHTML = `<span class="log-time">[${time}]</span><span class="log-tag">[${type}]</span> ${content}`;
    elements.logContainer.appendChild(entry);
    elements.logContainer.scrollTop = elements.logContainer.scrollHeight;
}

function showDialog(question) {
    elements.dialogQuestion.textContent = question;
    elements.dialogInput.value = '';
    elements.dialogModal.classList.add('active');
    elements.dialogInput.focus();
}

function hideDialog() {
    elements.dialogModal.classList.remove('active');
}

function sendDialogResponse(response) {
    fetch('/v1/user_response', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ response })
    });
    
    addLog("用户", `回复: ${response}`);
    hideDialog();
}

function updateRobotStatus(isOnline) {
    if (isOnline) {
        elements.status.className = 'status-badge status-online';
        elements.statusText.textContent = 'Web在线 | 机器人:在线';
    } else {
        elements.status.className = 'status-badge status-warning';
        elements.statusText.textContent = 'Web在线 | 机器人:离线';
    }
}

function connect() {
    socket = new WebSocket(wsUrl);

    socket.onopen = () => {
        elements.status.className = 'status-badge status-warning';
        elements.statusText.textContent = "Web在线 | 机器人:检测中";
        addLog("系统", "WebSocket 连接成功");
        initMap();
        initGasElements();
        simulateGasValues();
        setInterval(simulateGasValues, 2000);
    };

    socket.onclose = () => {
        elements.status.className = 'status-badge status-offline';
        elements.statusText.textContent = "Web离线";
        addLog("系统", "WebSocket 已断开", "error");
        setTimeout(connect, 3000);
    };

    socket.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        
        if (msg.robot_online !== undefined) {
            updateRobotStatus(msg.robot_online);
        }
        
        handleMessage(msg);
    };
}

function handleMessage(msg) {
    switch (msg.type) {
        case 'connected':
            addLog("系统", msg.message);
            break;
        case 'map_update':
            updateMap(msg.data.image, msg.data.info);
            break;
        case 'coverage_update':
            updateCoverage(msg.data.image, msg.data.percentage, msg.data.info);
            break;
        case 'frontier_update':
            updateFrontiers(msg.data.frontiers);
            break;
        case 'semantic_map':
            updateSemanticObjects(msg.data.objects);
            if (msg.data.robot_pose) {
                updateRobotPose(msg.data.robot_pose);
            }
            break;
        case 'task_status':
            updateFSM(msg.data.status, msg.data.current_action, msg.data.llm_thought);
            if (msg.data.robot_pose) {
                updateRobotPose(msg.data.robot_pose);
            }
            break;
        case 'robot_pose':
            updateRobotPose(msg.data);
            break;
        case 'llm_thoughts':
            updateLLMThoughts(msg.data.thoughts);
            break;
        case 'ask_user':
            showDialog(msg.data.message);
            break;
        case 'manual_dialog':
            if (msg.data.image) {
                elements.dialogQuestion.innerHTML = `<div style="margin-bottom:12px;"><img src="data:image/jpeg;base64,${msg.data.image}" style="max-width:100%;max-height:200px;border-radius:6px;"></div><div>${msg.data.message}</div>`;
            } else {
                elements.dialogQuestion.textContent = msg.data.message;
            }
            elements.dialogInput.value = '';
            elements.dialogModal.classList.add('active');
            elements.dialogInput.focus();
            addLog("手动Dialog", msg.data.message);
            break;
        case 'result':
            addLog("LLM", JSON.stringify(msg.data), "llm");
            break;
        case 'task_plan':
            addLog("系统", `收到任务计划: ${msg.data.goal || '未知目标'}`);
            break;
        case 'gas_update':
            updateGasDisplay(msg.data);
            break;
        case 'arm_status':
            updateArmStatus(msg.status);
            break;
        case 'heartbeat':
        case 'pong':
            break;
        default:
            addLog("系统", `收到消息: ${msg.type}`);
    }
}

function updateArmStatus(status) {
    if (elements.armStatusText) {
        elements.armStatusText.textContent = status || '等待机械臂连接...';
    }
}

elements.sendBtn.onclick = () => {
    const instruction = elements.input.value.trim();
    if (!instruction) return;

    fetch('/v1/control', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ instruction })
    });
    
    addLog("用户", `发送指令: ${instruction}`);
    elements.input.value = "";
};

elements.pauseBtn.onclick = () => {
    fetch('/v1/task/pause', { method: 'POST' });
    addLog("用户", "暂停任务");
};

elements.resumeBtn.onclick = () => {
    fetch('/v1/task/resume', { method: 'POST' });
    addLog("用户", "继续任务");
};

elements.cancelBtn.onclick = () => {
    fetch('/v1/task/cancel', { method: 'POST' });
    addLog("用户", "取消任务");
    hideDialog();
};

elements.dialogSend.onclick = () => {
    const input = elements.dialogInput.value.trim();
    if (input) {
        sendDialogResponse(input);
    }
};

elements.dialogCancel.onclick = () => {
    hideDialog();
};

elements.dialogInput.onkeypress = (e) => {
    if (e.key === 'Enter') {
        elements.dialogSend.click();
    }
};

elements.input.onkeypress = (e) => {
    if (e.key === 'Enter') {
        elements.sendBtn.click();
    }
};

elements.zoomIn.onclick = () => {
    if (map) map.zoomIn();
};

elements.zoomOut.onclick = () => {
    if (map) map.zoomOut();
};

elements.resetView.onclick = () => {
    if (map && mapInfo) {
        const bounds = [
            [0, 0],
            [mapInfo.height, mapInfo.width]
        ];
        map.fitBounds(bounds);
    }
};

// 车相机视频流
setInterval(() => {
    fetch('/v1/ros/video')
        .then(res => res.json())
        .then(data => {
            if (data.frame) {
                elements.feed.src = `data:image/jpeg;base64,${data.frame}`;
                elements.videoOverlay.style.display = 'none';
            } else {
                elements.videoOverlay.style.display = 'flex';
            }
        })
        .catch(() => {
            elements.videoOverlay.style.display = 'flex';
        });
}, 200);

// 机械臂相机视频流
setInterval(() => {
    fetch('/v1/ros/arm_video')
        .then(res => res.json())
        .then(data => {
            if (data.frame && elements.armFeed) {
                elements.armFeed.src = `data:image/jpeg;base64,${data.frame}`;
                if (elements.armVideoOverlay) {
                    elements.armVideoOverlay.style.display = 'none';
                }
            } else {
                if (elements.armVideoOverlay) {
                    elements.armVideoOverlay.style.display = 'flex';
                }
            }
        })
        .catch(() => {
            if (elements.armVideoOverlay) {
                elements.armVideoOverlay.style.display = 'flex';
            }
        });
}, 200);

// 获取机械臂状态
setInterval(() => {
    fetch('/v1/ros/arm_status')
        .then(res => res.json())
        .then(data => {
            if (data.status && elements.armStatusText) {
                elements.armStatusText.textContent = data.status;
            }
        })
        .catch(() => {
            // Silent fail
        });
}, 1000);

connect();
