const app = getApp();
const { createBackpressureGate } = require('../../utils/backpressure.js');
const {
  DEFAULT_WS_URL_PLACEHOLDER,
  DEFAULT_RECONNECT_BASE_DELAY_MS,
  DEFAULT_RECONNECT_MAX_DELAY_MS,
  resolveSocketUrl,
  createReconnectScheduler
} = require('../../utils/realtime-socket.js');

// 单帧在途超时：超时未收到服务端 result/error 时自动熔断，避免死锁
const FRAME_IN_FLIGHT_TIMEOUT_MS = 3000;

// 完成帧率口径：最近 1000ms 内成功 result 回包的本地到达条数（帧/秒）。
const COMPLETED_RESULT_WINDOW_MS = 1000;

// WebSocket 断连后的指数退避重连参数（1s -> 2s -> 4s -> 8s -> 15s 上限）
const RECONNECT_BASE_DELAY_MS = DEFAULT_RECONNECT_BASE_DELAY_MS;
const RECONNECT_MAX_DELAY_MS = DEFAULT_RECONNECT_MAX_DELAY_MS;

const CLASS_COLOR_MAP = {
  mask: '#22c55e',            // R_mask: 正确佩戴 -> 绿色
  r_mask: '#22c55e',
  incorrect_mask: '#f59e0b',  // W_mask: 佩戴不规范 -> 琥珀色
  w_mask: '#f59e0b',
  no_mask: '#ef4444',         // N_mask: 未佩戴 -> 红色
  n_mask: '#ef4444'
};
const UNKNOWN_CLASS_COLOR = '#d1d5db';

function _normalizeClassName(className) {
  return String(className == null ? '' : className)
    .trim()
    .toLowerCase()
    .replace(/[\s-]+/g, '_');
}

function _readStoredApiBaseUrl() {
  try {
    if (typeof wx !== 'undefined' && typeof wx.getStorageSync === 'function') {
      const stored = wx.getStorageSync('apiBaseUrl');
      return typeof stored === 'string' ? stored.trim() : '';
    }
  } catch (err) {
    console.warn('[realtime] 读取本地 apiBaseUrl 失败', err);
  }
  return '';
}

function _readStoredApiKey() {
  try {
    if (typeof wx !== 'undefined' && typeof wx.getStorageSync === 'function') {
      const stored = wx.getStorageSync('apiKey');
      return typeof stored === 'string' ? stored.trim() : '';
    }
  } catch (err) {
    console.warn('[realtime] 读取本地 apiKey 失败', err);
  }
  return '';
}

function _validateSocketUrl(raw) {
  if (typeof raw !== 'string') {
    return { valid: false, url: '', error: '请输入有效的 ws:// 或 wss:// 服务地址' };
  }
  const trimmed = raw.trim();
  if (!trimmed) {
    return { valid: false, url: '', error: '服务地址不能为空' };
  }
  if (/\s/.test(trimmed)) {
    return { valid: false, url: '', error: '服务地址不能包含空白字符' };
  }
  const schemeMatch = trimmed.match(/^(wss?):\/\/(.*)$/i);
  if (!schemeMatch) {
    return { valid: false, url: '', error: '服务地址必须以 ws:// 或 wss:// 开头' };
  }
  const scheme = schemeMatch[1].toLowerCase();
  const rest = schemeMatch[2];
  const slashIdx = rest.search(/[/?#]/);
  const authority = slashIdx === -1 ? rest : rest.slice(0, slashIdx);
  const suffix = slashIdx === -1 ? '' : rest.slice(slashIdx);
  if (!authority || authority.indexOf('@') !== -1) {
    return { valid: false, url: '', error: '服务地址缺少有效主机名' };
  }
  let host = authority;
  let portStr = '';
  if (authority.startsWith('[')) {
    const closeBracket = authority.indexOf(']');
    if (closeBracket <= 1) {
      return { valid: false, url: '', error: 'IPv6 主机格式无效' };
    }
    host = authority.slice(1, closeBracket);
    const afterBracket = authority.slice(closeBracket + 1);
    if (afterBracket) {
      if (!/^:\d+$/.test(afterBracket)) {
        return { valid: false, url: '', error: '端口号格式无效' };
      }
      portStr = afterBracket.slice(1);
    }
  } else {
    const colonIdx = authority.indexOf(':');
    if (colonIdx !== -1) {
      if (authority.indexOf(':', colonIdx + 1) !== -1) {
        return { valid: false, url: '', error: '主机或端口格式无效' };
      }
      host = authority.slice(0, colonIdx);
      portStr = authority.slice(colonIdx + 1);
      if (!/^\d+$/.test(portStr)) {
        return { valid: false, url: '', error: '端口号必须为数字' };
      }
    }
  }
  if (!host) {
    return { valid: false, url: '', error: '服务地址缺少主机名' };
  }
  if (host.toUpperCase() === 'YOUR_SERVER_IP') {
    return { valid: false, url: '', error: '请将 YOUR_SERVER_IP 替换为真实服务器地址' };
  }
  if (portStr) {
    const port = Number(portStr);
    if (!isFinite(port) || port < 1 || port > 65535) {
      return { valid: false, url: '', error: '端口号需在 1-65535 之间' };
    }
  }
  return { valid: true, url: scheme + '://' + authority + suffix, error: '' };
}

function _resolveSocketTarget() {
  const currentApp = app || (typeof getApp === 'function' ? getApp() : null);
  const appUrl = currentApp && currentApp.globalData ? currentApp.globalData.apiBaseUrl : '';
  return resolveSocketUrl({
    storedUrl: _readStoredApiBaseUrl(),
    appUrl,
    placeholder: DEFAULT_WS_URL_PLACEHOLDER
  });
}

function _resolveSocketUrl() {
  return _resolveSocketTarget().url;
}

Page({
  data: {
    devicePosition: "front",
    flashMode: "off",
    connected: false,
    streaming: false,
    needsConfig: false,
    serverUrl: "",
    showConfigPanel: false,
    configUrlInput: "",
    configApiKeyInput: "",
    configError: "",
    stats: {
      fps: 0,
      detectionCount: 0,
      // 背压观测值（WXML 只读取 fps/detectionCount，扩展字段安全）
      droppedFrames: 0,
      timedOutUnlocks: 0
    }
  },
  onReady() {
    console.log('[onReady] Page ready, waiting for layout...');
    this._unloading = false;
    this._hidden = false;
    this._initialized = false;
    this._socketOpen = false;
    
    // Dr. Chen: 增加 500ms 延时，解决真机 Canvas 节点未就绪的问题
    // 保存定时器句柄，onUnload 时清除，避免卸载后回调继续初始化/连接。
    this.readyTimer = setTimeout(() => {
      this.readyTimer = null;
      if (this._unloading) {
        console.log('[onReady] Page is unloading, skip delayed initialization.');
        return;
      }
      this.cameraContext = wx.createCameraContext();
      this.lastFrameTs = 0;
      this.framesSent = 0;
      this.overlayReady = false;
      this.encoderReady = false;
      this.canvasReady = false;
      // 帧级背压：同一时刻只允许一帧在途
      this.backpressureGate = createBackpressureGate({
        timeoutMs: FRAME_IN_FLIGHT_TIMEOUT_MS
      });
      this.frameWatchdog = null;
      
      // 初始化 Canvas
      this._initOverlayCanvas();
      this._initEncoderCanvas();
      
      this._initialized = true;
      // 连接 Socket
      if (!this._hidden) {
        this._connectSocket();
      }
      
      console.log('[onReady] Initialization triggered after delay.');
      
      // Dr. Chen: 尝试自动启动流 (可选，方便调试)
      // this._startStreaming(); 
    }, 500);
  },
  onShow() {
    this._hidden = false;
    if (this._unloading) return;
    if (this._initialized === true && !this.socket) {
      const target = _resolveSocketTarget();
      if (target.source !== 'placeholder') {
        this._connectSocket();
      } else {
        this.setData({ connected: false, needsConfig: true, serverUrl: '' });
      }
    }
  },
  onHide() {
    this._hidden = true;
    this._stopStreaming();
    this._closeSocket();
  },
  onUnload() {
    this._unloading = true;
    this._initialized = false;
    if (this.readyTimer) {
      clearTimeout(this.readyTimer);
      this.readyTimer = null;
    }
    this._resetReconnectBackoff();
    this._resetBackpressure('unload');
    this._stopStreaming();
    this._closeSocket();
  },
  _initOverlayCanvas() {
    wx.createSelectorQuery()
      .in(this)
      .select("#overlay")
      .fields({ node: true, size: true })
      .exec(res => {
        if (!res || !res[0]) return;
        const { node, width, height } = res[0];
        this.overlayCanvasNode = node;
        this.overlayCtx = node.getContext("2d");
        node.width = width;
        node.height = height;
        this.overlayReady = true;
        this.canvasReady = true;
      });
  },
  _initEncoderCanvas() {
    wx.createSelectorQuery()
      .in(this)
      .select("#frameEncoder")
      .fields({ node: true })
      .exec(res => {
        if (!res || !res[0]) return;
        const { node } = res[0];
        this.encoderCanvasNode = node;
        this.encoderCtx = node.getContext("2d");
        this.encoderReady = true;
      });
  },
  _getReconnectScheduler() {
    if (!this._reconnectScheduler) {
      this._reconnectScheduler = createReconnectScheduler({
        baseDelayMs: RECONNECT_BASE_DELAY_MS,
        maxDelayMs: RECONNECT_MAX_DELAY_MS,
        setTimer: (fn, ms) => setTimeout(fn, ms),
        clearTimer: handle => clearTimeout(handle)
      });
    }
    return this._reconnectScheduler;
  },
  _clearReconnectTimer() {
    if (this._reconnectScheduler) {
      this._reconnectScheduler.cancel();
    }
  },
  _resetReconnectBackoff() {
    if (this._reconnectScheduler) {
      this._reconnectScheduler.reset();
    }
  },
  _scheduleReconnect(reason) {
    if (this._unloading || this._hidden || this.socket) return;
    const scheduler = this._getReconnectScheduler();
    const result = scheduler.schedule(() => {
      if (this._unloading || this._hidden || this.socket) return;
      this._connectSocket();
    });
    if (result.scheduled) {
      console.log(
        `[realtime] Socket disconnected (${reason}), retrying in ${result.delayMs}ms (attempt #${result.attempt})`
      );
    }
  },
  _validateSocketUrl(raw) {
    return _validateSocketUrl(raw);
  },
  _isSocketOpen() {
    return Boolean(
      this.socket &&
      this._socketOpen &&
      (typeof this.socket.readyState !== 'number' || this.socket.readyState === 1)
    );
  },
  toggleConfigPanel() {
    if (this.data.showConfigPanel) {
      this.closeConfigPanel();
      return;
    }
    const target = _resolveSocketTarget();
    this.setData({
      showConfigPanel: true,
      configUrlInput: target.source === 'placeholder' ? '' : target.url,
      configApiKeyInput: _readStoredApiKey(),
      configError: ''
    });
  },
  closeConfigPanel() {
    this.setData({
      showConfigPanel: false,
      configError: ''
    });
  },
  handleConfigUrlInput(evt) {
    const value = evt && evt.detail && typeof evt.detail.value === 'string'
      ? evt.detail.value
      : '';
    this.setData({
      configUrlInput: value,
      configError: ''
    });
  },
  handleConfigApiKeyInput(evt) {
    const value = evt && evt.detail && typeof evt.detail.value === 'string'
      ? evt.detail.value
      : '';
    this.setData({
      configApiKeyInput: value
    });
  },
  saveServerConfig() {
    const check = _validateSocketUrl(this.data.configUrlInput);
    if (!check.valid) {
      this.setData({ configError: check.error });
      if (typeof wx !== 'undefined' && typeof wx.showToast === 'function') {
        wx.showToast({
          title: check.error,
          icon: 'none'
        });
      }
      return false;
    }
    const trimmedKey = typeof this.data.configApiKeyInput === 'string'
      ? this.data.configApiKeyInput.trim()
      : '';
    try {
      if (typeof wx !== 'undefined' && typeof wx.setStorageSync === 'function') {
        wx.setStorageSync('apiBaseUrl', check.url);
        if (trimmedKey) {
          wx.setStorageSync('apiKey', trimmedKey);
        } else if (typeof wx.removeStorageSync === 'function') {
          wx.removeStorageSync('apiKey');
        } else {
          wx.setStorageSync('apiKey', '');
        }
      }
    } catch (err) {
      console.warn('[realtime] 保存本地服务配置失败', err);
      this.setData({ configError: '保存配置失败，请重试' });
      return false;
    }
    this.setData({
      serverUrl: check.url,
      needsConfig: false,
      showConfigPanel: false,
      configUrlInput: check.url,
      configApiKeyInput: trimmedKey,
      configError: ''
    });
    this._closeSocket();
    this._connectSocket();
    if (typeof wx !== 'undefined' && typeof wx.showToast === 'function') {
      wx.showToast({
        title: '配置已保存',
        icon: 'success'
      });
    }
    return true;
  },
  // 建立 WebSocket / 注册事件（连接、消息回调）
  _connectSocket() {
    if (this._unloading || this._hidden || this.socket) return;
    this._clearReconnectTimer();
    // 重连从干净的背压状态开始
    this._resetBackpressure('connect');
    this._resetFpsWindow();
    const target = _resolveSocketTarget();
    if (target.source === 'placeholder') {
      console.warn(
        '[realtime] 未配置 WebSocket 服务地址，已跳过占位地址 ' +
        target.url +
        ' 连接。请点击「配置服务」填写 ws:// 或 wss:// 服务地址。'
      );
      this._socketOpen = false;
      this.setData({ connected: false, needsConfig: true, serverUrl: '' });
      return;
    }
    this._socketOpen = false;
    this.setData({ needsConfig: false, serverUrl: target.url });
    const apiKey = _readStoredApiKey();
    const connectOptions = { url: target.url };
    if (apiKey) {
      connectOptions.header = { 'X-API-Key': apiKey };
    }
    const socket = wx.connectSocket(connectOptions);
    this.socket = socket;
    socket.onOpen(() => {
      if (this._unloading || this.socket !== socket) return;
      this._socketOpen = true;
      this._resetReconnectBackoff();
      this.setData({ connected: true });
    });
    socket.onClose(() => {
      if (this.socket !== socket) return;
      this._socketOpen = false;
      this._resetBackpressure('socket-close');
      this._resetFpsWindow();
      this.setData({ connected: false });
      this.socket = null;
      this._scheduleReconnect('socket-close');
    });
    socket.onError(() => {
      if (this.socket !== socket) return;
      this._socketOpen = false;
      this._resetBackpressure('socket-error');
      this._resetFpsWindow();
      this.setData({ connected: false });
      // socket 已不可用：清空引用，避免 _sendFrame 继续向坏连接发送。
      this.socket = null;
      this._scheduleReconnect('socket-error');
    });
    socket.onMessage(evt => {
      if (this._unloading || this.socket !== socket) return;
      try {
        const payload = JSON.parse(evt.data);
        const responseType = payload && payload.type;
        if (responseType === 'result' || responseType === 'error') {
          this._releaseFrameLock();
        }
        
        // Dr. Chen 修正：把整个 payload 传进去，而不仅是 detections
        this._renderDetections(payload); 
        
        const snapshot = this.backpressureGate
          ? this.backpressureGate.snapshot()
          : null;
        const detectionCount = responseType === 'error'
          ? this.data.stats.detectionCount
          : (payload.detections || []).length;
        const fps = responseType === 'result'
          ? this._recordCompletedResult()
          : this.data.stats.fps;
        this.setData({
          stats: {
            fps,
            detectionCount,
            droppedFrames: snapshot
              ? snapshot.droppedFrames
              : (this.data.stats.droppedFrames || 0),
            timedOutUnlocks: snapshot
              ? snapshot.timedOutUnlocks
              : (this.data.stats.timedOutUnlocks || 0)
          }
        });
      } catch (err) {
        console.warn("Invalid detection payload", err);
        // 解析失败也必须释放锁，否则该帧会一直占住背压闸门。
        this._releaseFrameLock();
      }
    });
  },
  _closeSocket() {
    this._resetReconnectBackoff();
    this._resetBackpressure('close-socket');
    this._resetFpsWindow();
    this._socketOpen = false;
    if (this.socket) {
      const socket = this.socket;
      this.socket = null;
      socket.close();
    }
    this.setData({ connected: false });
  },
  //接收后端 payload 并按后端 image_shape 缩放绘制（_renderDetections）
  _renderDetections(payload) {
    if (!payload || typeof payload !== 'object') return;
    // 错误帧只更新统计，不清空上一帧的有效检测框（例如 PAYLOAD_TOO_LARGE）。
    if (payload.type === 'error') return;

    const detections = payload.detections || [];
    const imageShape = payload.image_shape || [853, 480]; // 默认防错 [高, 宽]
    
    if (!this.overlayReady || !this.overlayCtx || !this.overlayCanvasNode) return;
    
    const ctx = this.overlayCtx;
    const canvas = this.overlayCanvasNode;
    
    // 1. 获取比例因子
    // imageShape 来自后端 Python (H, W, C)，所以 0是高，1是宽
    const frameHeight = Number(imageShape[0]) || canvas.height || 1;
    const frameWidth = Number(imageShape[1]) || canvas.width || 1;
    
    const scaleX = canvas.width / frameWidth;
    const scaleY = canvas.height / frameHeight;

    // 2. 清空画布
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    // 3. 绘制
    detections.forEach(item => {
      // 获取原始坐标
      const bbox = Array.isArray(item && item.bbox) ? item.bbox : [];
      if (bbox.length < 4) return;
      let [x1, y1, x2, y2] = bbox;
      
      // 执行缩放 (关键步骤！)
      x1 = x1 * scaleX;
      y1 = y1 * scaleY;
      x2 = x2 * scaleX;
      y2 = y2 * scaleY;
      
      const width = x2 - x1;
      const height = y2 - y1;
      if (!isFinite(width) || !isFinite(height) || width <= 0 || height <= 0) return;

      // 根据类别选择颜色；同时兼容后端 "mask"/"incorrect_mask"/"no_mask"
      // 与旧版 "R_mask"/"W_mask"/"N_mask" 两套命名。
      const normalizedClass = _normalizeClassName(item.class_name);
      const color = CLASS_COLOR_MAP[normalizedClass] || UNKNOWN_CLASS_COLOR;
      const displayName = item.class_name || 'unknown';
      const confidence = typeof item.confidence === 'number' ? item.confidence : 0;

      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.font = "16px sans-serif";
      
      // 画框
      ctx.strokeRect(x1, y1, width, height);
      
      // 画标签背景
      const label = `${displayName} ${confidence.toFixed(2)}`;
      const textWidth = ctx.measureText(label).width + 8;
      const labelY = Math.max(0, y1 - 20);
      ctx.fillStyle = color;
      ctx.fillRect(x1, labelY, textWidth, 20);
      
      // 画文字
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, x1 + 4, labelY + 14);
    });
  },
  toggleStreaming() {
    console.log('[toggleStreaming] Current streaming state:', this.data.streaming);
    console.log('[toggleStreaming] CameraContext:', this.cameraContext);
    console.log('[toggleStreaming] Canvas ready:', this.canvasReady);
    console.log('[toggleStreaming] Socket state:', this.socket ? this.socket.readyState : 'no socket');
    
    if (this.data.streaming) {
      this._stopStreaming();
    } else {
      this._startStreaming();
    }
  },
  _startStreaming() {
    console.log('[_startStreaming] Attempting to start streaming...');
    if (this.data.streaming) {
      console.log('[_startStreaming] Already streaming, skipping');
      return;
    }
    const target = _resolveSocketTarget();
    if (target.source === 'placeholder' && !this.socket) {
      this.setData({
        connected: false,
        needsConfig: true,
        serverUrl: '',
        showConfigPanel: true,
        configUrlInput: '',
        configApiKeyInput: _readStoredApiKey(),
        configError: ''
      });
      wx.showToast({
        title: '请先配置服务地址',
        icon: 'none'
      });
      return;
    }
    if (!this.cameraContext) {
      console.error('[_startStreaming] No camera context available');
      wx.showToast({
        title: '摄像头未初始化',
        icon: 'error'
      });
      return;
    }
    if (!this.socket && !this._unloading) {
      console.log('[_startStreaming] Socket disconnected, reconnecting...');
      this._connectSocket();
    }
    if (!this.overlayReady) {
      console.warn('[_startStreaming] Overlay canvas not ready, reinitializing...');
      this._initOverlayCanvas();
    }
    //相机按帧抽取并触发发送（onCameraFrame 调用处）
    console.log('[_startStreaming] Setting up camera frame listener...');
    this.listener = this.cameraContext.onCameraFrame(frame => {
      const now = Date.now();
      const interval = 1000 / (app?.globalData?.frameRate || 5);
      if (now - this.lastFrameTs < interval) return;
      this.lastFrameTs = now;
      console.log('[Frame] Captured at', now, 'size:', frame.width, 'x', frame.height);
      this._sendFrame(frame);
    });
    
    this.listener.start({
      success: () => {
        console.log('[_startStreaming] Listener started successfully');
        this.setData({ streaming: true });
        wx.showToast({
          title: '检测已启动',
          icon: 'success'
        });
      },
      fail: (err) => {
        console.error('[_startStreaming] Failed to start listener:', err);
        wx.showToast({
          title: '启动失败: ' + (err.errMsg || '未知错误'),
          icon: 'error',
          duration: 3000
        });
      }
    });
  },
  _stopStreaming() {
    this._resetBackpressure('stop-streaming');
    this._resetFpsWindow();
    if (this.listener) {
      this.listener.stop();
      this.listener = null;
    }
    this.setData({ streaming: false });
  },
  // 记录一次成功 result 的本地到达时间，返回 [now - 1000ms, now] 闭区间
  // 内的完成次数，作为 stats.fps（每秒完成帧数）。不使用推理耗时或 payload.fps。
  _recordCompletedResult() {
    const now = typeof this._clock === 'function' ? this._clock() : Date.now();
    const windowStart = now - COMPLETED_RESULT_WINDOW_MS;
    const recent = Array.isArray(this._completedResultTimestamps)
      ? this._completedResultTimestamps
      : [];
    const withinWindow = recent.filter(timestamp => timestamp >= windowStart && timestamp <= now);
    withinWindow.push(now);
    this._completedResultTimestamps = withinWindow;
    return withinWindow.length;
  },
  // 新会话或停止流时丢弃旧完成时间戳，并把旧会话 FPS 归零。
  _resetFpsWindow() {
    this._completedResultTimestamps = [];
    if (this.data.stats.fps !== 0) {
      this.setData({
        stats: Object.assign({}, this.data.stats, { fps: 0 })
      });
    }
  },
  // 清理当前在途帧的 watchdog 定时器
  _clearFrameWatchdog() {
    if (this.frameWatchdog) {
      clearTimeout(this.frameWatchdog);
      this.frameWatchdog = null;
    }
  },
  // 正常释放锁（收到 result/error，或编码/发送失败自愈）
  _releaseFrameLock() {
    this._clearFrameWatchdog();
    if (this.backpressureGate) {
      this.backpressureGate.release();
    }
  },
  // 无条件复位（断连/重连/停止/卸载），避免锁与定时器泄漏
  _resetBackpressure(reason) {
    this._clearFrameWatchdog();
    if (this.backpressureGate) {
      this.backpressureGate.reset(reason);
    }
  },
  // 每次成功获取锁后挂一个 watchdog；epoch 令牌防止旧定时器解锁新请求
  _armFrameWatchdog() {
    this._clearFrameWatchdog();
    const gate = this.backpressureGate;
    if (!gate) return;
    const epochToken = gate.getEpoch();
    this.frameWatchdog = setTimeout(() => {
      this.frameWatchdog = null;
      if (!this.backpressureGate) return;
      if (this.backpressureGate.sweep(Date.now(), epochToken)) {
        console.warn('[Backpressure] in-flight frame timed out, lock auto-fused');
        this._syncBackpressureStats();
      }
    }, FRAME_IN_FLIGHT_TIMEOUT_MS);
  },
  // 把 gate 计数同步到 stats（WXML 未改，仅多出未渲染的字段）
  _syncBackpressureStats() {
    const gate = this.backpressureGate;
    if (!gate) return;
    const snapshot = gate.snapshot();
    this.setData({
      stats: {
        fps: this.data.stats.fps,
        detectionCount: this.data.stats.detectionCount,
        droppedFrames: snapshot.droppedFrames,
        timedOutUnlocks: snapshot.timedOutUnlocks
      }
    });
  },
  //将帧编码为 dataURL 并发送到后端（_sendFrame）：
  _sendFrame(frame) {
    if (!this._isSocketOpen()) return;
    const gate = this.backpressureGate;
    if (!gate) return;
    // 在途背压：上一帧结果未返回前直接丢弃本帧，绝不编码/入队 base64
    if (!gate.tryAcquire()) {
      this._syncBackpressureStats();
      return;
    }
    if (!this.encoderReady || !this.encoderCanvasNode || !this.encoderCtx) {
      console.warn('[_sendFrame] Encoder canvas not ready, attempting reinitialization');
      this._initEncoderCanvas();
      this._releaseFrameLock();
      return;
    }

    // 当前帧的 epoch：异步 send fail 回调只在仍持有同一帧锁时释放。
    const epochToken = gate.getEpoch();
    let sendFailureHandled = false;
    const handleSendFailure = err => {
      if (sendFailureHandled) return;
      sendFailureHandled = true;
      console.error('[_sendFrame] socket.send failed', err);
      if (this.backpressureGate && this.backpressureGate.getEpoch() === epochToken) {
        this._releaseFrameLock();
      }
    };

    try {
      const { width, height, data } = frame;
      const canvas = this.encoderCanvasNode;
      canvas.width = width;
      canvas.height = height;
      const ctx = this.encoderCtx;
      const clamped = new Uint8ClampedArray(data);
      let imageData;
      if (typeof ImageData === 'function') {
        imageData = new ImageData(clamped, width, height);
      } else if (ctx && typeof ctx.createImageData === 'function') {
        imageData = ctx.createImageData(width, height);
        imageData.data.set(clamped);
      } else {
        throw new Error('当前环境不支持 ImageData');
      }
      ctx.putImageData(imageData, 0, 0);
      
      // Dr. Chen 修正：toDataURL 是同步方法，直接获取返回值
      // 第一个参数是图片格式，第二个是质量(0-1)
      const dataUrl = canvas.toDataURL('image/jpeg', 0.8);
      if (!dataUrl || dataUrl.length <= 100) {
        throw new Error('Frame encoding failed: empty data URL');
      }

      // 编码期间 socket 可能已关闭，先确认再发送
      if (!this._isSocketOpen()) {
        this._releaseFrameLock();
        return;
      }

      try {
        this.socket.send({
          data: JSON.stringify({
            type: "frame",
            payload: dataUrl
          }),
          // 发送失败（连接已断开/底层错误）立即释放锁，不等 watchdog。
          fail: handleSendFailure
        });
      } catch (err) {
        handleSendFailure(err);
        return;
      }

      // 如果 fail 回调同步触发，锁已经释放，不能再挂 watchdog。
      if (this.backpressureGate && this.backpressureGate.getEpoch() === epochToken) {
        // 发送成功后继续持锁，等待 result/error 或 watchdog 熔断
        this._armFrameWatchdog();
      }
    } catch (err) {
      // 编码链（canvas 尺寸 / ImageData / putImageData / toDataURL）任一步失败
      // 都必须释放锁，否则背压闸门会永久卡死。
      console.error('[_sendFrame] frame encoding failed', err);
      this._releaseFrameLock();
    }
  },
  switchCamera() {
    const next = this.data.devicePosition === "front" ? "back" : "front";
    this.setData({ devicePosition: next });
  },
  handleCameraError(evt) {
    console.error("Camera error", evt.detail);
    wx.showToast({
      title: "摄像头不可用",
      icon: "error"
    });
  },
  handleCameraStop() {
    this._stopStreaming();
  }
});


