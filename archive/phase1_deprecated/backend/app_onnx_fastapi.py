from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import onnxruntime as ort
from PIL import Image
import io
import json
from backend.utils.onnx_loader import ModelLoader

app = FastAPI()

# 允许跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === 1. 模型加载 (Service Layer) ===
# 对应论文代码片段 4-3：线程安全的单例模型加载器调用
try:
    loader_instance = ModelLoader()
    session = loader_instance.session
    if session:
        input_name = session.get_inputs()[0].name
        print(f"✅ Service: Model Service Initialized (Singleton)")
    else:
        input_name = None
        print("❌ Service: Model Service Initialization Failed")
except Exception as e:
    print(f"❌ Critical Error in Model Loading: {e}")
    session = None
    input_name = None 

# 类别定义 (Data Layer)
CLASS_NAMES = ['R_mask', 'W_mask', 'N_mask']

# === 2. 核心算法工具函数 ===

def preprocess_image(image_bytes):
    """
    图像预处理：Binary Bytes -> Normalized Tensor
    """
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    orig_shape = img.size # (W, H)
    img = img.resize((640, 640))
    img_np = np.array(img).astype(np.float32)
    img_np = img_np / 255.0 
    img_np = np.transpose(img_np, (2, 0, 1)) # HWC -> CHW
    img_np = np.expand_dims(img_np, axis=0)  # Batch dim
    return img_np, orig_shape

def nms_cpu(boxes, scores, iou_threshold=0.45):
    """
    非极大值抑制 (NMS) 的 NumPy 实现 (CPU Executed)
    """
    x1 = boxes[:, 0] - boxes[:, 2] / 2
    y1 = boxes[:, 1] - boxes[:, 3] / 2
    x2 = boxes[:, 0] + boxes[:, 2] / 2
    y2 = boxes[:, 1] + boxes[:, 3] / 2

    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)

        inds = np.where(ovr <= iou_threshold)[0]
        order = order[inds + 1]

    return keep

def run_inference(image_tensor, conf_threshold=0.25):
    """
    基于 ONNX Runtime 的异构推理
    1. GPU/CPU: 执行静态图推理
    2. CPU: 数据维度转换与 NMS
    """
    # 1. Inference (GPU if available, else CPU)
    # inputs: [1, 3, 640, 640] -> outputs: [1, 7, 8400]
    ort_inputs = {session.get_inputs()[0].name: image_tensor}
    outputs = session.run(None, ort_inputs)[0] 
    
    # 2. Transpose: [1, 7, 8400] -> [8400, 7]
    prediction = np.transpose(outputs[0], (1, 0))

    # 3. Filtering
    scores = np.max(prediction[:, 4:], axis=1)
    mask = scores > conf_threshold
    filtered_prediction = prediction[mask]
    filtered_scores = scores[mask]
    
    if len(filtered_prediction) == 0:
        return [], [], []

    boxes = filtered_prediction[:, :4]
    class_ids = np.argmax(filtered_prediction[:, 4:], axis=1)

    # 4. CPU NMS
    keep = nms_cpu(boxes, filtered_scores)
    
    final_boxes = boxes[keep]
    final_scores = filtered_scores[keep]
    final_class_ids = class_ids[keep]

    return final_boxes, final_scores, final_class_ids

def post_process_json(boxes, scores, class_ids, orig_shape=(640,640)):
    """
    Format results to JSON
    """
    results = []
    for box, score, cls_id in zip(boxes, scores, class_ids):
        cls_name = CLASS_NAMES[int(cls_id)] if int(cls_id) < len(CLASS_NAMES) else str(cls_id)
        results.append({
            "bbox": box.tolist(), 
            "score": float(score),
            "class_id": int(cls_id),
            "class_name": cls_name
        })
    return results

# === 3. 接口层 (Presentation/Communication Layer) ===

@app.websocket("/ws/detect")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket 端点：处理实时视频流
    """
    await websocket.accept()
    print("🔌 Client Connected")
    
    try:
        while True:
            # 1. Receive Binary Frame (Communication Layer)
            # 对应论文：直接操作 ArrayBuffer 二进制数据流
            data = await websocket.receive_bytes()
            
            # 2. Preprocessing
            if session:
                input_tensor, orig_shape = preprocess_image(data)
                
                # 3. Inference & NMS (Heterogeneous Computing)
                # 对应论文代码片段 4-4：异构推理与后处理
                boxes, scores, class_ids = run_inference(input_tensor)
                
                # 4. JSON Formatting (Presentation Layer)
                detections = post_process_json(boxes, scores, class_ids, orig_shape)
                
                # 5. Return JSON
                await websocket.send_json({
                    "status": "success", 
                    "detections": detections
                })
            else:
                await websocket.send_json({"status": "error", "message": "Model not loaded"})

    except WebSocketDisconnect:
        print("🔌 Client Disconnected")
    except Exception as e:
        print(f"⚠️ Error: {e}")
        try:
            await websocket.close()
        except:
            pass

@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": session is not None}
