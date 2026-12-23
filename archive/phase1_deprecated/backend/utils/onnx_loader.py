import threading
import onnxruntime as ort
import os

class ModelLoader:
    _instance = None
    _lock = threading.Lock()  # 互斥锁确保线程安全

    def __new__(cls):
        """双重检查锁定 (Double-Checked Locking) 确保单例唯一性"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(ModelLoader, cls).__new__(cls)
                    # 惰性初始化：仅在首次调用时加载 ONNX 模型
                    # 使用绝对路径以确保稳定性
                    model_path = r"runs/yolov11_mask_custom_test/custom/weights/best.onnx"
                    if not os.path.exists(model_path):
                         # Fallback if running from a different root or file missing
                         print(f"⚠️ Warning: Model not found at {model_path}")
                         model_path = "yolo11n.onnx"

                    try:
                        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
                        if 'CUDAExecutionProvider' not in ort.get_available_providers():
                            providers = ['CPUExecutionProvider']
                            
                        cls._instance.session = ort.InferenceSession(
                            model_path, 
                            providers=providers
                        )
                        print(f"✅ Singleton Model Loaded: {model_path}")
                    except Exception as e:
                        print(f"❌ Model Load Error: {e}")
                        cls._instance.session = None

        return cls._instance

    def get_session(self):
        return self.session
