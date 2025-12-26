"""
CPU-Only Inference Module

Provides ONNX Runtime CPU inference with Pillow-based preprocessing.
Replaces DALI + Triton for disaster recovery scenarios.
"""

import io
import logging
from typing import Optional, Tuple
from pathlib import Path

import numpy as np
from PIL import Image
import onnxruntime as ort

logger = logging.getLogger("cpu_inference")


class CPUInferenceEngine:
    """CPU-based inference engine using ONNX Runtime."""
    
    def __init__(
        self,
        model_path: str,
        target_size: Tuple[int, int] = (640, 640),
        conf_threshold: float = 0.25,
        pad_value: int = 114,
    ):
        """
        Initialize the CPU inference engine.
        
        Args:
            model_path: Path to the ONNX model file
            target_size: Target image size (height, width)
            conf_threshold: Confidence threshold for detection
            pad_value: Padding value for letterbox resize
        """
        self.model_path = model_path
        self.target_size = target_size
        self.conf_threshold = conf_threshold
        self.pad_value = pad_value
        
        self.session: Optional[ort.InferenceSession] = None
        self.input_name: Optional[str] = None
        self.output_name: Optional[str] = None
        self._loaded = False
        
    def load(self) -> bool:
        """Load the ONNX model."""
        try:
            if not Path(self.model_path).exists():
                logger.error(f"Model file not found: {self.model_path}")
                return False
            
            # Configure ONNX Runtime for CPU only
            # 使用所有可用 CPU 核心以最大化性能
            # Docker 需要配置 security_opt: seccomp:unconfined 以允许创建线程
            import os
            num_threads = os.cpu_count() or 4
            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = num_threads
            sess_options.inter_op_num_threads = num_threads
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            
            self.session = ort.InferenceSession(
                self.model_path,
                sess_options,
                providers=['CPUExecutionProvider']
            )
            
            # Get input/output names
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            
            self._loaded = True
            logger.info(f"Model loaded successfully: {self.model_path}")
            logger.info(f"  Input: {self.input_name}, Output: {self.output_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self._loaded = False
            return False
    
    def unload(self) -> bool:
        """Unload the model to free memory."""
        if self.session is not None:
            del self.session
            self.session = None
            self._loaded = False
            logger.info("Model unloaded")
        return True
    
    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._loaded and self.session is not None
    
    def get_model_info(self) -> dict:
        """Get model metadata."""
        if not self.is_loaded:
            return {"loaded": False}
        
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        
        return {
            "loaded": True,
            "path": str(self.model_path),
            "inputs": [
                {"name": inp.name, "shape": inp.shape, "type": inp.type}
                for inp in inputs
            ],
            "outputs": [
                {"name": out.name, "shape": out.shape, "type": out.type}
                for out in outputs
            ],
            "providers": self.session.get_providers(),
        }
    
    def preprocess(self, image_bytes: bytes) -> np.ndarray:
        """
        Preprocess image bytes for inference.
        
        Replicates DALI preprocessing:
        1. Decode image
        2. Letterbox resize (keep aspect ratio, pad to target size)
        3. Normalize (0-255 -> 0-1)
        4. Convert to CHW format
        
        Args:
            image_bytes: Raw image bytes (JPEG, PNG, etc.)
            
        Returns:
            Preprocessed image as numpy array [1, 3, H, W]
        """
        # Decode image
        image = Image.open(io.BytesIO(image_bytes))
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Get original dimensions
        orig_w, orig_h = image.size
        target_h, target_w = self.target_size
        
        # Calculate scale for letterbox resize
        scale = min(target_w / orig_w, target_h / orig_h)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        
        # Resize image (keep aspect ratio)
        image = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
        
        # Create padded canvas
        canvas = Image.new('RGB', (target_w, target_h), 
                          (self.pad_value, self.pad_value, self.pad_value))
        
        # Paste resized image at top-left (consistent with DALI's default)
        canvas.paste(image, (0, 0))
        
        # Convert to numpy and normalize
        img_array = np.array(canvas, dtype=np.float32) / 255.0
        
        # HWC -> CHW
        img_array = np.transpose(img_array, (2, 0, 1))
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def postprocess(self, output: np.ndarray) -> int:
        """
        Postprocess model output to determine IS_TARGET.
        
        Replicates postproc/model.py logic.
        
        Args:
            output: Model output array [batch, 10, num_detections] or similar
            
        Returns:
            1 if target detected, 0 otherwise
        """
        # Output shape: [batch, 10, num_detections]
        # Row 4 is typically confidence score
        
        if output.ndim == 3:
            detections = output[0]  # Get first batch item
        elif output.ndim == 2:
            detections = output
        else:
            logger.warning(f"Unexpected output shape: {output.shape}")
            return 0
        
        if detections.shape[0] >= 5:
            # Standard YOLO format: conf at index 4
            conf_scores = detections[4, :]
            
            if np.any(conf_scores > self.conf_threshold):
                return 1
        
        return 0
    
    def infer(self, image_bytes: bytes) -> Tuple[int, dict]:
        """
        Run full inference pipeline.
        
        Args:
            image_bytes: Raw image bytes
            
        Returns:
            Tuple of (is_target, metadata)
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")
        
        # Preprocess
        input_tensor = self.preprocess(image_bytes)
        
        # Run inference
        outputs = self.session.run(
            [self.output_name],
            {self.input_name: input_tensor}
        )
        
        # Postprocess
        is_target = self.postprocess(outputs[0])
        
        return is_target, {
            "input_shape": input_tensor.shape,
            "output_shape": outputs[0].shape,
        }


# Global inference engine instance
_engine: Optional[CPUInferenceEngine] = None


def get_engine(model_path: str = "/app/model.onnx") -> CPUInferenceEngine:
    """Get or create the global inference engine."""
    global _engine
    if _engine is None:
        _engine = CPUInferenceEngine(model_path)
    return _engine


def initialize_engine(model_path: str = "/app/model.onnx") -> bool:
    """Initialize and load the inference engine."""
    engine = get_engine(model_path)
    if not engine.is_loaded:
        return engine.load()
    return True


def shutdown_engine():
    """Shutdown the inference engine."""
    global _engine
    if _engine is not None:
        _engine.unload()
        _engine = None
