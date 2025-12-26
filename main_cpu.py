"""
CPU-Only FastAPI Service

Provides the same API interface as main.py but uses local ONNX Runtime
instead of Triton Server. Designed for disaster recovery scenarios.
"""

import os
import base64
import time
import logging
import shutil
import json
from pathlib import Path

import numpy as np
import httpx
from fastapi import FastAPI, HTTPException, Depends, Header
from pydantic import BaseModel
from typing import Optional

from cpu_inference import (
    get_engine,
    initialize_engine,
    shutdown_engine,
    CPUInferenceEngine,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("api_cpu")

# 读取 API 版本
def get_api_version() -> str:
    # CPU 版本部署时 VERSION 可能在 /app 或项目根目录
    for path in [Path("/app/VERSION"), Path(__file__).parent / "VERSION"]:
        if path.exists():
            return path.read_text().strip()
    return "unknown"

# 读取模型版本信息
def get_model_version() -> dict:
    # 优先从容器内路径读取，然后从项目目录读取
    version_paths = [
        Path("/app/model_version.json"),
        Path(__file__).parent / "model_repository" / "dect_model" / "model_version.json"
    ]
    for path in version_paths:
        if path.exists():
            try:
                return json.loads(path.read_text())
            except Exception:
                pass
    return {"version": "unknown"}

API_VERSION = get_api_version()

app = FastAPI(
    title="CPU Inference Service",
    version=API_VERSION,
    description="Disaster recovery inference endpoint"
)

# 从环境变量读取配置
MODEL_PATH = os.environ.get("MODEL_PATH", "/app/model.onnx")
DEFAULT_MODEL_NAME = os.environ.get("DEFAULT_MODEL_NAME", "ensemble_model")
API_KEY_ENV = os.environ.get("API_KEY", "")
CACHE_DIR = os.environ.get("CACHE_DIR", "/tmp/image_cache")


class PredictRequest(BaseModel):
    url: Optional[str] = None
    image: Optional[str] = None  # Base64
    model_name: Optional[str] = None


@app.on_event("startup")
async def startup_event():
    """Initialize the inference engine on startup."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    
    if not initialize_engine(MODEL_PATH):
        logger.error(f"Failed to initialize inference engine with model: {MODEL_PATH}")
    else:
        logger.info("CPU inference service started.")


@app.on_event("shutdown")
async def shutdown_event():
    """Shutdown the inference engine."""
    shutdown_engine()
    logger.info("CPU inference service shutdown.")


async def verify_api_key(x_api_key: str = Header(...)):
    if x_api_key != API_KEY_ENV:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    return x_api_key


@app.get("/version")
async def version():
    """获取 API 和模型版本信息"""
    model_version = get_model_version()
    return {
        "api_version": API_VERSION,
        "model_version": model_version.get("version", "unknown"),
        "model_info": model_version,
        "mode": "cpu"
    }


@app.post("/predict", dependencies=[Depends(verify_api_key)])
async def predict(request: PredictRequest):
    """Predict endpoint - compatible with GPU version."""
    # 首先验证输入
    if not request.url and not request.image:
        raise HTTPException(status_code=400, detail="Either url or image must be provided")
    
    start_time = time.time()
    model_name = request.model_name or DEFAULT_MODEL_NAME
    
    try:
        # Get raw image bytes
        if request.url:
            async with httpx.AsyncClient() as http_client:
                resp = await http_client.get(request.url, timeout=10)
                resp.raise_for_status()
                image_bytes = resp.content
        else:
            image_bytes = base64.b64decode(request.image)
    except Exception as e:
        logger.error(f"Failed to get image: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get image: {str(e)}")

    try:
        # Run inference
        engine = get_engine(MODEL_PATH)
        if not engine.is_loaded:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        is_target, meta = engine.infer(image_bytes)
        
        latency = (time.time() - start_time) * 1000

        return {
            "result": int(is_target),
            "model": model_name,
            "version": "cpu-1",  # CPU version identifier
            "latency_ms": round(latency, 2)
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Inference failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    """健康检查"""
    try:
        engine = get_engine(MODEL_PATH)
        is_loaded = engine.is_loaded
        
        return {
            "status": "ok" if is_loaded else "degraded",
            "triton_live": True,   # 保持兼容性
            "triton_ready": is_loaded,
            "mode": "cpu"
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "degraded",
            "triton_live": False,
            "triton_ready": False,
            "error": str(e),
            "mode": "cpu"
        }


@app.post("/cache/clear", dependencies=[Depends(verify_api_key)])
async def clear_cache():
    """Clear the image cache directory."""
    try:
        if os.path.exists(CACHE_DIR):
            count = 0
            for f in os.listdir(CACHE_DIR):
                file_path = os.path.join(CACHE_DIR, f)
                if os.path.isfile(file_path):
                    os.remove(file_path)
                    count += 1
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
                    count += 1
            return {"status": "cleared", "files_removed": count}
        return {"status": "cache_dir_not_found"}
    except Exception as e:
        logger.error(f"Cache clear failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/cache/stats", dependencies=[Depends(verify_api_key)])
async def cache_stats():
    """Get cache directory statistics."""
    try:
        if not os.path.exists(CACHE_DIR):
            return {"exists": False, "size_bytes": 0, "file_count": 0}
        
        total_size = 0
        file_count = 0
        for dirpath, dirnames, filenames in os.walk(CACHE_DIR):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                total_size += os.path.getsize(fp)
                file_count += 1
        
        return {
            "exists": True,
            "size_bytes": total_size,
            "size_mb": round(total_size / (1024 * 1024), 2),
            "file_count": file_count
        }
    except Exception as e:
        logger.error(f"Cache stats failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/models", dependencies=[Depends(verify_api_key)])
async def list_models():
    """获取模型列表 - 返回本地 ONNX 模型"""
    try:
        engine = get_engine(MODEL_PATH)
        
        models = []
        if os.path.exists(MODEL_PATH):
            models.append({
                "name": DEFAULT_MODEL_NAME,
                "version": "cpu-1",
                "state": "READY" if engine.is_loaded else "UNAVAILABLE",
                "reason": ""
            })
        
        return {"models": models}
    except Exception as e:
        logger.error(f"Failed to get models: {e}")
        raise HTTPException(status_code=503, detail=f"Service unavailable: {e}")


@app.get("/models/{name}", dependencies=[Depends(verify_api_key)])
async def get_model_info(name: str):
    """获取模型详情"""
    try:
        engine = get_engine(MODEL_PATH)
        
        # 只支持默认模型名
        if name != DEFAULT_MODEL_NAME and name != "dect_model":
            raise HTTPException(status_code=404, detail=f"Model {name} not found")
        
        model_info = engine.get_model_info()
        
        return {
            "name": name,
            "ready": engine.is_loaded,
            "config": {
                "name": name,
                "backend": "onnxruntime",
                "max_batch_size": 1,
                "platform": "cpu",
            },
            "metadata": model_info
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get model info: {e}")
        raise HTTPException(status_code=503, detail=f"Service unavailable: {e}")


@app.post("/models/{name}/load", dependencies=[Depends(verify_api_key)])
async def load_model(name: str):
    """加载模型"""
    try:
        engine = get_engine(MODEL_PATH)
        
        if engine.is_loaded:
            return {"status": "already_loaded", "model": name}
        
        if engine.load():
            return {"status": "loaded", "model": name}
        else:
            raise HTTPException(status_code=503, detail="Failed to load model")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise HTTPException(status_code=503, detail=f"Failed to load model: {e}")


@app.post("/models/{name}/unload", dependencies=[Depends(verify_api_key)])
async def unload_model(name: str):
    """卸载模型"""
    try:
        engine = get_engine(MODEL_PATH)
        engine.unload()
        return {"status": "unloaded", "model": name}
    except Exception as e:
        logger.error(f"Failed to unload model: {e}")
        raise HTTPException(status_code=503, detail=f"Failed to unload model: {e}")
