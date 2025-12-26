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
import tritonclient.grpc.aio as grpcclient
import tritonclient.http as httpclient
from tritonclient.grpc import InferInput, InferRequestedOutput

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("api")

# 读取 API 版本
def get_api_version() -> str:
    version_file = Path(__file__).parent / "VERSION"
    if version_file.exists():
        return version_file.read_text().strip()
    return "unknown"

# 读取模型版本信息
def get_model_version() -> dict:
    version_file = Path(__file__).parent / "model_repository" / "dect_model" / "model_version.json"
    if version_file.exists():
        try:
            return json.loads(version_file.read_text())
        except Exception:
            pass
    return {"version": "unknown"}

API_VERSION = get_api_version()

app = FastAPI(
    title="Model Reasoning Service",
    version=API_VERSION,
    description="High-performance image inference service"
)

# 从环境变量读取配置
TRITON_GRPC_URL = os.environ.get("TRITON_GRPC_URL", "triton-server:8001")
TRITON_HTTP_URL = os.environ.get("TRITON_HTTP_URL", "http://triton-server:8000")
DEFAULT_MODEL_NAME = os.environ.get("DEFAULT_MODEL_NAME", "ensemble_model")
API_KEY_ENV = os.environ.get("API_KEY", "")
CACHE_DIR = os.environ.get("CACHE_DIR", "/tmp/image_cache")

# 全局 Triton 客户端
triton_grpc_client: Optional[grpcclient.InferenceServerClient] = None
triton_http_client: Optional[httpclient.InferenceServerClient] = None


async def get_triton_grpc_client() -> grpcclient.InferenceServerClient:
    """获取或创建 Triton gRPC 客户端"""
    global triton_grpc_client
    if triton_grpc_client is None:
        triton_grpc_client = grpcclient.InferenceServerClient(url=TRITON_GRPC_URL)
    return triton_grpc_client


def get_triton_http_client() -> httpclient.InferenceServerClient:
    """获取或创建 Triton HTTP 客户端"""
    global triton_http_client
    if triton_http_client is None:
        # TRITON_HTTP_URL 格式为 http://host:port，需要去掉 http:// 前缀
        url = TRITON_HTTP_URL.replace("http://", "").replace("https://", "")
        triton_http_client = httpclient.InferenceServerClient(url=url)
    return triton_http_client

class PredictRequest(BaseModel):
    url: Optional[str] = None
    image: Optional[str] = None  # Base64
    model_name: Optional[str] = None

@app.on_event("startup")
async def startup_event():
    # Ensure cache directory exists
    os.makedirs(CACHE_DIR, exist_ok=True)
    # 初始化 Triton gRPC 客户端
    await get_triton_grpc_client()
    # 初始化 Triton HTTP 客户端
    get_triton_http_client()
    logger.info("API service started.")


@app.on_event("shutdown")
async def shutdown_event():
    """关闭 Triton 客户端连接"""
    global triton_grpc_client
    if triton_grpc_client is not None:
        await triton_grpc_client.close()
        triton_grpc_client = None
    logger.info("API service shutdown.")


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
        "mode": "gpu"
    }


@app.post("/predict", dependencies=[Depends(verify_api_key)])
async def predict(request: PredictRequest):
    """Predict endpoint - passes raw image bytes to Triton ensemble (DALI handles preprocessing)."""
    # 首先验证输入，确保在 try 块外抛出 400 错误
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
            # request.image is guaranteed to exist due to validation above
            image_bytes = base64.b64decode(request.image)
    except Exception as e:
        logger.error(f"Failed to get image: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get image: {str(e)}")

    try:
        # Send raw bytes to Triton - DALI will handle preprocessing
        client = await get_triton_grpc_client()
        
        # RAW_IMAGE input: variable length byte array
        raw_data = np.frombuffer(image_bytes, dtype=np.uint8)
        raw_data = np.expand_dims(raw_data, axis=0)  # Add batch dim: [1, length]
        
        inputs = [InferInput("RAW_IMAGE", raw_data.shape, "UINT8")]
        inputs[0].set_data_from_numpy(raw_data)
        
        outputs = [InferRequestedOutput("IS_TARGET")]
        
        result = await client.infer(model_name=model_name, inputs=inputs, outputs=outputs)
        
        is_target = result.as_numpy("IS_TARGET")[0][0]
        # get_response() 返回 protobuf message，model_version 是字符串
        response = result.get_response()
        model_version = response.model_version if hasattr(response, 'model_version') else "unknown"
        latency = (time.time() - start_time) * 1000

        return {
            "result": int(is_target),
            "model": model_name,
            "version": model_version,
            "latency_ms": round(latency, 2)
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Inference failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    """健康检查，同时检查 Triton Server 状态"""
    try:
        client = await get_triton_grpc_client()
        is_live = await client.is_server_live()
        is_ready = await client.is_server_ready()
        return {
            "status": "ok",
            "triton_live": is_live,
            "triton_ready": is_ready
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "degraded",
            "triton_live": False,
            "triton_ready": False,
            "error": str(e)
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
    """通过 Triton HTTP Client 获取模型仓库索引"""
    try:
        # 使用官方 HTTP 客户端的 get_model_repository_index 方法
        http_client = get_triton_http_client()
        repo_index = http_client.get_model_repository_index()
        
        models = []
        for model in repo_index:
            model_info = {
                "name": model.get("name"),
                "version": model.get("version"),
                "state": model.get("state"),
                "reason": model.get("reason", "")
            }
            models.append(model_info)
        
        return {"models": models}
    except Exception as e:
        logger.error(f"Failed to get models from Triton: {e}")
        raise HTTPException(status_code=503, detail=f"Triton server unavailable: {e}")


@app.get("/models/{name}", dependencies=[Depends(verify_api_key)])
async def get_model_info(name: str):
    """获取指定模型的详细信息"""
    try:
        client = await get_triton_grpc_client()
        
        # 检查模型是否存在
        is_ready = await client.is_model_ready(model_name=name)
        
        # 获取模型配置
        config = await client.get_model_config(model_name=name, as_json=True)
        
        # 获取模型元数据
        metadata = await client.get_model_metadata(model_name=name, as_json=True)
        
        return {
            "name": name,
            "ready": is_ready,
            "config": config,
            "metadata": metadata
        }
    except Exception as e:
        error_msg = str(e)
        if "not found" in error_msg.lower() or "does not exist" in error_msg.lower():
            raise HTTPException(status_code=404, detail=f"Model {name} not found")
        logger.error(f"Failed to get model info: {e}")
        raise HTTPException(status_code=503, detail=f"Triton server unavailable: {e}")


@app.post("/models/{name}/load", dependencies=[Depends(verify_api_key)])
async def load_model(name: str):
    """加载模型"""
    try:
        client = await get_triton_grpc_client()
        await client.load_model(model_name=name)
        return {"status": "loaded", "model": name}
    except Exception as e:
        error_msg = str(e)
        logger.error(f"Failed to load model: {e}")
        if "already loaded" in error_msg.lower():
            return {"status": "already_loaded", "model": name}
        raise HTTPException(status_code=503, detail=f"Failed to load model: {e}")


@app.post("/models/{name}/unload", dependencies=[Depends(verify_api_key)])
async def unload_model(name: str):
    """卸载模型"""
    try:
        client = await get_triton_grpc_client()
        await client.unload_model(model_name=name)
        return {"status": "unloaded", "model": name}
    except Exception as e:
        logger.error(f"Failed to unload model: {e}")
        raise HTTPException(status_code=503, detail=f"Failed to unload model: {e}")
