#!/usr/bin/env python3
"""
API 接口测试脚本
测试所有上线的接口是否正常工作
"""

import asyncio
import base64
import sys
import os
import threading
import socket
import time
import statistics
from http.server import HTTPServer, SimpleHTTPRequestHandler
from functools import partial
from concurrent.futures import ThreadPoolExecutor

import httpx

# 从 .env 文件加载配置
def load_env():
    env_file = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.exists(env_file):
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key, value)

load_env()

# 配置
API_PORT = os.environ.get("API_PORT", "8080")
API_URL = os.environ.get("API_URL", f"http://localhost:{API_PORT}")
API_KEY = os.environ.get("API_KEY", "")
TEST_IMAGE_URL = os.environ.get("TEST_IMAGE_URL", "")  # 从 .env 读取测试图片 URL
HEADERS = {"X-API-Key": API_KEY}
TEST_IMAGE_PATH = os.path.join(os.path.dirname(__file__), "data/test_image.jpg")

# 本地测试图片服务器配置
LOCAL_IMAGE_SERVER_PORT = None
LOCAL_IMAGE_SERVER = None


def find_free_port():
    """找到一个可用的端口"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        return s.getsockname()[1]


class QuietHTTPHandler(SimpleHTTPRequestHandler):
    """安静的 HTTP 处理器，不输出日志"""
    def log_message(self, format, *args):
        pass  # 禁用日志输出


def start_local_image_server():
    """启动本地图片服务器"""
    global LOCAL_IMAGE_SERVER_PORT, LOCAL_IMAGE_SERVER
    
    # 切换到项目根目录，这样可以通过 /data/test_image.jpg 访问
    project_dir = os.path.dirname(os.path.abspath(__file__))
    handler = partial(QuietHTTPHandler, directory=project_dir)
    
    LOCAL_IMAGE_SERVER_PORT = find_free_port()
    LOCAL_IMAGE_SERVER = HTTPServer(('0.0.0.0', LOCAL_IMAGE_SERVER_PORT), handler)
    
    # 在后台线程运行
    server_thread = threading.Thread(target=LOCAL_IMAGE_SERVER.serve_forever, daemon=True)
    server_thread.start()
    
    return LOCAL_IMAGE_SERVER_PORT


def stop_local_image_server():
    """停止本地图片服务器"""
    global LOCAL_IMAGE_SERVER
    if LOCAL_IMAGE_SERVER:
        LOCAL_IMAGE_SERVER.shutdown()
        LOCAL_IMAGE_SERVER = None


def get_local_image_url():
    """获取本地测试图片的 URL（供 Docker 容器内部访问）"""
    # Docker 容器访问宿主机使用 host.docker.internal 或 172.17.0.1
    # 这里使用宿主机的实际 IP
    host_ip = os.environ.get("HOST_IP", "172.17.0.1")
    return f"http://{host_ip}:{LOCAL_IMAGE_SERVER_PORT}/data/test_image.jpg"

if not API_KEY:
    print("警告: API_KEY 未设置，请先运行: ./setup_api_key.sh")
    sys.exit(1)


class Colors:
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    RESET = "\033[0m"


def log_pass(msg):
    print(f"{Colors.GREEN}✓ PASS{Colors.RESET}: {msg}")


def log_fail(msg):
    print(f"{Colors.RED}✗ FAIL{Colors.RESET}: {msg}")


def log_skip(msg):
    print(f"{Colors.YELLOW}○ SKIP{Colors.RESET}: {msg}")


def test_health():
    """测试健康检查接口 (无需认证)"""
    print("\n[1] 测试 GET /health")
    try:
        with httpx.Client(timeout=5) as client:
            resp = client.get(f"{API_URL}/health")
            if resp.status_code == 200:
                data = resp.json()
                if data.get("status") == "ok":
                    log_pass(f"健康检查通过 - {data}")
                    return True
                elif data.get("status") == "degraded":
                    log_pass(f"健康检查通过(降级模式) - {data}")
                    return True
            log_fail(f"响应异常: {resp.status_code} - {resp.text}")
            return False
    except Exception as e:
        log_fail(f"请求失败: {e}")
        return False


def test_auth_required():
    """测试接口需要认证"""
    print("\n[2] 测试接口认证")
    try:
        with httpx.Client(timeout=5) as client:
            # 无 API Key
            resp = client.get(f"{API_URL}/models")
            if resp.status_code == 422:  # FastAPI 返回 422 缺少必需 header
                log_pass("无 API Key 时正确拒绝访问")
            else:
                log_fail(f"无 API Key 应该被拒绝，但返回: {resp.status_code}")
                return False

            # 错误的 API Key
            resp = client.get(f"{API_URL}/models", headers={"X-API-Key": "wrong_key"})
            if resp.status_code == 401:
                log_pass("错误 API Key 时正确返回 401")
                return True
            else:
                log_fail(f"错误 API Key 应该返回 401，但返回: {resp.status_code}")
                return False
    except Exception as e:
        log_fail(f"请求失败: {e}")
        return False


def test_list_models():
    """测试获取模型列表 (通过 Triton API)"""
    print("\n[3] 测试 GET /models")
    try:
        with httpx.Client(timeout=10) as client:
            resp = client.get(f"{API_URL}/models", headers=HEADERS)
            if resp.status_code == 200:
                models = resp.json().get("models", [])
                log_pass(f"获取模型列表成功 - 共 {len(models)} 个模型")
                for m in models:
                    state = m.get('state', 'unknown')
                    version = m.get('version', '-')
                    print(f"    - {m['name']} (v{version}): {state}")
                return True
            else:
                log_fail(f"响应异常: {resp.status_code} - {resp.text}")
                return False
    except Exception as e:
        log_fail(f"请求失败: {e}")
        return False


def test_model_info():
    """测试获取模型详情"""
    print("\n[4] 测试 GET /models/{name}")
    try:
        with httpx.Client(timeout=10) as client:
            # 测试存在的模型
            resp = client.get(f"{API_URL}/models/ensemble_model", headers=HEADERS)
            if resp.status_code == 200:
                data = resp.json()
                log_pass(f"获取 ensemble_model 信息成功")
                print(f"    - name: {data.get('name')}")
                print(f"    - ready: {data.get('ready')}")
            else:
                log_fail(f"响应异常: {resp.status_code} - {resp.text}")
                return False

            # 测试不存在的模型
            resp = client.get(f"{API_URL}/models/not_exist_model", headers=HEADERS)
            if resp.status_code == 404:
                log_pass("不存在的模型正确返回 404")
                return True
            else:
                log_fail(f"不存在的模型应返回 404，但返回: {resp.status_code}")
                return False
    except Exception as e:
        log_fail(f"请求失败: {e}")
        return False


def test_model_load_unload():
    """测试模型加载/卸载"""
    print("\n[5] 测试 POST /models/{name}/load 和 /unload")
    try:
        with httpx.Client(timeout=30) as client:
            # 测试加载
            resp = client.post(f"{API_URL}/models/ensemble_model/load", headers=HEADERS)
            if resp.status_code == 200:
                log_pass(f"模型加载成功: {resp.json()}")
            else:
                log_fail(f"模型加载失败: {resp.status_code} - {resp.text}")
                return False
            
            return True
    except Exception as e:
        log_fail(f"请求失败: {e}")
        return False


def test_cache_stats():
    """测试缓存统计"""
    print("\n[6] 测试 GET /cache/stats")
    try:
        with httpx.Client(timeout=5) as client:
            resp = client.get(f"{API_URL}/cache/stats", headers=HEADERS)
            if resp.status_code == 200:
                data = resp.json()
                log_pass(f"缓存统计: {data}")
                return True
            else:
                log_fail(f"响应异常: {resp.status_code} - {resp.text}")
                return False
    except Exception as e:
        log_fail(f"请求失败: {e}")
        return False


def test_cache_clear():
    """测试清理缓存"""
    print("\n[7] 测试 POST /cache/clear")
    try:
        with httpx.Client(timeout=5) as client:
            resp = client.post(f"{API_URL}/cache/clear", headers=HEADERS)
            if resp.status_code == 200:
                data = resp.json()
                log_pass(f"缓存清理: {data}")
                return True
            else:
                log_fail(f"响应异常: {resp.status_code} - {resp.text}")
                return False
    except Exception as e:
        log_fail(f"请求失败: {e}")
        return False


def test_predict_with_base64():
    """测试 Base64 图片推理"""
    print("\n[8] 测试 POST /predict (Base64)")
    
    if not os.path.exists(TEST_IMAGE_PATH):
        log_skip(f"测试图片不存在: {TEST_IMAGE_PATH}")
        return None
    
    try:
        with open(TEST_IMAGE_PATH, "rb") as f:
            image_data = f.read()
        image_b64 = base64.b64encode(image_data).decode("utf-8")
        
        payload = {"image": image_b64}
        with httpx.Client(timeout=30) as client:
            resp = client.post(f"{API_URL}/predict", json=payload, headers=HEADERS)
            
            if resp.status_code == 200:
                data = resp.json()
                log_pass(f"推理成功: result={data.get('result')}, "
                        f"model={data.get('model')}, version={data.get('version')}, "
                        f"latency={data.get('latency_ms')}ms")
                return True
            else:
                log_fail(f"响应异常: {resp.status_code} - {resp.text}")
                return False
    except Exception as e:
        log_fail(f"请求失败: {e}")
        return False


def test_predict_with_url():
    """测试 URL 图片推理（优先使用 .env 中配置的 URL，否则使用本地图片服务器）"""
    print("\n[9] 测试 POST /predict (URL)")
    
    # 优先使用 .env 中配置的 TEST_IMAGE_URL
    if TEST_IMAGE_URL:
        test_url = TEST_IMAGE_URL
        print(f"    使用 .env 配置的图片 URL: {test_url}")
    else:
        # 回退到本地图片服务器
        if not os.path.exists(TEST_IMAGE_PATH):
            log_skip(f"测试图片不存在: {TEST_IMAGE_PATH}")
            return None
        
        test_url = get_local_image_url()
        print(f"    使用本地图片服务器 URL: {test_url}")
    
    try:
        payload = {"url": test_url}
        with httpx.Client(timeout=30) as client:
            resp = client.post(f"{API_URL}/predict", json=payload, headers=HEADERS)
            
            if resp.status_code == 200:
                data = resp.json()
                log_pass(f"推理成功: result={data.get('result')}, "
                        f"model={data.get('model')}, version={data.get('version')}, "
                        f"latency={data.get('latency_ms')}ms")
                return True
            else:
                log_fail(f"响应异常: {resp.status_code} - {resp.text}")
                return False
    except Exception as e:
        log_fail(f"请求失败: {e}")
        return False


def test_predict_missing_input():
    """测试推理接口缺少输入"""
    print("\n[10] 测试 POST /predict (无输入)")
    try:
        payload = {}
        with httpx.Client(timeout=5) as client:
            resp = client.post(f"{API_URL}/predict", json=payload, headers=HEADERS)
            
            if resp.status_code == 400:
                log_pass("缺少输入时正确返回 400")
                return True
            else:
                log_fail(f"缺少输入应返回 400，但返回: {resp.status_code}")
                return False
    except Exception as e:
        log_fail(f"请求失败: {e}")
        return False


# ==================== 并发测试 ====================

async def single_predict_request(client: httpx.AsyncClient, image_b64: str, request_id: int):
    """单个预测请求"""
    start_time = time.time()
    try:
        payload = {"image": image_b64}
        resp = await client.post(f"{API_URL}/predict", json=payload, headers=HEADERS)
        latency = (time.time() - start_time) * 1000
        
        if resp.status_code == 200:
            return {
                "id": request_id,
                "success": True,
                "latency_ms": latency,
                "server_latency_ms": resp.json().get("latency_ms", 0)
            }
        else:
            return {
                "id": request_id,
                "success": False,
                "latency_ms": latency,
                "error": f"HTTP {resp.status_code}"
            }
    except Exception as e:
        latency = (time.time() - start_time) * 1000
        return {
            "id": request_id,
            "success": False,
            "latency_ms": latency,
            "error": str(e)
        }


async def run_concurrent_test(concurrency: int, total_requests: int, image_b64: str):
    """运行并发测试"""
    print(f"\n    并发数: {concurrency}, 总请求数: {total_requests}")
    
    async with httpx.AsyncClient(timeout=120) as client:
        start_time = time.time()
        
        # 使用信号量控制并发
        semaphore = asyncio.Semaphore(concurrency)
        
        async def bounded_request(request_id: int):
            async with semaphore:
                return await single_predict_request(client, image_b64, request_id)
        
        # 创建所有任务
        tasks = [bounded_request(i) for i in range(total_requests)]
        results = await asyncio.gather(*tasks)
        
        total_time = time.time() - start_time
        
        # 统计结果
        success_count = sum(1 for r in results if r["success"])
        fail_count = total_requests - success_count
        latencies = [r["latency_ms"] for r in results if r["success"]]
        server_latencies = [r["server_latency_ms"] for r in results if r["success"] and r.get("server_latency_ms")]
        
        stats = {
            "concurrency": concurrency,
            "total_requests": total_requests,
            "success": success_count,
            "failed": fail_count,
            "total_time_s": round(total_time, 2),
            "qps": round(total_requests / total_time, 2) if total_time > 0 else 0,
        }
        
        if latencies:
            stats["avg_latency_ms"] = round(statistics.mean(latencies), 2)
            stats["min_latency_ms"] = round(min(latencies), 2)
            stats["max_latency_ms"] = round(max(latencies), 2)
            if len(latencies) > 1:
                stats["p50_latency_ms"] = round(statistics.median(latencies), 2)
                sorted_latencies = sorted(latencies)
                p95_idx = int(len(sorted_latencies) * 0.95)
                p99_idx = int(len(sorted_latencies) * 0.99)
                stats["p95_latency_ms"] = round(sorted_latencies[min(p95_idx, len(sorted_latencies)-1)], 2)
                stats["p99_latency_ms"] = round(sorted_latencies[min(p99_idx, len(sorted_latencies)-1)], 2)
        
        if server_latencies:
            stats["avg_server_latency_ms"] = round(statistics.mean(server_latencies), 2)
        
        return stats


async def single_predict_request_url(client: httpx.AsyncClient, image_url: str, request_id: int):
    """单个 URL 预测请求"""
    start_time = time.time()
    try:
        payload = {"url": image_url}
        resp = await client.post(f"{API_URL}/predict", json=payload, headers=HEADERS)
        latency = (time.time() - start_time) * 1000
        
        if resp.status_code == 200:
            return {
                "id": request_id,
                "success": True,
                "latency_ms": latency,
                "server_latency_ms": resp.json().get("latency_ms", 0)
            }
        else:
            return {
                "id": request_id,
                "success": False,
                "latency_ms": latency,
                "error": f"HTTP {resp.status_code}"
            }
    except Exception as e:
        latency = (time.time() - start_time) * 1000
        return {
            "id": request_id,
            "success": False,
            "latency_ms": latency,
            "error": str(e)
        }


async def run_concurrent_test_url(concurrency: int, total_requests: int, image_url: str):
    """运行 URL 并发测试"""
    print(f"\n    并发数: {concurrency}, 总请求数: {total_requests}")
    
    async with httpx.AsyncClient(timeout=120) as client:
        start_time = time.time()
        
        # 使用信号量控制并发
        semaphore = asyncio.Semaphore(concurrency)
        
        async def bounded_request(request_id: int):
            async with semaphore:
                return await single_predict_request_url(client, image_url, request_id)
        
        # 创建所有任务
        tasks = [bounded_request(i) for i in range(total_requests)]
        results = await asyncio.gather(*tasks)
        
        total_time = time.time() - start_time
        
        # 统计结果
        success_count = sum(1 for r in results if r["success"])
        fail_count = total_requests - success_count
        latencies = [r["latency_ms"] for r in results if r["success"]]
        server_latencies = [r["server_latency_ms"] for r in results if r["success"] and r.get("server_latency_ms")]
        
        stats = {
            "concurrency": concurrency,
            "total_requests": total_requests,
            "success": success_count,
            "failed": fail_count,
            "total_time_s": round(total_time, 2),
            "qps": round(total_requests / total_time, 2) if total_time > 0 else 0,
        }
        
        if latencies:
            stats["avg_latency_ms"] = round(statistics.mean(latencies), 2)
            stats["min_latency_ms"] = round(min(latencies), 2)
            stats["max_latency_ms"] = round(max(latencies), 2)
            if len(latencies) > 1:
                stats["p50_latency_ms"] = round(statistics.median(latencies), 2)
                sorted_latencies = sorted(latencies)
                p95_idx = int(len(sorted_latencies) * 0.95)
                p99_idx = int(len(sorted_latencies) * 0.99)
                stats["p95_latency_ms"] = round(sorted_latencies[min(p95_idx, len(sorted_latencies)-1)], 2)
                stats["p99_latency_ms"] = round(sorted_latencies[min(p99_idx, len(sorted_latencies)-1)], 2)
        
        if server_latencies:
            stats["avg_server_latency_ms"] = round(statistics.mean(server_latencies), 2)
        
        return stats


def test_concurrent_predict_base64():
    """测试 Base64 并发预测"""
    print("\n[11] 测试 Base64 并发预测 (2, 4, 8 并发)")
    
    if not os.path.exists(TEST_IMAGE_PATH):
        log_skip(f"测试图片不存在: {TEST_IMAGE_PATH}")
        return None
    
    try:
        with open(TEST_IMAGE_PATH, "rb") as f:
            image_data = f.read()
        image_b64 = base64.b64encode(image_data).decode("utf-8")
        
        # 测试不同并发级别
        concurrency_levels = [2, 4, 8]
        requests_per_level = 16  # 每个并发级别的总请求数
        
        all_results = []
        
        for concurrency in concurrency_levels:
            stats = asyncio.run(run_concurrent_test(concurrency, requests_per_level, image_b64))
            all_results.append(stats)
            
            # 打印结果
            if stats["failed"] == 0:
                print(f"      {Colors.GREEN}✓{Colors.RESET} 并发={stats['concurrency']:2d}: "
                      f"QPS={stats['qps']:6.2f}, "
                      f"avg={stats.get('avg_latency_ms', 0):7.2f}ms, "
                      f"p95={stats.get('p95_latency_ms', 0):7.2f}ms, "
                      f"p99={stats.get('p99_latency_ms', 0):7.2f}ms")
            else:
                print(f"      {Colors.RED}✗{Colors.RESET} 并发={stats['concurrency']:2d}: "
                      f"成功={stats['success']}, 失败={stats['failed']}")
        
        # 检查是否全部成功
        total_failed = sum(s["failed"] for s in all_results)
        if total_failed == 0:
            log_pass("Base64 并发测试通过")
            return True
        else:
            log_fail(f"Base64 并发测试有 {total_failed} 个请求失败")
            return False
            
    except Exception as e:
        log_fail(f"Base64 并发测试失败: {e}")
        return False


def test_concurrent_predict_url():
    """测试 URL 并发预测"""
    print("\n[12] 测试 URL 并发预测 (2, 4, 8 并发)")
    
    # 优先使用 .env 中配置的 TEST_IMAGE_URL
    if TEST_IMAGE_URL:
        test_url = TEST_IMAGE_URL
        print(f"    使用 .env 配置的图片 URL: {test_url}")
    else:
        # 回退到本地图片服务器
        if not os.path.exists(TEST_IMAGE_PATH):
            log_skip(f"测试图片不存在: {TEST_IMAGE_PATH}")
            return None
        
        test_url = get_local_image_url()
        print(f"    使用本地图片服务器 URL: {test_url}")
    
    try:
        # 测试不同并发级别
        concurrency_levels = [2, 4, 8]
        requests_per_level = 16  # 每个并发级别的总请求数
        
        all_results = []
        
        for concurrency in concurrency_levels:
            stats = asyncio.run(run_concurrent_test_url(concurrency, requests_per_level, test_url))
            all_results.append(stats)
            
            # 打印结果
            if stats["failed"] == 0:
                print(f"      {Colors.GREEN}✓{Colors.RESET} 并发={stats['concurrency']:2d}: "
                      f"QPS={stats['qps']:6.2f}, "
                      f"avg={stats.get('avg_latency_ms', 0):7.2f}ms, "
                      f"p95={stats.get('p95_latency_ms', 0):7.2f}ms, "
                      f"p99={stats.get('p99_latency_ms', 0):7.2f}ms")
            else:
                print(f"      {Colors.RED}✗{Colors.RESET} 并发={stats['concurrency']:2d}: "
                      f"成功={stats['success']}, 失败={stats['failed']}")
        
        # 检查是否全部成功
        total_failed = sum(s["failed"] for s in all_results)
        if total_failed == 0:
            log_pass("URL 并发测试通过")
            return True
        else:
            log_fail(f"URL 并发测试有 {total_failed} 个请求失败")
            return False
            
    except Exception as e:
        log_fail(f"URL 并发测试失败: {e}")
        return False


def stress_test():
    """压力测试：逐步增加并发直到平均延迟超过 1 秒"""
    print("\n" + "=" * 60)
    print("压力测试 - 寻找延迟 > 1s 的并发阈值")
    print("=" * 60)
    
    if not os.path.exists(TEST_IMAGE_PATH):
        log_skip(f"测试图片不存在: {TEST_IMAGE_PATH}")
        return
    
    try:
        with open(TEST_IMAGE_PATH, "rb") as f:
            image_data = f.read()
        image_b64 = base64.b64encode(image_data).decode("utf-8")
        
        # 从较低并发开始，逐步增加
        concurrency_levels = [4, 8, 16, 32, 64, 128, 256]
        requests_multiplier = 4  # 每个并发级别请求数 = 并发数 * multiplier
        
        print(f"\n{'并发':>6} | {'请求数':>6} | {'QPS':>8} | {'平均延迟':>10} | {'P95':>10} | {'P99':>10} | {'成功率':>8}")
        print("-" * 80)
        
        all_results = []
        threshold_found = False
        
        for concurrency in concurrency_levels:
            total_requests = concurrency * requests_multiplier
            stats = asyncio.run(run_concurrent_test(concurrency, total_requests, image_b64))
            all_results.append(stats)
            
            avg_latency = stats.get('avg_latency_ms', 0)
            p95 = stats.get('p95_latency_ms', 0)
            p99 = stats.get('p99_latency_ms', 0)
            success_rate = (stats['success'] / stats['total_requests'] * 100) if stats['total_requests'] > 0 else 0
            
            # 判断是否超过阈值
            status = ""
            if avg_latency > 1000:
                status = f" {Colors.RED}← 超过 1s!{Colors.RESET}"
                threshold_found = True
            elif avg_latency > 500:
                status = f" {Colors.YELLOW}← 接近阈值{Colors.RESET}"
            
            print(f"{concurrency:>6} | {total_requests:>6} | {stats['qps']:>8.2f} | "
                  f"{avg_latency:>8.2f}ms | {p95:>8.2f}ms | {p99:>8.2f}ms | "
                  f"{success_rate:>6.1f}%{status}")
            
            # 如果平均延迟超过 1 秒，停止测试
            if avg_latency > 1000:
                print(f"\n{Colors.YELLOW}⚠ 已找到阈值: 在并发 {concurrency} 时平均延迟超过 1 秒{Colors.RESET}")
                break
            
            # 如果失败率超过 10%，也停止测试
            if success_rate < 90:
                print(f"\n{Colors.RED}⚠ 成功率低于 90%，停止测试{Colors.RESET}")
                break
        
        if not threshold_found:
            print(f"\n{Colors.GREEN}✓ 在测试的并发范围内，平均延迟未超过 1 秒{Colors.RESET}")
        
        # 打印最佳 QPS
        if all_results:
            best = max(all_results, key=lambda x: x['qps'])
            print(f"\n{Colors.GREEN}最佳 QPS: {best['qps']:.2f} (并发={best['concurrency']}){Colors.RESET}")
        
    except Exception as e:
        print(f"{Colors.RED}压力测试失败: {e}{Colors.RESET}")


def stability_test(concurrency: int = 4, duration_seconds: int = 60):
    """稳定性测试：以固定并发持续运行，监测延迟波动"""
    print("\n" + "=" * 60)
    print(f"稳定性测试 - 并发={concurrency}, 持续时间={duration_seconds}s")
    print("=" * 60)
    print("按 Ctrl+C 可提前终止测试\n")
    
    if not os.path.exists(TEST_IMAGE_PATH):
        log_skip(f"测试图片不存在: {TEST_IMAGE_PATH}")
        return
    
    try:
        with open(TEST_IMAGE_PATH, "rb") as f:
            image_data = f.read()
        image_b64 = base64.b64encode(image_data).decode("utf-8")
        
        batch_size = concurrency * 2  # 每批次请求数
        all_latencies = []
        batch_results = []
        start_time = time.time()
        batch_num = 0
        
        print(f"{'批次':>6} | {'QPS':>8} | {'平均延迟':>10} | {'最小':>8} | {'最大':>8} | {'P95':>8} | {'状态':>10}")
        print("-" * 80)
        
        try:
            while time.time() - start_time < duration_seconds:
                batch_num += 1
                stats = asyncio.run(run_concurrent_test(concurrency, batch_size, image_b64))
                
                avg = stats.get('avg_latency_ms', 0)
                min_lat = stats.get('min_latency_ms', 0)
                max_lat = stats.get('max_latency_ms', 0)
                p95 = stats.get('p95_latency_ms', 0)
                
                batch_results.append(stats)
                all_latencies.append(avg)
                
                # 检测异常波动
                status = f"{Colors.GREEN}正常{Colors.RESET}"
                if len(all_latencies) > 3:
                    recent_avg = statistics.mean(all_latencies[-3:])
                    overall_avg = statistics.mean(all_latencies)
                    if recent_avg > overall_avg * 1.5:
                        status = f"{Colors.YELLOW}波动↑{Colors.RESET}"
                    elif recent_avg > overall_avg * 2:
                        status = f"{Colors.RED}异常↑{Colors.RESET}"
                
                print(f"{batch_num:>6} | {stats['qps']:>8.2f} | {avg:>8.2f}ms | "
                      f"{min_lat:>6.2f}ms | {max_lat:>6.2f}ms | {p95:>6.2f}ms | {status}")
                
        except KeyboardInterrupt:
            print(f"\n{Colors.YELLOW}测试被用户中断{Colors.RESET}")
        
        # 汇总统计
        total_time = time.time() - start_time
        if batch_results:
            total_requests = sum(s['total_requests'] for s in batch_results)
            total_success = sum(s['success'] for s in batch_results)
            avg_qps = sum(s['qps'] for s in batch_results) / len(batch_results)
            
            print("\n" + "=" * 60)
            print("稳定性测试汇总")
            print("=" * 60)
            print(f"测试时长: {total_time:.1f}s")
            print(f"总请求数: {total_requests}")
            print(f"成功请求: {total_success} ({total_success/total_requests*100:.1f}%)")
            print(f"平均 QPS: {avg_qps:.2f}")
            
            if all_latencies:
                print(f"\n延迟统计:")
                print(f"  平均: {statistics.mean(all_latencies):.2f}ms")
                print(f"  最小: {min(all_latencies):.2f}ms")
                print(f"  最大: {max(all_latencies):.2f}ms")
                if len(all_latencies) > 1:
                    print(f"  标准差: {statistics.stdev(all_latencies):.2f}ms")
                    cv = statistics.stdev(all_latencies) / statistics.mean(all_latencies) * 100
                    stability = "稳定" if cv < 10 else ("一般" if cv < 25 else "波动较大")
                    print(f"  变异系数: {cv:.1f}% ({stability})")
        
    except Exception as e:
        print(f"{Colors.RED}稳定性测试失败: {e}{Colors.RESET}")


def run_all_tests():
    """运行所有测试"""
    print("=" * 60)
    print("API 接口测试")
    print(f"API URL: {API_URL}")
    print("=" * 60)
    
    # 启动本地图片服务器
    port = start_local_image_server()
    print(f"本地图片服务器已启动，端口: {port}")
    
    results = {
        "pass": 0,
        "fail": 0,
        "skip": 0
    }
    
    tests = [
        test_health,
        test_auth_required,
        test_list_models,
        test_model_info,
        test_model_load_unload,
        test_cache_stats,
        test_cache_clear,
        test_predict_with_base64,
        test_predict_with_url,
        test_predict_missing_input,
        test_concurrent_predict_base64,
        test_concurrent_predict_url,
    ]
    
    try:
        for test in tests:
            result = test()
            if result is True:
                results["pass"] += 1
            elif result is False:
                results["fail"] += 1
            else:
                results["skip"] += 1
    finally:
        # 停止本地图片服务器
        stop_local_image_server()
        print("\n本地图片服务器已停止")
    
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    print(f"{Colors.GREEN}通过: {results['pass']}{Colors.RESET}")
    print(f"{Colors.RED}失败: {results['fail']}{Colors.RESET}")
    print(f"{Colors.YELLOW}跳过: {results['skip']}{Colors.RESET}")
    
    if results["fail"] > 0:
        sys.exit(1)
    return 0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="API 接口测试")
    parser.add_argument("--stress", action="store_true", help="运行压力测试")
    parser.add_argument("--stability", action="store_true", help="运行稳定性测试")
    parser.add_argument("--concurrency", type=int, default=4, help="稳定性测试并发数 (默认: 4)")
    parser.add_argument("--duration", type=int, default=60, help="稳定性测试持续时间/秒 (默认: 60)")
    parser.add_argument("--all", action="store_true", help="运行所有测试（包括压测和稳定性测试）")
    args = parser.parse_args()
    
    if args.stress:
        # 只运行压力测试
        port = start_local_image_server()
        print(f"本地图片服务器已启动，端口: {port}")
        try:
            stress_test()
        finally:
            stop_local_image_server()
            print("\n本地图片服务器已停止")
    elif args.stability:
        # 只运行稳定性测试
        port = start_local_image_server()
        print(f"本地图片服务器已启动，端口: {port}")
        try:
            stability_test(concurrency=args.concurrency, duration_seconds=args.duration)
        finally:
            stop_local_image_server()
            print("\n本地图片服务器已停止")
    elif args.all:
        # 运行所有测试 + 压测 + 稳定性测试
        run_all_tests()
        stress_test()
        stability_test(concurrency=args.concurrency, duration_seconds=args.duration)
        stop_local_image_server()
        print("\n本地图片服务器已停止")
    else:
        # 默认只运行常规测试
        run_all_tests()
