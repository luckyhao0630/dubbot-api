from fastapi import HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import os
import httpx
import asyncio
import json

# ==========================================
# 多API配置（Phase 1: API优先，快速上线）
# ==========================================

API_CONFIG = {
    # 国内API（直接调用，无需代理）
    "deepseek": {
        "url": "https://api.deepseek.com/v1/chat/completions",
        "key_env": "DEEPSEEK_API_KEY",
        "model": "deepseek-chat",
        "timeout": 60.0,
    },
    
    # 国际API（需代理或国外服务器）
    "openai": {
        "url": "https://api.openai.com/v1/chat/completions",
        "key_env": "OPENAI_API_KEY",
        "model": "gpt-4o",
        "timeout": 60.0,
    },
    "claude": {
        "url": "https://api.anthropic.com/v1/messages",
        "key_env": "ANTHROPIC_API_KEY",
        "model": "claude-3-5-sonnet-20241022",
        "timeout": 60.0,
    },
    
    # 图片生成
    "replicate": {
        "url": "https://api.replicate.com/v1/predictions",
        "key_env": "REPLICATE_API_TOKEN",
        "timeout": 120.0,
    },
    
    # TTS/声音
    "elevenlabs": {
        "url": "https://api.elevenlabs.io/v1",
        "key_env": "ELEVENLABS_API_KEY",
        "timeout": 30.0,
    },
    
    # 数字人
    "heygen": {
        "url": "https://api.heygen.com/v2",
        "key_env": "HEYGEN_API_KEY",
        "timeout": 120.0,
    },
}

def get_api_key(provider: str) -> Optional[str]:
    """获取API密钥"""
    config = API_CONFIG.get(provider)
    if not config:
        return None
    env_key = config.get("key_env")
    if env_key:
        return os.environ.get(env_key)
    return None

def is_api_available(provider: str) -> bool:
    """检查API是否可用（有配置Key）"""
    return get_api_key(provider) is not None

# ==========================================
# 文案生成API调用
# ==========================================

async def call_deepseek(prompt: str, system_prompt: str = "", temperature: float = 0.8) -> str:
    """调用DeepSeek API（国内可用）"""
    api_key = get_api_key("deepseek")
    if not api_key:
        return None
    
    config = API_CONFIG["deepseek"]
    async with httpx.AsyncClient(timeout=config["timeout"]) as client:
        response = await client.post(
            config["url"],
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": config["model"],
                "messages": [
                    {"role": "system", "content": system_prompt or "你是一个专业的自媒体文案创作助手，擅长创作各种平台的中文内容。"},
                    {"role": "user", "content": prompt}
                ],
                "temperature": temperature,
                "max_tokens": 2000,
            }
        )
        if response.status_code == 200:
            data = response.json()
            return data["choices"][0]["message"]["content"]
        else:
            raise HTTPException(status_code=500, detail=f"DeepSeek API错误: {response.status_code} - {response.text}")

async def call_openai(prompt: str, system_prompt: str = "", temperature: float = 0.8) -> str:
    """调用OpenAI API（需代理或国外服务器）"""
    api_key = get_api_key("openai")
    if not api_key:
        return None
    
    config = API_CONFIG["openai"]
    async with httpx.AsyncClient(timeout=config["timeout"]) as client:
        response = await client.post(
            config["url"],
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": config["model"],
                "messages": [
                    {"role": "system", "content": system_prompt or "你是一个专业的自媒体文案创作助手。"},
                    {"role": "user", "content": prompt}
                ],
                "temperature": temperature,
                "max_tokens": 2000,
            }
        )
        if response.status_code == 200:
            data = response.json()
            return data["choices"][0]["message"]["content"]
        else:
            raise HTTPException(status_code=500, detail=f"OpenAI API错误: {response.status_code}")

async def call_claude(prompt: str, system_prompt: str = "") -> str:
    """调用Claude API"""
    api_key = get_api_key("claude")
    if not api_key:
        return None
    
    config = API_CONFIG["claude"]
    async with httpx.AsyncClient(timeout=config["timeout"]) as client:
        response = await client.post(
            config["url"],
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json={
                "model": config["model"],
                "max_tokens": 2000,
                "system": system_prompt or "你是一个专业的自媒体文案创作助手。",
                "messages": [{"role": "user", "content": prompt}],
            }
        )
        if response.status_code == 200:
            data = response.json()
            return data["content"][0]["text"]
        else:
            raise HTTPException(status_code=500, detail=f"Claude API错误: {response.status_code}")

async def generate_copywriting(prompt: str, complexity: str = "normal") -> str:
    """智能文案生成：自动选择可用API"""
    
    # 1. 优先使用DeepSeek（国内可用，便宜）
    if is_api_available("deepseek"):
        try:
            return await call_deepseek(prompt, temperature=0.8)
        except Exception as e:
            print(f"DeepSeek失败: {e}")
    
    # 2. 尝试OpenAI（高质量）
    if is_api_available("openai"):
        try:
            return await call_openai(prompt, temperature=0.8)
        except Exception as e:
            print(f"OpenAI失败: {e}")
    
    # 3. 尝试Claude（创意型）
    if is_api_available("claude"):
        try:
            return await call_claude(prompt)
        except Exception as e:
            print(f"Claude失败: {e}")
    
    # 4. 全部失败，返回错误
    raise HTTPException(status_code=503, detail="所有AI API服务暂时不可用，请稍后重试")

# ==========================================
# 图片生成API调用
# ==========================================

async def generate_image_replicate(prompt: str, width: int = 1024, height: int = 1024) -> str:
    """使用Replicate生成图片"""
    api_key = get_api_key("replicate")
    if not api_key:
        return None
    
    config = API_CONFIG["replicate"]
    async with httpx.AsyncClient(timeout=config["timeout"]) as client:
        # 创建预测任务
        response = await client.post(
            config["url"],
            headers={
                "Authorization": f"Token {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "version": "stability-ai/stable-diffusion-xl-base-1.0:5c9a7bf9",
                "input": {
                    "prompt": prompt,
                    "width": width,
                    "height": height,
                    "num_outputs": 1,
                }
            }
        )
        if response.status_code != 201:
            raise HTTPException(status_code=500, detail=f"Replicate API错误: {response.status_code}")
        
        prediction = response.json()
        prediction_id = prediction["id"]
        
        # 轮询获取结果
        for _ in range(60):  # 最多等待60秒
            await asyncio.sleep(2)
            status_response = await client.get(
                f"{config['url']}/{prediction_id}",
                headers={"Authorization": f"Token {api_key}"}
            )
            if status_response.status_code == 200:
                status_data = status_response.json()
                if status_data["status"] == "succeeded":
                    return status_data["output"][0]
                elif status_data["status"] == "failed":
                    raise HTTPException(status_code=500, detail="图片生成失败")
        
        raise HTTPException(status_code=408, detail="图片生成超时")

# ==========================================
# TTS/声音生成API调用
# ==========================================

async def generate_tts_elevenlabs(text: str, voice_id: str = "pNInz6obpgDQGcFmaJgB") -> bytes:
    """使用ElevenLabs生成语音"""
    api_key = get_api_key("elevenlabs")
    if not api_key:
        return None
    
    config = API_CONFIG["elevenlabs"]
    url = f"{config['url']}/text-to-speech/{voice_id}"
    
    async with httpx.AsyncClient(timeout=config["timeout"]) as client:
        response = await client.post(
            url,
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
            },
            json={
                "text": text,
                "model_id": "eleven_multilingual_v2",
                "voice_settings": {
                    "stability": 0.5,
                    "similarity_boost": 0.75,
                }
            }
        )
        if response.status_code == 200:
            return response.content
        else:
            raise HTTPException(status_code=500, detail=f"ElevenLabs API错误: {response.status_code}")

# ==========================================
# 数字人API调用
# ==========================================

async def generate_avatar_heygen(image_url: str, text: str, voice_id: str = "en-US-JennyNeural") -> str:
    """使用HeyGen生成数字人视频"""
    api_key = get_api_key("heygen")
    if not api_key:
        return None
    
    config = API_CONFIG["heygen"]
    async with httpx.AsyncClient(timeout=config["timeout"]) as client:
        # 创建视频
        response = await client.post(
            f"{config['url']}/video/generate",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "video_inputs": [{
                    "character": {
                        "type": "avatar",
                        "avatar_id": "Daisy-inskirt-20220721",
                        "avatar_style": "normal",
                    },
                    "voice": {
                        "type": "text",
                        "input_text": text,
                        "voice_id": voice_id,
                    },
                    "background": {"type": "color", "value": "#FAFAFA"},
                }],
                "test": False,
                "aspect_ratio": "16:9",
            }
        )
        
        if response.status_code != 200:
            raise HTTPException(status_code=500, detail=f"HeyGen API错误: {response.status_code}")
        
        data = response.json()
        video_id = data.get("data", {}).get("video_id")
        
        # 轮询获取结果
        for _ in range(60):
            await asyncio.sleep(2)
            status_response = await client.get(
                f"{config['url']}/video/status?video_id={video_id}",
                headers={"Authorization": f"Bearer {api_key}"}
            )
            if status_response.status_code == 200:
                status_data = status_response.json()
                if status_data.get("data", {}).get("status") == "completed":
                    return status_data["data"]["video_url"]
                elif status_data.get("data", {}).get("status") == "failed":
                    raise HTTPException(status_code=500, detail="视频生成失败")
        
        raise HTTPException(status_code=408, detail="视频生成超时")

# ==========================================
# 视频生成API调用
# ==========================================

async def generate_video_replicate(prompt: str, image_url: Optional[str] = None) -> str:
    """使用Replicate生成视频"""
    api_key = get_api_key("replicate")
    if not api_key:
        return None
    
    config = API_CONFIG["replicate"]
    async with httpx.AsyncClient(timeout=config["timeout"]) as client:
        # 选择模型
        if image_url:
            # 图生视频
            version = "stability-ai/stable-video-diffusion:3f27f4e4"
            input_data = {"image": image_url, "frames": 14}
        else:
            # 文生视频
            version = "anotherjesse/hello-world-video:2bd278c4"
            input_data = {"prompt": prompt, "num_frames": 24}
        
        response = await client.post(
            config["url"],
            headers={
                "Authorization": f"Token {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "version": version,
                "input": input_data,
            }
        )
        
        if response.status_code != 201:
            raise HTTPException(status_code=500, detail=f"Replicate API错误: {response.status_code}")
        
        prediction = response.json()
        prediction_id = prediction["id"]
        
        # 轮询获取结果
        for _ in range(120):
            await asyncio.sleep(2)
            status_response = await client.get(
                f"{config['url']}/{prediction_id}",
                headers={"Authorization": f"Token {api_key}"}
            )
            if status_response.status_code == 200:
                status_data = status_response.json()
                if status_data["status"] == "succeeded":
                    return status_data["output"]
                elif status_data["status"] == "failed":
                    raise HTTPException(status_code=500, detail="视频生成失败")
        
        raise HTTPException(status_code=408, detail="视频生成超时")
