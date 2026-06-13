from fastapi import HTTPException
from pydantic import BaseModel
from typing import Optional, List
import os
import httpx
import asyncio

# 视频生成配置
VIDEO_CONFIG = {
    "cogvideox": {
        "url": "http://localhost:8080",  # CogVideoX本地服务
    },
    "replicate": {
        "url": "https://api.replicate.com/v1/predictions",
        "key_env": "REPLICATE_API_KEY",
    },
    "runway": {
        "url": "https://api.runwayml.com/v1",
        "key_env": "RUNWAY_API_KEY",
    },
    "animateanyone": {
        "url": "http://localhost:7861",  # AnimateAnyone本地服务
    }
}

class GenerateVideoRequest(BaseModel):
    prompt: str  # 文本描述
    image_url: Optional[str] = None  # 参考图片（图生视频）
    duration: int = 5  # 视频时长（秒）
    resolution: str = "512x512"  # 分辨率
    fps: int = 8  # 帧率
    num_frames: Optional[int] = None  # 帧数（覆盖duration和fps）
    style: Optional[str] = None  # 风格：写实、动漫、电影等

class VideoEditRequest(BaseModel):
    operation: str  # 操作：translate, subtitle, cartoon, compress
    video_url: str
    target_language: Optional[str] = None  # 翻译目标语言
    audio_url: Optional[str] = None  # 用于配音的音频

class VideoResponse(BaseModel):
    video_url: Optional[str] = None
    video_data: Optional[str] = None  # base64
    duration: float
    width: int
    height: int
    fps: int

async def generate_video_cogvideox(prompt: str, image_url: Optional[str] = None,
                                    num_frames: int = 40, resolution: str = "512x512") -> bytes:
    """使用CogVideoX生成视频"""
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            payload = {
                "prompt": prompt,
                "num_frames": num_frames,
                "resolution": resolution,
            }
            if image_url:
                payload["image_url"] = image_url
            
            response = await client.post(
                f"{VIDEO_CONFIG['cogvideox']['url']}/generate",
                json=payload
            )
            if response.status_code == 200:
                return response.content
            else:
                raise HTTPException(status_code=500, detail=f"CogVideoX生成失败: {response.text}")
    except Exception as e:
        raise HTTPException(status_code=501, detail=f"CogVideoX服务不可用: {str(e)}")

async def generate_video_replicate(prompt: str, image_url: Optional[str] = None,
                                    num_frames: int = 40) -> str:
    """使用Replicate API生成视频"""
    api_key = os.environ.get("REPLICATE_API_KEY")
    if not api_key:
        raise HTTPException(status_code=501, detail="Replicate API key未配置")
    
    async with httpx.AsyncClient(timeout=300.0) as client:
        # 创建prediction
        version = "lucataco/animate-diff:ca1f5c..."  # 示例版本
        response = await client.post(
            VIDEO_CONFIG["replicate"]["url"],
            headers={"Authorization": f"Token {api_key}", "Content-Type": "application/json"},
            json={
                "version": version,
                "input": {
                    "prompt": prompt,
                    "num_frames": num_frames,
                }
            }
        )
        
        if response.status_code == 201:
            prediction = response.json()
            prediction_id = prediction["id"]
            
            # 轮询获取结果
            for _ in range(120):  # 最多等待2分钟
                await asyncio.sleep(2)
                status_response = await client.get(
                    f"https://api.replicate.com/v1/predictions/{prediction_id}",
                    headers={"Authorization": f"Token {api_key}"}
                )
                if status_response.status_code == 200:
                    status_data = status_response.json()
                    if status_data["status"] == "succeeded":
                        return status_data["output"]
                    elif status_data["status"] == "failed":
                        raise HTTPException(status_code=500, detail="Replicate视频生成失败")
            
            raise HTTPException(status_code=408, detail="Replicate视频生成超时")
        else:
            raise HTTPException(status_code=500, detail=f"Replicate API错误: {response.text}")

async def generate_video_animateanyone(image_url: str, pose_video_url: str,
                                         num_frames: int = 24) -> bytes:
    """使用AnimateAnyone生成角色动画视频"""
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(
                f"{VIDEO_CONFIG['animateanyone']['url']}/api/predict",
                json={
                    "fn_index": 0,
                    "data": [
                        image_url,  # 参考图片
                        pose_video_url,  # 姿势视频
                        num_frames,
                    ]
                }
            )
            if response.status_code == 200:
                result = response.json()
                video_url = result.get("data", [None])[0]
                if video_url:
                    video_response = await client.get(video_url)
                    return video_response.content
        
        raise HTTPException(status_code=500, detail="AnimateAnyone生成失败")
    except Exception as e:
        raise HTTPException(status_code=501, detail=f"AnimateAnyone服务不可用: {str(e)}")

async def generate_video(req: GenerateVideoRequest) -> VideoResponse:
    """视频生成主函数"""
    # 计算帧数
    num_frames = req.num_frames or (req.duration * req.fps)
    
    # 1. 优先尝试CogVideoX（本地部署，免费）
    try:
        video_data = await generate_video_cogvideox(
            req.prompt, req.image_url, num_frames, req.resolution
        )
        import base64
        return VideoResponse(
            video_data=base64.b64encode(video_data).decode(),
            duration=num_frames / req.fps,
            width=int(req.resolution.split("x")[0]),
            height=int(req.resolution.split("x")[1]),
            fps=req.fps,
        )
    except:
        pass
    
    # 2. 尝试Replicate API
    try:
        video_url = await generate_video_replicate(req.prompt, req.image_url, num_frames)
        return VideoResponse(
            video_url=video_url,
            duration=num_frames / req.fps,
            width=int(req.resolution.split("x")[0]),
            height=int(req.resolution.split("x")[1]),
            fps=req.fps,
        )
    except:
        pass
    
    # 如果都失败，返回错误
    raise HTTPException(
        status_code=501,
        detail="视频生成需要配置CogVideoX本地服务或Replicate API"
    )

async def translate_video(video_data: bytes, target_language: str = "en") -> bytes:
    """视频翻译 - 提取音频→翻译→TTS→合成"""
    # 1. 提取音频
    from app.services.audio_generation import extract_audio_from_video
    audio_data = await extract_audio_from_video(video_data)
    
    # 2. 语音识别（Whisper）
    # TODO: 需要接入Whisper API
    
    # 3. 翻译文本
    # TODO: 需要接入翻译API
    
    # 4. TTS生成新音频
    # TODO: 需要接入TTS
    
    # 5. 合成视频
    # 使用ffmpeg替换音频轨道
    raise HTTPException(status_code=501, detail="视频翻译功能开发中")

async def add_subtitles(video_data: bytes, subtitle_text: str) -> bytes:
    """添加字幕到视频"""
    import subprocess
    import tempfile
    
    try:
        # 创建临时文件
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(video_data)
            video_path = f.name
        
        # 创建字幕文件
        srt_path = video_path.replace(".mp4", ".srt")
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write(subtitle_text)
        
        output_path = video_path.replace(".mp4", "_subtitled.mp4")
        
        # 使用ffmpeg添加字幕
        result = subprocess.run([
            "ffmpeg", "-i", video_path, "-vf", f"subtitles={srt_path}",
            "-c:a", "copy", output_path
        ], capture_output=True, timeout=60)
        
        if result.returncode == 0 and os.path.exists(output_path):
            with open(output_path, "rb") as f:
                output_data = f.read()
            os.unlink(video_path)
            os.unlink(srt_path)
            os.unlink(output_path)
            return output_data
        else:
            raise HTTPException(status_code=500, detail="添加字幕失败")
    except FileNotFoundError:
        raise HTTPException(status_code=501, detail="ffmpeg未安装")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"添加字幕失败: {str(e)}")

async def cartoonize_video(video_data: bytes) -> bytes:
    """视频动漫化 - 逐帧处理"""
    # 需要逐帧提取→动漫化→合成
    # 可以使用Stable Diffusion img2img或专门的视频动漫化模型
    raise HTTPException(status_code=501, detail="视频动漫化功能开发中")

async def compress_video(video_data: bytes, target_size_mb: int = 10) -> bytes:
    """压缩视频"""
    import subprocess
    import tempfile
    
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(video_data)
            video_path = f.name
        
        output_path = video_path.replace(".mp4", "_compressed.mp4")
        
        # 计算目标比特率
        # 获取视频时长
        probe = subprocess.run([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", video_path
        ], capture_output=True, text=True)
        duration = float(probe.stdout.strip()) if probe.returncode == 0 else 60
        
        target_bitrate = (target_size_mb * 8 * 1024 * 1024) / duration
        
        result = subprocess.run([
            "ffmpeg", "-i", video_path,
            "-b:v", f"{int(target_bitrate)}",
            "-maxrate", f"{int(target_bitrate * 1.5)}",
            "-bufsize", f"{int(target_bitrate * 2)}",
            "-c:a", "aac", "-b:a", "128k",
            output_path
        ], capture_output=True, timeout=120)
        
        if result.returncode == 0 and os.path.exists(output_path):
            with open(output_path, "rb") as f:
                output_data = f.read()
            os.unlink(video_path)
            os.unlink(output_path)
            return output_data
        else:
            raise HTTPException(status_code=500, detail="视频压缩失败")
    except FileNotFoundError:
        raise HTTPException(status_code=501, detail="ffmpeg未安装")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"视频压缩失败: {str(e)}")
