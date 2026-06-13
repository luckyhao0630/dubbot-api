from fastapi import HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import Optional, List
import os
import httpx
import asyncio
import subprocess
import tempfile
import base64
from io import BytesIO

# 工具库配置
TOOLS_CONFIG = {
    "yt_dlp": {
        "enabled": True,
    },
    "ffmpeg": {
        "enabled": True,
    },
    "whisper": {
        "enabled": True,
    },
}

class VideoDownloadRequest(BaseModel):
    url: str  # 视频URL
    platform: Optional[str] = None  # 平台：抖音、快手、B站等
    quality: Optional[str] = "best"  # 画质：best, worst, 1080p, 720p

class VideoDownloadResponse(BaseModel):
    video_url: Optional[str] = None
    video_data: Optional[str] = None  # base64
    title: Optional[str] = None
    author: Optional[str] = None
    duration: Optional[float] = None
    format: Optional[str] = None

class ExtractTextRequest(BaseModel):
    video_url: Optional[str] = None
    video_data: Optional[str] = None  # base64
    language: str = "zh"

class ExtractTextResponse(BaseModel):
    text: str
    segments: List[dict]
    language: str

class VideoToCartoonRequest(BaseModel):
    video_url: Optional[str] = None
    video_data: Optional[str] = None
    style: str = "anime"  # anime, cartoon, oil_painting

class VideoToCartoonResponse(BaseModel):
    video_url: Optional[str] = None
    video_data: Optional[str] = None

class RemoveTextRequest(BaseModel):
    image_url: Optional[str] = None
    image_data: Optional[str] = None
    text_areas: Optional[List[dict]] = None  # 文字区域坐标

class RemoveTextResponse(BaseModel):
    image_url: Optional[str] = None
    image_data: Optional[str] = None

class ImageToCartoonRequest(BaseModel):
    image_url: Optional[str] = None
    image_data: Optional[str] = None
    style: str = "anime"  # anime, cartoon, sketch

class ImageToCartoonResponse(BaseModel):
    image_url: Optional[str] = None
    image_data: Optional[str] = None

class ChangeTextRequest(BaseModel):
    image_url: Optional[str] = None
    image_data: Optional[str] = None
    old_text: str
    new_text: str
    font: Optional[str] = None

class ChangeTextResponse(BaseModel):
    image_url: Optional[str] = None
    image_data: Optional[str] = None

async def download_video(url: str, quality: str = "best") -> VideoDownloadResponse:
    """下载短视频 - 使用yt-dlp"""
    try:
        # 检查yt-dlp是否安装
        result = subprocess.run(["yt-dlp", "--version"], capture_output=True, timeout=5)
        if result.returncode != 0:
            raise HTTPException(status_code=501, detail="yt-dlp未安装，请先安装")
        
        # 创建临时目录
        with tempfile.TemporaryDirectory() as tmpdir:
            output_template = os.path.join(tmpdir, "%(title)s.%(ext)s")
            
            # 下载视频
            cmd = [
                "yt-dlp",
                "-f", quality,
                "-o", output_template,
                "--no-playlist",
                url
            ]
            
            result = subprocess.run(cmd, capture_output=True, timeout=60)
            if result.returncode != 0:
                raise HTTPException(status_code=500, detail=f"下载失败: {result.stderr.decode()}")
            
            # 找到下载的文件
            files = os.listdir(tmpdir)
            if not files:
                raise HTTPException(status_code=500, detail="下载失败，未找到文件")
            
            video_path = os.path.join(tmpdir, files[0])
            
            # 读取视频数据
            with open(video_path, "rb") as f:
                video_data = f.read()
            
            # 获取视频信息
            info_cmd = ["yt-dlp", "-j", "--no-playlist", url]
            info_result = subprocess.run(info_cmd, capture_output=True, timeout=30)
            info = {}
            if info_result.returncode == 0:
                import json
                info = json.loads(info_result.stdout)
            
            return VideoDownloadResponse(
                video_data=base64.b64encode(video_data).decode(),
                title=info.get("title"),
                author=info.get("uploader"),
                duration=info.get("duration"),
                format=info.get("ext"),
            )
            
    except FileNotFoundError:
        raise HTTPException(status_code=501, detail="yt-dlp未安装，请运行: pip install yt-dlp")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"视频下载失败: {str(e)}")

async def extract_text_from_video(video_data: bytes, language: str = "zh") -> ExtractTextResponse:
    """从视频提取文案 - 使用Whisper"""
    try:
        # 1. 提取音频
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(video_data)
            video_path = f.name
        
        audio_path = video_path.replace(".mp4", ".wav")
        
        # 使用ffmpeg提取音频
        ffmpeg_result = subprocess.run(
            ["ffmpeg", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", audio_path],
            capture_output=True, timeout=30
        )
        
        if ffmpeg_result.returncode != 0 or not os.path.exists(audio_path):
            raise HTTPException(status_code=500, detail="音频提取失败")
        
        # 2. 使用Whisper识别
        # 检查whisper是否安装
        try:
            import whisper
            model = whisper.load_model("base")
            result = model.transcribe(audio_path, language=language)
            
            text = result.get("text", "")
            segments = result.get("segments", [])
            
            # 清理临时文件
            os.unlink(video_path)
            os.unlink(audio_path)
            
            return ExtractTextResponse(
                text=text,
                segments=[{"start": s["start"], "end": s["end"], "text": s["text"]} for s in segments],
                language=language,
            )
            
        except ImportError:
            # 如果没有安装whisper，使用faster-whisper或API
            raise HTTPException(status_code=501, detail="Whisper未安装，请运行: pip install openai-whisper")
            
    except FileNotFoundError:
        raise HTTPException(status_code=501, detail="ffmpeg未安装")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文案提取失败: {str(e)}")

async def remove_text_from_image(image_data: bytes, text_areas: Optional[List[dict]] = None) -> bytes:
    """去除图片文字 - 使用inpainting"""
    # 需要OCR识别文字位置，然后使用inpainting填充
    # 可以使用PaddleOCR + LaMA
    raise HTTPException(status_code=501, detail="图片去文字功能开发中，需要OCR+Inpainting模型")

async def change_text_in_image(image_data: bytes, old_text: str, new_text: str, font: Optional[str] = None) -> bytes:
    """修改图片文字 - OCR识别 + 文字替换"""
    # 1. OCR识别文字位置
    # 2. 擦除原文字
    # 3. 添加新文字
    raise HTTPException(status_code=501, detail="图片改文字功能开发中，需要OCR+字体匹配")

async def image_to_cartoon(image_data: bytes, style: str = "anime") -> bytes:
    """图片转动漫 - 使用AnimeGAN或Stable Diffusion"""
    # 可以使用AnimeGAN或SD的img2img
    raise HTTPException(status_code=501, detail="图片转动漫功能开发中，需要AnimeGAN或SD模型")

async def video_to_cartoon(video_data: bytes, style: str = "anime") -> bytes:
    """视频转动漫 - 逐帧处理"""
    # 逐帧提取 -> 图片动漫化 -> 合成视频
    raise HTTPException(status_code=501, detail="视频转动漫功能开发中，需要逐帧处理")

async def extract_audio(video_data: bytes) -> bytes:
    """从视频提取音频"""
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(video_data)
            video_path = f.name
        
        audio_path = video_path.replace(".mp4", ".mp3")
        
        result = subprocess.run(
            ["ffmpeg", "-i", video_path, "-vn", "-acodec", "libmp3lame", "-q:a", "2", audio_path],
            capture_output=True, timeout=30
        )
        
        if result.returncode == 0 and os.path.exists(audio_path):
            with open(audio_path, "rb") as f:
                audio_data = f.read()
            os.unlink(video_path)
            os.unlink(audio_path)
            return audio_data
        else:
            raise HTTPException(status_code=500, detail="音频提取失败")
    except FileNotFoundError:
        raise HTTPException(status_code=501, detail="ffmpeg未安装")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"音频提取失败: {str(e)}")

async def text_to_speech(text: str, voice_id: str = "default", language: str = "zh") -> bytes:
    """文字转语音 - 使用已实现的TTS服务"""
    from app.services.audio_generation import generate_audio, GenerateAudioRequest
    
    result = await generate_audio(GenerateAudioRequest(
        text=text,
        voice_id=voice_id,
        language=language,
    ))
    
    if result.audio_data:
        return base64.b64decode(result.audio_data)
    else:
        raise HTTPException(status_code=500, detail="TTS生成失败")
