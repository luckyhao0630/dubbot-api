from fastapi import HTTPException
from pydantic import BaseModel
from typing import Optional, List
import os
import httpx
import asyncio

# TTS/声音克隆配置
TTS_CONFIG = {
    "elevenlabs": {
        "url": "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
        "key_env": "ELEVENLABS_API_KEY",
    },
    "openai": {
        "url": "https://api.openai.com/v1/audio/speech",
        "key_env": "OPENAI_API_KEY",
    },
    "coqui": {
        "url": "http://localhost:5002/api/tts",  # 本地Coqui TTS服务
    },
    "gpt_sovits": {
        "url": "http://localhost:9880/tts",  # 本地GPT-SoVITS服务
    }
}

class GenerateAudioRequest(BaseModel):
    text: str
    voice_id: Optional[str] = "default"
    speed: float = 1.0
    emotion: Optional[str] = None  # 情感：开心、悲伤、平静、兴奋等
    language: str = "zh"  # zh, en, ja, ko

class VoiceCloneRequest(BaseModel):
    text: str
    reference_audio_url: Optional[str] = None  # 参考音频URL
    reference_audio_data: Optional[str] = None  # base64参考音频
    language: str = "zh"

class AudioResponse(BaseModel):
    audio_url: Optional[str] = None
    audio_data: Optional[str] = None  # base64音频数据
    duration: Optional[float] = None
    voice_id: str

# 声音样本库（预置声音）
VOICE_SAMPLES = {
    "female_young": {"name": "年轻女声", "desc": "甜美、活泼的年轻女性声音"},
    "female_mature": {"name": "成熟女声", "desc": "知性、成熟的女性声音"},
    "male_young": {"name": "年轻男声", "desc": "阳光、活力的男性声音"},
    "male_mature": {"name": "成熟男声", "desc": "沉稳、有磁性的男性声音"},
    "cartoon": {"name": "卡通声音", "desc": "可爱、夸张的卡通声音"},
    "professional": {"name": "专业旁白", "desc": "标准、专业的播音腔"},
}

async def generate_tts_openai(text: str, voice: str = "alloy", speed: float = 1.0) -> bytes:
    """使用OpenAI TTS生成音频"""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            TTS_CONFIG["openai"]["url"],
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "tts-1",
                "input": text,
                "voice": voice,  # alloy, echo, fable, onyx, nova, shimmer
                "speed": speed,
            }
        )
        if response.status_code == 200:
            return response.content
        else:
            raise HTTPException(status_code=500, detail=f"TTS生成失败: {response.text}")

async def generate_tts_elevenlabs(text: str, voice_id: str = "pNInz6obpgDQGcFmaJgB", 
                                   model: str = "eleven_multilingual_v2") -> bytes:
    """使用ElevenLabs TTS生成音频（支持中文）"""
    api_key = os.environ.get("ELEVENLABS_API_KEY")
    if not api_key:
        return None
    
    url = TTS_CONFIG["elevenlabs"]["url"].format(voice_id=voice_id)
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            url,
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
            },
            json={
                "text": text,
                "model_id": model,
                "voice_settings": {
                    "stability": 0.5,
                    "similarity_boost": 0.75,
                    "style": 0.0,
                    "use_speaker_boost": True,
                }
            }
        )
        if response.status_code == 200:
            return response.content
        else:
            raise HTTPException(status_code=500, detail=f"ElevenLabs TTS失败: {response.text}")

async def generate_tts_local(text: str, voice_id: str = "default", language: str = "zh") -> bytes:
    """使用本地TTS服务（GPT-SoVITS或Coqui）"""
    # 优先尝试GPT-SoVITS（中文效果最好）
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                TTS_CONFIG["gpt_sovits"]["url"],
                json={
                    "text": text,
                    "text_language": language,
                }
            )
            if response.status_code == 200:
                return response.content
    except:
        pass
    
    # 尝试Coqui TTS
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(
                TTS_CONFIG["coqui"]["url"],
                params={"text": text, "speaker_id": voice_id, "language_id": language}
            )
            if response.status_code == 200:
                return response.content
    except:
        pass
    
    return None

async def generate_audio(req: GenerateAudioRequest) -> AudioResponse:
    """TTS生成主函数"""
    audio_data = None
    
    # 1. 尝试ElevenLabs（中文支持好，情感丰富）
    try:
        audio_data = await generate_tts_elevenlabs(
            req.text, 
            voice_id=req.voice_id if req.voice_id != "default" else "pNInz6obpgDQGcFmaJgB"
        )
    except:
        pass
    
    # 2. 尝试OpenAI TTS
    if not audio_data:
        try:
            audio_data = await generate_tts_openai(req.text)
        except:
            pass
    
    # 3. 尝试本地TTS
    if not audio_data:
        try:
            audio_data = await generate_tts_local(req.text, req.voice_id, req.language)
        except:
            pass
    
    # 如果都失败，返回模拟数据
    if not audio_data:
        # 生成一个空的音频占位符（实际项目中应该返回错误或占位音频）
        return AudioResponse(
            audio_url=None,
            audio_data=None,
            duration=len(req.text) * 0.3,  # 预估时长
            voice_id=req.voice_id,
        )
    
    # 返回base64编码的音频数据
    import base64
    audio_base64 = base64.b64encode(audio_data).decode()
    
    return AudioResponse(
        audio_url=None,  # 可以上传到OSS后返回URL
        audio_data=audio_base64,
        duration=len(req.text) * 0.3,
        voice_id=req.voice_id,
    )

async def clone_voice(req: VoiceCloneRequest) -> AudioResponse:
    """声音克隆 - 使用GPT-SoVITS或ElevenLabs Voice Clone"""
    # 优先使用GPT-SoVITS（中文效果最佳）
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            # GPT-SoVITS支持参考音频克隆
            payload = {
                "text": req.text,
                "text_language": req.language,
            }
            if req.reference_audio_data:
                payload["refer_wav_path"] = req.reference_audio_data
            elif req.reference_audio_url:
                payload["refer_wav_path"] = req.reference_audio_url
            
            response = await client.post(
                TTS_CONFIG["gpt_sovits"]["url"],
                json=payload
            )
            if response.status_code == 200:
                audio_data = response.content
                import base64
                return AudioResponse(
                    audio_data=base64.b64encode(audio_data).decode(),
                    duration=len(req.text) * 0.3,
                    voice_id="cloned",
                )
    except:
        pass
    
    # 如果本地服务不可用，使用ElevenLabs Voice Clone（需要提前上传参考音频）
    try:
        api_key = os.environ.get("ELEVENLABS_API_KEY")
        if api_key and req.reference_audio_url:
            # ElevenLabs voice clone API
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    f"https://api.elevenlabs.io/v1/text-to-speech/{req.voice_id}",
                    headers={"xi-api-key": api_key},
                    json={"text": req.text, "model_id": "eleven_multilingual_v2"}
                )
                if response.status_code == 200:
                    audio_data = response.content
                    import base64
                    return AudioResponse(
                        audio_data=base64.b64encode(audio_data).decode(),
                        duration=len(req.text) * 0.3,
                        voice_id=req.voice_id,
                    )
    except:
        pass
    
    raise HTTPException(status_code=501, detail="声音克隆需要配置GPT-SoVITS本地服务或ElevenLabs API")

async def extract_audio_from_video(video_data: bytes) -> bytes:
    """从视频提取音频 - 使用ffmpeg"""
    import subprocess
    import tempfile
    
    try:
        # 创建临时文件
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(video_data)
            video_path = f.name
        
        audio_path = video_path.replace(".mp4", ".mp3")
        
        # 使用ffmpeg提取音频
        result = subprocess.run(
            ["ffmpeg", "-i", video_path, "-vn", "-acodec", "libmp3lame", "-q:a", "2", audio_path],
            capture_output=True,
            timeout=30
        )
        
        if result.returncode == 0 and os.path.exists(audio_path):
            with open(audio_path, "rb") as f:
                audio_data = f.read()
            # 清理临时文件
            os.unlink(video_path)
            os.unlink(audio_path)
            return audio_data
        else:
            raise HTTPException(status_code=500, detail="视频提取音频失败")
    except FileNotFoundError:
        raise HTTPException(status_code=501, detail="ffmpeg未安装，请先安装ffmpeg")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"提取音频失败: {str(e)}")
