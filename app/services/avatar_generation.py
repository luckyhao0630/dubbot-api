from fastapi import HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import Optional, List
import os
import httpx
import asyncio

# 数字人配置
AVATAR_CONFIG = {
    "sadtalker": {
        "url": "http://localhost:7860",  # SadTalker Gradio接口
    },
    "wav2lip": {
        "url": "http://localhost:8001",  # Wav2Lip API
    },
    "livetalking": {
        "url": "http://localhost:8010",  # LiveTalking WebRTC
    },
    "heygen": {
        "url": "https://api.heygen.com/v2",
        "key_env": "HEYGEN_API_KEY",
    },
    "did": {
        "url": "https://api.d-id.com",
        "key_env": "DID_API_KEY",
    }
}

class GenerateAvatarRequest(BaseModel):
    image_url: Optional[str] = None  # 参考图片URL
    image_data: Optional[str] = None  # base64图片
    audio_url: Optional[str] = None  # 音频URL
    audio_data: Optional[str] = None  # base64音频
    text: Optional[str] = None  # 如果提供文本，先TTS再生成
    voice_id: Optional[str] = "default"
    expression: Optional[str] = "neutral"  # 表情：neutral, happy, sad, surprised
    head_motion: Optional[str] = "natural"  # 头部运动：natural, slight, still
    resolution: str = "512"  # 输出分辨率：256, 512, 1024

class AvatarResponse(BaseModel):
    video_url: Optional[str] = None
    video_data: Optional[str] = None  # base64视频
    duration: Optional[float] = None
    thumbnail_url: Optional[str] = None

class AvatarTemplate(BaseModel):
    id: str
    name: str
    preview_url: str
    category: str  # 2D, 2.5D, 3D
    gender: str
    style: str  # 卡通, 写实, 动漫

# 预设数字人模板
AVATAR_TEMPLATES = [
    AvatarTemplate(id="female_business", name="商务女性", preview_url="", category="2.5D", gender="female", style="写实"),
    AvatarTemplate(id="male_business", name="商务男性", preview_url="", category="2.5D", gender="male", style="写实"),
    AvatarTemplate(id="female_cartoon", name="卡通女孩", preview_url="", category="2D", gender="female", style="卡通"),
    AvatarTemplate(id="male_cartoon", name="卡通男孩", preview_url="", category="2D", gender="male", style="卡通"),
    AvatarTemplate(id="female_anime", name="动漫少女", preview_url="", category="2D", gender="female", style="动漫"),
    AvatarTemplate(id="male_anime", name="动漫少年", preview_url="", category="2D", gender="male", style="动漫"),
]

async def generate_avatar_sadtalker(image_data: bytes, audio_data: bytes, 
                                     expression: str = "neutral",
                                     head_motion: str = "natural",
                                     resolution: str = "512") -> bytes:
    """使用SadTalker生成数字人视频"""
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            # SadTalker Gradio API
            response = await client.post(
                f"{AVATAR_CONFIG['sadtalker']['url']}/api/predict",
                json={
                    "fn_index": 0,
                    "data": [
                        f"data:image/png;base64,{image_data.decode()}",  # 图片
                        f"data:audio/wav;base64,{audio_data.decode()}",  # 音频
                        expression,
                        head_motion,
                        resolution,
                    ]
                }
            )
            if response.status_code == 200:
                result = response.json()
                video_url = result.get("data", [None])[0]
                if video_url:
                    # 下载视频
                    video_response = await client.get(video_url)
                    return video_response.content
        
        raise HTTPException(status_code=500, detail="SadTalker生成失败")
    except Exception as e:
        raise HTTPException(status_code=501, detail=f"SadTalker服务不可用，请确认本地服务已启动: {str(e)}")

async def generate_avatar_wav2lip(video_data: bytes, audio_data: bytes) -> bytes:
    """使用Wav2Lip进行唇形同步"""
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{AVATAR_CONFIG['wav2lip']['url']}/sync",
                files={
                    "video": ("input.mp4", video_data, "video/mp4"),
                    "audio": ("input.wav", audio_data, "audio/wav"),
                }
            )
            if response.status_code == 200:
                return response.content
        
        raise HTTPException(status_code=500, detail="Wav2Lip处理失败")
    except Exception as e:
        raise HTTPException(status_code=501, detail=f"Wav2Lip服务不可用: {str(e)}")

async def generate_avatar_heygen(image_url: str, text: str, voice_id: str) -> AvatarResponse:
    """使用HeyGen API生成数字人"""
    api_key = os.environ.get("HEYGEN_API_KEY")
    if not api_key:
        raise HTTPException(status_code=501, detail="HeyGen API key未配置")
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        # 1. 创建视频
        response = await client.post(
            f"{AVATAR_CONFIG['heygen']['url']}/video/generate",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "video_inputs": [{
                    "character": {
                        "type": "avatar",
                        "avatar_id": "Daisy-inskirt-20220721",  # 默认avatar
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
        
        if response.status_code == 200:
            data = response.json()
            video_id = data.get("data", {}).get("video_id")
            
            # 2. 轮询获取视频状态
            for _ in range(60):  # 最多等待60秒
                await asyncio.sleep(2)
                status_response = await client.get(
                    f"{AVATAR_CONFIG['heygen']['url']}/video/status?video_id={video_id}",
                    headers={"Authorization": f"Bearer {api_key}"}
                )
                if status_response.status_code == 200:
                    status_data = status_response.json()
                    if status_data.get("data", {}).get("status") == "completed":
                        video_url = status_data["data"]["video_url"]
                        return AvatarResponse(
                            video_url=video_url,
                            duration=status_data["data"].get("duration", 0),
                            thumbnail_url=status_data["data"].get("thumbnail_url"),
                        )
                    elif status_data.get("data", {}).get("status") == "failed":
                        raise HTTPException(status_code=500, detail="HeyGen视频生成失败")
            
            raise HTTPException(status_code=408, detail="HeyGen视频生成超时")
        else:
            raise HTTPException(status_code=500, detail=f"HeyGen API错误: {response.text}")

async def generate_avatar(req: GenerateAvatarRequest) -> AvatarResponse:
    """数字人生成主函数"""
    # 如果提供了文本而不是音频，先进行TTS
    audio_data = None
    if req.text and not req.audio_data and not req.audio_url:
        from app.services.audio_generation import generate_audio, GenerateAudioRequest
        tts_result = await generate_audio(GenerateAudioRequest(
            text=req.text,
            voice_id=req.voice_id,
        ))
        if tts_result.audio_data:
            import base64
            audio_data = base64.b64decode(tts_result.audio_data)
    elif req.audio_data:
        import base64
        audio_data = base64.b64decode(req.audio_data)
    
    # 如果提供了图片数据
    image_data = None
    if req.image_data:
        import base64
        image_data = base64.b64decode(req.image_data)
    
    # 1. 优先尝试商业API（HeyGen）- 最稳定
    if req.text and not req.image_data:
        try:
            return await generate_avatar_heygen(
                req.image_url or "", 
                req.text, 
                req.voice_id or "default"
            )
        except:
            pass
    
    # 2. 尝试SadTalker（本地部署）
    if image_data and audio_data:
        try:
            video_data = await generate_avatar_sadtalker(
                image_data, 
                audio_data,
                req.expression or "neutral",
                req.head_motion or "natural",
                req.resolution or "512",
            )
            import base64
            return AvatarResponse(
                video_data=base64.b64encode(video_data).decode(),
                duration=len(audio_data) / 16000,  # 粗略估算
            )
        except:
            pass
    
    # 3. 尝试Wav2Lip（需要已有视频）
    # 如果有视频和音频，可以做唇形同步
    
    # 如果都失败，返回错误
    raise HTTPException(
        status_code=501, 
        detail="数字人生成需要配置HeyGen API或本地部署SadTalker/Wav2Lip"
    )

async def get_avatar_templates() -> List[AvatarTemplate]:
    """获取可用的数字人模板列表"""
    return AVATAR_TEMPLATES

async def stream_avatar_livetalking(text: str, voice_id: str) -> AvatarResponse:
    """实时流式数字人（LiveTalking）"""
    try:
        async with httpx.AsyncClient() as client:
            # 调用LiveTalking的WebRTC接口
            response = await client.post(
                f"{AVATAR_CONFIG['livetalking']['url']}/generate",
                json={
                    "text": text,
                    "voice_id": voice_id,
                    "stream": True,
                }
            )
            if response.status_code == 200:
                data = response.json()
                return AvatarResponse(
                    video_url=data.get("stream_url"),
                    duration=data.get("duration"),
                )
    except:
        pass
    
    raise HTTPException(status_code=501, detail="实时数字人需要部署LiveTalking服务")
