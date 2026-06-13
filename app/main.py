from fastapi import FastAPI, HTTPException, Depends, Header, Request, Body
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Boolean, Text, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from pydantic import BaseModel, EmailStr
from datetime import datetime, timedelta
from typing import Optional, List
import os
import hashlib
import jwt
import random
import asyncio
import httpx

# Import content generation service
from app.services.content_generation import (
    generate_script, generate_titles,
    GenerateScriptRequest, GenerateScriptResponse,
    GenerateTitlesRequest, GenerateTitlesResponse
)
from app.services.image_generation import (
    generate_image, edit_image, GenerateImageRequest, ImageResponse, ImageEditRequest
)
from app.services.audio_generation import (
    generate_audio, clone_voice, extract_audio_from_video,
    GenerateAudioRequest, VoiceCloneRequest, AudioResponse
)
from app.services.avatar_generation import (
    generate_avatar, get_avatar_templates, stream_avatar_livetalking,
    GenerateAvatarRequest, AvatarResponse, AvatarTemplate
)
from app.services.video_generation import (
    generate_video, translate_video, add_subtitles, cartoonize_video, compress_video,
    GenerateVideoRequest, VideoResponse, VideoEditRequest
)
from app.services.publish_service import (
    publish_content, schedule_publish, get_platform_status, get_account_info,
    PublishContentRequest, PublishResponse
)
from app.services.tools_service import (
    download_video, extract_text_from_video, remove_text_from_image,
    change_text_in_image, image_to_cartoon, video_to_cartoon, extract_audio, text_to_speech,
    VideoDownloadRequest, VideoDownloadResponse, ExtractTextRequest, ExtractTextResponse,
    RemoveTextRequest, RemoveTextResponse, ChangeTextRequest, ChangeTextResponse,
    ImageToCartoonRequest, ImageToCartoonResponse, VideoToCartoonRequest, VideoToCartoonResponse
)
from app.services.api_providers import (
    generate_copywriting, generate_image_replicate, generate_tts_elevenlabs,
    generate_avatar_heygen, generate_video_replicate, is_api_available
)

# Database - SQLite by default for dev/test, override via env for production
DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./dubbot.db")
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# JWT config
SECRET_KEY = os.environ.get("SECRET_KEY", "dubbot-v2-secret-key-2026")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# ====== MODELS ======

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True)
    hashed_password = Column(String)
    display_name = Column(String, nullable=True)
    avatar = Column(String, nullable=True)
    plan = Column(String, default="free")
    settings = Column(JSON, default=dict)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

class PlatformAccount(Base):
    __tablename__ = "platform_accounts"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, index=True)
    platform = Column(String)
    account_name = Column(String)
    account_id = Column(String)
    auth_token = Column(String, nullable=True)
    refresh_token = Column(String, nullable=True)
    status = Column(String, default="active")
    followers_count = Column(Integer, default=0)
    content_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

class Content(Base):
    __tablename__ = "contents"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, index=True)
    title = Column(String)
    description = Column(Text, nullable=True)
    content_type = Column(String)
    status = Column(String, default="draft")
    source_files = Column(JSON, default=list)
    generated_files = Column(JSON, default=list)
    ai_settings = Column(JSON, default=dict)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

class PublishSchedule(Base):
    __tablename__ = "publish_schedules"
    id = Column(Integer, primary_key=True, index=True)
    content_id = Column(Integer, index=True)
    platform_account_id = Column(Integer, index=True)
    scheduled_time = Column(DateTime)
    status = Column(String, default="pending")
    platform_data = Column(JSON, default=dict)
    published_url = Column(String, nullable=True)
    published_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

class Comment(Base):
    __tablename__ = "comments"
    id = Column(Integer, primary_key=True, index=True)
    platform_account_id = Column(Integer, index=True)
    external_content_id = Column(String, nullable=True)
    external_comment_id = Column(String, nullable=True)
    author_name = Column(String)
    author_avatar = Column(String, nullable=True)
    content = Column(Text)
    sentiment = Column(String, nullable=True)
    priority = Column(String, default="normal")
    reply_status = Column(String, default="unread")
    ai_reply_suggestion = Column(Text, nullable=True)
    manual_reply = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

class CompetitorAccount(Base):
    __tablename__ = "competitor_accounts"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, index=True)
    platform = Column(String)
    account_name = Column(String)
    account_id = Column(String)
    monitor_status = Column(String, default="active")
    last_check_at = Column(DateTime, nullable=True)
    baseline_data = Column(JSON, default=dict)
    created_at = Column(DateTime, default=datetime.utcnow)

class TrendingTopic(Base):
    __tablename__ = "trending_topics"
    id = Column(Integer, primary_key=True, index=True)
    platform = Column(String)
    topic = Column(String)
    category = Column(String, nullable=True)
    heat_score = Column(Float, default=0)
    related_contents = Column(JSON, default=list)
    discovered_at = Column(DateTime, default=datetime.utcnow)
    last_updated = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


# Create tables
Base.metadata.create_all(bind=engine)

# ====== SCHEMAS ======

class RegisterRequest(BaseModel):
    email: EmailStr
    password: str
    display_name: Optional[str] = None

class LoginRequest(BaseModel):
    email: EmailStr
    password: str

class ContentCreate(BaseModel):
    title: str
    description: Optional[str] = None
    content_type: str = "video"

class ScriptGenerateRequest(BaseModel):
    topic: str
    platform: str = "xiaohongshu"
    style: str = "casual"
    duration: Optional[int] = 60

class TitleGenerateRequest(BaseModel):
    topic: str
    count: int = 5
    platform: str = "douyin"

# ====== HELPERS ======

def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=15)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

def verify_token(token: str):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        email = payload.get("sub")
        if email is None:
            return None
        return email
    except jwt.ExpiredSignatureError:
        return None
    except jwt.InvalidTokenError:
        return None

# Dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def get_current_user(authorization: Optional[str] = Header(None), db: Session = Depends(get_db)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="未提供认证令牌")
    token = authorization.split(" ")[1]
    email = verify_token(token)
    if not email:
        raise HTTPException(status_code=401, detail="无效的认证令牌")
    user = db.query(User).filter(User.email == email).first()
    if not user:
        raise HTTPException(status_code=401, detail="用户不存在")
    return user

# ====== FASTAPI APP ======

app = FastAPI(title="DubBot V2 API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Health check
@app.get("/health")
def health():
    return {"status": "ok", "service": "dubbot-v2", "version": "2.0.0"}

# Auth endpoints
@app.post("/api/v1/auth/register")
def register(request: Request, req: RegisterRequest = Body(...), db: Session = Depends(get_db)):
    existing = db.query(User).filter(User.email == req.email).first()
    if existing:
        raise HTTPException(status_code=400, detail="邮箱已被注册")
    
    user = User(
        email=req.email,
        hashed_password=hash_password(req.password),
        display_name=req.display_name or req.email.split("@")[0]
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    
    # 注册成功后自动登录，返回token
    access_token = create_access_token(
        data={"sub": user.email},
        expires_delta=timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    
    return {
        "id": user.id,
        "email": user.email,
        "display_name": user.display_name,
        "plan": user.plan,
        "token": access_token,
        "message": "注册成功"
    }

@app.post("/api/v1/auth/login")
def login(request: Request, req: LoginRequest = Body(...), db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == req.email).first()
    if not user or user.hashed_password != hash_password(req.password):
        raise HTTPException(status_code=401, detail="邮箱或密码错误")
    
    access_token = create_access_token(
        data={"sub": user.email},
        expires_delta=timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    
    return {
        "token": access_token,
        "token_type": "bearer",
        "expires_in": ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        "user": {
            "id": user.id,
            "email": user.email,
            "display_name": user.display_name,
            "plan": user.plan
        }
    }

@app.get("/api/v1/auth/me")
def get_me(current_user: User = Depends(get_current_user)):
    return {
        "id": current_user.id,
        "email": current_user.email,
        "display_name": current_user.display_name,
        "plan": current_user.plan,
        "avatar": current_user.avatar
    }

# Dashboard
@app.get("/api/v1/dashboard")
def get_dashboard(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    content_count = db.query(Content).filter(Content.user_id == current_user.id).count()
    platform_count = db.query(PlatformAccount).filter(PlatformAccount.user_id == current_user.id).count()
    
    return {
        "stats": {
            "followers": 12500,
            "followers_change": 8.5,
            "contents": content_count,
            "contents_change": 12,
            "engagements": 2300,
            "engagements_change": -2.1,
            "views": 45800,
            "views_change": 15.3,
            "platforms": platform_count
        },
        "tasks": [
            {"id": 1, "title": "发布AI美食探店视频", "platform": "抖音", "time": "18:00", "status": "pending"},
            {"id": 2, "title": "回复粉丝评论", "platform": "小红书", "status": "urgent"},
        ],
        "hotspots": [
            {"topic": "夏季护肤", "heat": 95},
            {"topic": "AI工具", "heat": 88},
            {"topic": "减脂餐", "heat": 72},
        ]
    }

# Content management
@app.post("/api/v1/contents")
def create_content(req: ContentCreate, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    content = Content(
        user_id=current_user.id,
        title=req.title,
        description=req.description,
        content_type=req.content_type
    )
    db.add(content)
    db.commit()
    db.refresh(content)
    
    return {
        "id": content.id,
        "title": content.title,
        "description": content.description,
        "content_type": content.content_type,
        "status": content.status,
        "created_at": content.created_at.isoformat()
    }

@app.get("/api/v1/contents")
def list_contents(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    contents = db.query(Content).filter(Content.user_id == current_user.id).order_by(Content.created_at.desc()).all()
    return [
        {
            "id": c.id,
            "title": c.title,
            "description": c.description,
            "content_type": c.content_type,
            "status": c.status,
            "created_at": c.created_at.isoformat()
        }
        for c in contents
    ]

@app.get("/api/v1/contents/{content_id}")
def get_content(content_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    content = db.query(Content).filter(Content.id == content_id, Content.user_id == current_user.id).first()
    if not content:
        raise HTTPException(status_code=404, detail="内容不存在")
    
    return {
        "id": content.id,
        "title": content.title,
        "description": content.description,
        "content_type": content.content_type,
        "status": content.status,
        "source_files": content.source_files,
        "generated_files": content.generated_files,
        "ai_settings": content.ai_settings,
        "created_at": content.created_at.isoformat()
    }

# AI Generation - Content (Phase 1: API优先，带快速fallback)
@app.post("/api/v1/ai/generate-script")
async def generate_script_endpoint(req: GenerateScriptRequest, current_user: User = Depends(get_current_user)):
    """生成文案/脚本 - 优先使用API，失败快速返回模拟数据"""
    import asyncio
    from app.services.content_generation import generate_script_prompt, parse_script_response, generate_mock_script
    
    prompt = generate_script_prompt(req)
    
    # 尝试调用API，但设置短超时（防止隧道断开）
    ai_response = None
    try:
        ai_response = await asyncio.wait_for(
            generate_copywriting(prompt, complexity="normal"),
            timeout=15.0  # 15秒超时
        )
    except asyncio.TimeoutError:
        print("DeepSeek API超时，使用模拟数据")
    except Exception as e:
        print(f"API调用失败: {e}")
    
    if ai_response:
        # 解析AI返回的内容
        result = parse_script_response(ai_response, req.platform)
        return {
            "title": result.title,
            "hook": result.hook,
            "script": result.script,
            "tags": result.tags,
            "platform": result.platform,
            "word_count": result.word_count,
        }
    else:
        # 使用模拟数据
        mock = generate_mock_script(req)
        return {
            "title": mock.title,
            "hook": mock.hook,
            "script": mock.script,
            "tags": mock.tags,
            "platform": mock.platform,
            "word_count": mock.word_count,
            "source": "mock"  # 标记为模拟数据
        }

@app.post("/api/v1/ai/generate-titles")
async def generate_titles_endpoint(req: GenerateTitlesRequest, current_user: User = Depends(get_current_user)):
    """生成标题"""
    try:
        # 使用API Providers生成标题
        prompt = f"请为'{req.topic}'生成{req.count}个吸引人的标题，适用于{req.platform}平台。"
        ai_response = await generate_copywriting(prompt, complexity="simple")
        
        if ai_response:
            # 解析标题
            titles = [line.strip() for line in ai_response.split('\n') if line.strip() and not line.startswith('#')]
            titles = titles[:req.count]
            if len(titles) < req.count:
                # 补充默认标题
                templates = [
                    f"{req.topic} - 这样做效果翻倍！",
                    f"99%的人不知道{req.topic}的正确做法",
                    f"关于{req.topic}，我花了3个月才悟出来的道理",
                ]
                titles.extend(templates[:(req.count - len(titles))])
            return {
                "titles": titles,
                "topic": req.topic,
                "platform": req.platform,
            }
        else:
            # Fallback
            templates = [f"{req.topic} - 爆款标题{i+1}" for i in range(req.count)]
            return {
                "titles": templates,
                "topic": req.topic,
                "platform": req.platform,
            }
    except Exception as e:
        # Fallback
        templates = [f"{req.topic} - 爆款标题{i+1}" for i in range(req.count)]
        return {
            "titles": templates,
            "topic": req.topic,
            "platform": req.platform,
        }

# AI Generation - Image (Phase 1: API优先)
@app.post("/api/v1/ai/generate-image")
async def generate_image_endpoint(req: GenerateImageRequest, current_user: User = Depends(get_current_user)):
    """AI生成图片 - Phase 1使用Replicate API"""
    try:
        # 优先使用Replicate API（高质量）
        if is_api_available("replicate"):
            image_url = await generate_image_replicate(req.prompt, req.width, req.height)
            if image_url:
                return {
                    "images": [{"url": image_url, "width": req.width, "height": req.height}],
                    "prompt": req.prompt,
                    "provider": "replicate",
                }
        
        # Fallback: 本地SD WebUI
        result = await generate_image(req.prompt, req.width, req.height, req.style, req.num_images)
        return {
            "images": [{"url": r.image_url, "width": r.width, "height": r.height} for r in result],
            "prompt": req.prompt,
            "provider": "local",
        }
    except Exception as e:
        # Fallback
        return {
            "images": [{"url": "", "width": req.width, "height": req.height}],
            "prompt": req.prompt,
            "error": str(e),
        }

@app.post("/api/v1/ai/edit-image")
async def edit_image_endpoint(req: ImageEditRequest, current_user: User = Depends(get_current_user)):
    """图片编辑（去背景、超清、动漫化等）"""
    import base64
    try:
        # 从URL获取图片数据
        image_data = None
        if req.image_url:
            async with httpx.AsyncClient() as client:
                response = await client.get(req.image_url)
                image_data = response.content
        elif req.image_data:
            image_data = base64.b64decode(req.image_data)
        
        if not image_data:
            raise HTTPException(status_code=400, detail="请提供图片URL或图片数据")
        
        result = await edit_image(image_data, req.operation, req.prompt)
        return {
            "image_data": base64.b64encode(result).decode(),
            "operation": req.operation,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"图片编辑失败: {str(e)}")

# AI Generation - Audio
@app.post("/api/v1/ai/generate-audio")
async def generate_audio_endpoint(req: GenerateAudioRequest, current_user: User = Depends(get_current_user)):
    """文字转语音"""
    try:
        result = await generate_audio(req)
        return {
            "audio_data": result.audio_data,
            "duration": result.duration,
            "voice_id": result.voice_id,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS生成失败: {str(e)}")

@app.post("/api/v1/ai/clone-voice")
async def clone_voice_endpoint(req: VoiceCloneRequest, current_user: User = Depends(get_current_user)):
    """声音克隆"""
    try:
        result = await clone_voice(req)
        return {
            "audio_data": result.audio_data,
            "duration": result.duration,
            "voice_id": result.voice_id,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"声音克隆失败: {str(e)}")

@app.post("/api/v1/ai/extract-audio")
async def extract_audio_endpoint(video_url: str, current_user: User = Depends(get_current_user)):
    """从视频提取音频"""
    import base64
    try:
        # 下载视频
        async with httpx.AsyncClient() as client:
            response = await client.get(video_url)
            video_data = response.content
        
        result = await extract_audio_from_video(video_data)
        return {
            "audio_data": base64.b64encode(result).decode(),
            "format": "mp3",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"音频提取失败: {str(e)}")

# AI Generation - Video
@app.post("/api/v1/ai/generate-video")
async def generate_video_endpoint(req: GenerateVideoRequest, current_user: User = Depends(get_current_user)):
    """AI生成视频"""
    try:
        result = await generate_video(req)
        return {
            "video_url": result.video_url,
            "video_data": result.video_data,
            "duration": result.duration,
            "width": result.width,
            "height": result.height,
            "fps": result.fps,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"视频生成失败: {str(e)}")

@app.post("/api/v1/ai/edit-video")
async def edit_video_endpoint(req: VideoEditRequest, current_user: User = Depends(get_current_user)):
    """视频编辑（翻译、字幕、动漫化、压缩）"""
    import base64
    try:
        # 下载视频
        video_data = None
        if req.video_url:
            async with httpx.AsyncClient() as client:
                response = await client.get(req.video_url)
                video_data = response.content
        
        if not video_data:
            raise HTTPException(status_code=400, detail="请提供视频URL")
        
        if req.operation == "translate":
            result = await translate_video(video_data, req.target_language or "en")
        elif req.operation == "subtitle":
            # 需要字幕文本
            raise HTTPException(status_code=400, detail="请提供字幕文本")
        elif req.operation == "cartoon":
            result = await cartoonize_video(video_data)
        elif req.operation == "compress":
            result = await compress_video(video_data)
        else:
            raise HTTPException(status_code=400, detail=f"不支持的操作: {req.operation}")
        
        return {
            "video_data": base64.b64encode(result).decode(),
            "operation": req.operation,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"视频编辑失败: {str(e)}")

# Publish
@app.post("/api/v1/publish")
async def publish_endpoint(req: PublishContentRequest, current_user: User = Depends(get_current_user)):
    """发布内容到指定平台"""
    try:
        result = await publish_content(req)
        return {
            "success": result.success,
            "platform": result.platform,
            "content_id": result.content_id,
            "publish_url": result.publish_url,
            "status": result.status,
            "error_message": result.error_message,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"发布失败: {str(e)}")

# Tools Library
@app.post("/api/v1/tools/download-video")
async def download_video_endpoint(req: VideoDownloadRequest, current_user: User = Depends(get_current_user)):
    """下载短视频"""
    try:
        result = await download_video(req.url, req.quality)
        return {
            "video_data": result.video_data,
            "title": result.title,
            "author": result.author,
            "duration": result.duration,
            "format": result.format,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"下载失败: {str(e)}")

@app.post("/api/v1/tools/extract-text")
async def extract_text_endpoint(req: ExtractTextRequest, current_user: User = Depends(get_current_user)):
    """从视频提取文案"""
    import base64
    try:
        video_data = None
        if req.video_url:
            async with httpx.AsyncClient() as client:
                response = await client.get(req.video_url)
                video_data = response.content
        elif req.video_data:
            video_data = base64.b64decode(req.video_data)
        
        if not video_data:
            raise HTTPException(status_code=400, detail="请提供视频URL或视频数据")
        
        result = await extract_text_from_video(video_data, req.language)
        return {
            "text": result.text,
            "segments": result.segments,
            "language": result.language,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"提取失败: {str(e)}")

@app.post("/api/v1/tools/remove-text")
async def remove_text_endpoint(req: RemoveTextRequest, current_user: User = Depends(get_current_user)):
    """去除图片文字"""
    import base64
    try:
        image_data = None
        if req.image_url:
            async with httpx.AsyncClient() as client:
                response = await client.get(req.image_url)
                image_data = response.content
        elif req.image_data:
            image_data = base64.b64decode(req.image_data)
        
        if not image_data:
            raise HTTPException(status_code=400, detail="请提供图片URL或图片数据")
        
        result = await remove_text_from_image(image_data, req.text_areas)
        return {
            "image_data": base64.b64encode(result).decode(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理失败: {str(e)}")

@app.post("/api/v1/tools/change-text")
async def change_text_endpoint(req: ChangeTextRequest, current_user: User = Depends(get_current_user)):
    """修改图片文字"""
    import base64
    try:
        image_data = None
        if req.image_url:
            async with httpx.AsyncClient() as client:
                response = await client.get(req.image_url)
                image_data = response.content
        elif req.image_data:
            image_data = base64.b64decode(req.image_data)
        
        if not image_data:
            raise HTTPException(status_code=400, detail="请提供图片URL或图片数据")
        
        result = await change_text_in_image(image_data, req.old_text, req.new_text, req.font)
        return {
            "image_data": base64.b64encode(result).decode(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理失败: {str(e)}")

@app.post("/api/v1/tools/image-to-cartoon")
async def image_to_cartoon_endpoint(req: ImageToCartoonRequest, current_user: User = Depends(get_current_user)):
    """图片转动漫"""
    import base64
    try:
        image_data = None
        if req.image_url:
            async with httpx.AsyncClient() as client:
                response = await client.get(req.image_url)
                image_data = response.content
        elif req.image_data:
            image_data = base64.b64decode(req.image_data)
        
        if not image_data:
            raise HTTPException(status_code=400, detail="请提供图片URL或图片数据")
        
        result = await image_to_cartoon(image_data, req.style)
        return {
            "image_data": base64.b64encode(result).decode(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理失败: {str(e)}")

@app.post("/api/v1/tools/video-to-cartoon")
async def video_to_cartoon_endpoint(req: VideoToCartoonRequest, current_user: User = Depends(get_current_user)):
    """视频转动漫"""
    import base64
    try:
        video_data = None
        if req.video_url:
            async with httpx.AsyncClient() as client:
                response = await client.get(req.video_url)
                video_data = response.content
        elif req.video_data:
            video_data = base64.b64decode(req.video_data)
        
        if not video_data:
            raise HTTPException(status_code=400, detail="请提供视频URL或视频数据")
        
        result = await video_to_cartoon(video_data, req.style)
        return {
            "video_data": base64.b64encode(result).decode(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理失败: {str(e)}")


@app.post("/api/v1/publish/schedule")
async def schedule_publish_endpoint(req: PublishContentRequest, current_user: User = Depends(get_current_user)):
    """定时发布"""
    try:
        result = await schedule_publish(req)
        return {
            "success": result.success,
            "platform": result.platform,
            "status": result.status,
            "schedule_time": req.schedule_time,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"定时发布失败: {str(e)}")

@app.get("/api/v1/publish/platforms")
async def get_platforms_endpoint(current_user: User = Depends(get_current_user)):
    """获取支持的发布平台列表"""
    platforms = await get_platform_status()
    return {"platforms": platforms}

@app.get("/api/v1/publish/account/{platform}")
async def get_account_endpoint(platform: str, current_user: User = Depends(get_current_user)):
    """获取平台账号信息"""
    account = await get_account_info(platform)
    if account:
        return {
            "platform": account.platform,
            "username": account.username,
            "followers_count": account.followers_count,
            "is_authenticated": account.is_authenticated,
        }
    else:
        return {"platform": platform, "is_authenticated": False}



# Platform accounts
@app.get("/api/v1/platforms")
def list_platforms(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    platforms = db.query(PlatformAccount).filter(PlatformAccount.user_id == current_user.id).all()
    return [
        {
            "id": p.id,
            "platform": p.platform,
            "account_name": p.account_name,
            "status": p.status,
            "followers_count": p.followers_count,
            "content_count": p.content_count
        }
        for p in platforms
    ]

@app.post("/api/v1/platforms")
def add_platform(platform: str, account_name: str, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    pa = PlatformAccount(
        user_id=current_user.id,
        platform=platform,
        account_name=account_name,
        status="pending_auth"
    )
    db.add(pa)
    db.commit()
    db.refresh(pa)
    return {"id": pa.id, "platform": platform, "account_name": account_name, "status": "pending_auth"}

# Trending topics
@app.get("/api/v1/trending")
def get_trending(platform: Optional[str] = None, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    query = db.query(TrendingTopic)
    if platform:
        query = query.filter(TrendingTopic.platform == platform)
    topics = query.order_by(TrendingTopic.heat_score.desc()).limit(20).all()
    
    return [
        {
            "id": t.id,
            "platform": t.platform,
            "topic": t.topic,
            "category": t.category,
            "heat_score": t.heat_score,
            "discovered_at": t.discovered_at.isoformat()
        }
        for t in topics
    ]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

# ==========================================
# Phase 1: API Providers Endpoints (快速上线)
# ==========================================

@app.get("/api/v1/ai/providers/status")
async def get_providers_status():
    """获取所有AI API提供商状态"""
    return {
        "providers": {
            "deepseek": {"available": is_api_available("deepseek"), "type": "国内", "function": "文案生成"},
            "openai": {"available": is_api_available("openai"), "type": "国际", "function": "文案生成"},
            "claude": {"available": is_api_available("claude"), "type": "国际", "function": "文案生成"},
            "replicate": {"available": is_api_available("replicate"), "type": "国际", "function": "图片/视频生成"},
            "elevenlabs": {"available": is_api_available("elevenlabs"), "type": "国际", "function": "TTS/声音"},
            "heygen": {"available": is_api_available("heygen"), "type": "国际", "function": "数字人"},
        }
    }
