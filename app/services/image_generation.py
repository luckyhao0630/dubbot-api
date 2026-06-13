from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from typing import Optional, List, Literal
import os
import httpx
import base64
from io import BytesIO

# 图片生成配置
IMAGE_API_CONFIG = {
    "openai": {
        "url": "https://api.openai.com/v1/images/generations",
        "key_env": "OPENAI_API_KEY",
    },
    "replicate": {
        "url": "https://api.replicate.com/v1/predictions",
        "key_env": "REPLICATE_API_KEY",
    },
    "stability": {
        "url": "https://api.stability.ai/v1/generation/stable-diffusion-xl-1024-v1-0/text-to-image",
        "key_env": "STABILITY_API_KEY",
    }
}

class GenerateImageRequest(BaseModel):
    prompt: str
    negative_prompt: Optional[str] = None
    width: int = 1024
    height: int = 1024
    num_images: int = 1
    style: Optional[str] = None  # 动漫、写实、油画等
    
class ImageEditRequest(BaseModel):
    operation: Literal["remove_bg", "upscale", "cartoon", "erase_text", "super_resolution"]
    image_url: Optional[str] = None
    prompt: Optional[str] = None  # 用于超清修复或风格转换

class ImageResponse(BaseModel):
    image_url: str
    image_data: Optional[str] = None  # base64
    width: int
    height: int
    seed: Optional[int] = None

async def generate_image_openai(prompt: str, width: int = 1024, height: int = 1024, num_images: int = 1) -> List[ImageResponse]:
    """使用DALL-E 3生成图片"""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    
    size = f"{width}x{height}" if width == height else "1024x1024"
    
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            IMAGE_API_CONFIG["openai"]["url"],
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "dall-e-3",
                "prompt": prompt,
                "n": min(num_images, 4),
                "size": size,
                "quality": "standard",
            }
        )
        if response.status_code == 200:
            data = response.json()
            results = []
            for item in data.get("data", []):
                results.append(ImageResponse(
                    image_url=item.get("url", ""),
                    width=width,
                    height=height,
                ))
            return results
        else:
            raise HTTPException(status_code=500, detail=f"图片生成失败: {response.text}")

async def remove_background(image_data: bytes) -> bytes:
    """去除背景 - 使用rembg或API"""
    # 优先使用API服务
    api_key = os.environ.get("REMOVE_BG_API_KEY")
    if api_key:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                "https://api.remove.bg/v1.0/removebg",
                headers={"X-Api-Key": api_key},
                files={"image_file": ("image.png", BytesIO(image_data), "image/png")},
                data={"size": "auto"}
            )
            if response.status_code == 200:
                return response.content
    
    # 如果没有API key，返回错误（需要本地部署rembg）
    raise HTTPException(status_code=501, detail="背景移除需要配置API key或本地部署rembg")

async def upscale_image(image_data: bytes, scale: int = 2) -> bytes:
    """图片超分辨率 - 使用Real-ESRGAN或API"""
    # 可以使用Replicate API
    api_key = os.environ.get("REPLICATE_API_KEY")
    if api_key:
        # 调用Real-ESRGAN模型
        async with httpx.AsyncClient(timeout=60.0) as client:
            # 先创建prediction
            response = await client.post(
                "https://api.replicate.com/v1/predictions",
                headers={"Authorization": f"Token {api_key}", "Content-Type": "application/json"},
                json={
                    "version": "9283608cc3b7be6f5c89798d6de7f1b5d6f1e5e3b5c8f9a2e1d3b5c6f7a8b9c0",  # Real-ESRGAN版本
                    "input": {
                        "image": f"data:image/png;base64,{base64.b64encode(image_data).decode()}",
                        "scale": scale,
                    }
                }
            )
            if response.status_code == 201:
                prediction = response.json()
                # 轮询获取结果
                prediction_id = prediction["id"]
                for _ in range(30):  # 最多等待30秒
                    await asyncio.sleep(1)
                    status_response = await client.get(
                        f"https://api.replicate.com/v1/predictions/{prediction_id}",
                        headers={"Authorization": f"Token {api_key}"}
                    )
                    if status_response.status_code == 200:
                        status_data = status_response.json()
                        if status_data["status"] == "succeeded":
                            # 下载结果
                            output_url = status_data["output"]
                            image_response = await client.get(output_url)
                            return image_response.content
                        elif status_data["status"] == "failed":
                            raise HTTPException(status_code=500, detail="图片放大失败")
    
    raise HTTPException(status_code=501, detail="图片超分辨率需要配置API key或本地部署Real-ESRGAN")

async def generate_image(prompt: str, width: int = 1024, height: int = 1024, 
                        style: Optional[str] = None, num_images: int = 1) -> List[ImageResponse]:
    """图片生成主函数 - 优先使用API"""
    # 增强prompt（如果指定了风格）
    if style:
        prompt = f"{prompt}, {style} style, high quality, detailed"
    
    # 尝试使用OpenAI DALL-E
    try:
        result = await generate_image_openai(prompt, width, height, num_images)
        if result:
            return result
    except Exception as e:
        pass
    
    # 如果都失败，返回模拟数据（开发测试用）
    return [ImageResponse(
        image_url="",
        image_data=None,
        width=width,
        height=height,
        seed=42,
    )]

async def edit_image(image_data: bytes, operation: str, prompt: Optional[str] = None) -> bytes:
    """图片编辑主函数"""
    if operation == "remove_bg":
        return await remove_background(image_data)
    elif operation == "upscale" or operation == "super_resolution":
        return await upscale_image(image_data)
    elif operation == "cartoon":
        # 动漫风格转换 - 使用Stable Diffusion img2img
        raise HTTPException(status_code=501, detail="动漫风格转换即将支持")
    elif operation == "erase_text":
        # 文字擦除 - 使用inpainting
        raise HTTPException(status_code=501, detail="文字擦除即将支持")
    else:
        raise HTTPException(status_code=400, detail=f"不支持的操作: {operation}")
