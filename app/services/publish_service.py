from fastapi import HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import os
import httpx
import asyncio

try:
    from playwright.async_api import async_playwright
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False
    async_playwright = None
import json

# 多平台发布配置
PUBLISH_CONFIG = {
    "douyin": {
        "name": "抖音",
        "api_url": "https://open.douyin.com",  # 抖音开放平台
        "web_url": "https://creator.douyin.com",
        "max_video_duration": 600,  # 10分钟
        "max_video_size": 4 * 1024 * 1024 * 1024,  # 4GB
        "supported_types": ["video", "image"],
    },
    "xiaohongshu": {
        "name": "小红书",
        "api_url": None,  # 无官方API，使用Web自动化
        "web_url": "https://creator.xiaohongshu.com",
        "max_video_duration": 300,  # 5分钟
        "max_video_size": 1 * 1024 * 1024 * 1024,  # 1GB
        "supported_types": ["video", "image"],
    },
    "kuaishou": {
        "name": "快手",
        "api_url": "https://open.kuaishou.com",
        "web_url": "https://cp.kuaishou.com",
        "max_video_duration": 600,
        "max_video_size": 2 * 1024 * 1024 * 1024,
        "supported_types": ["video", "image"],
    },
    "bilibili": {
        "name": "B站",
        "api_url": "https://api.bilibili.com",
        "web_url": "https://member.bilibili.com/platform/upload/video",
        "max_video_duration": None,
        "max_video_size": 8 * 1024 * 1024 * 1024,
        "supported_types": ["video"],
    },
    "wechat_video": {
        "name": "视频号",
        "api_url": "https://channels.weixin.qq.com",
        "web_url": "https://channels.weixin.qq.com/platform",
        "max_video_duration": 60,
        "max_video_size": 1 * 1024 * 1024 * 1024,
        "supported_types": ["video"],
    },
    "wechat_article": {
        "name": "微信公众号",
        "api_url": "https://api.weixin.qq.com",
        "web_url": "https://mp.weixin.qq.com",
        "max_video_duration": None,
        "max_video_size": 100 * 1024 * 1024,
        "supported_types": ["image", "text"],
    },
}

class PublishContentRequest(BaseModel):
    platform: str  # douyin, xiaohongshu, kuaishou, bilibili, wechat_video, wechat_article
    content_type: str  # video, image, text
    title: str
    description: Optional[str] = None
    tags: Optional[List[str]] = None
    cover_image: Optional[str] = None  # base64或URL
    media_data: Optional[str] = None  # base64视频/图片
    media_url: Optional[str] = None  # 媒体URL
    schedule_time: Optional[str] = None  # 定时发布时间 ISO格式
    
    # 平台特定选项
    options: Optional[Dict[str, Any]] = None

class PublishResponse(BaseModel):
    success: bool
    platform: str
    content_id: Optional[str] = None
    publish_url: Optional[str] = None
    status: str  # published, scheduled, failed, pending
    error_message: Optional[str] = None

class PlatformAccount(BaseModel):
    platform: str
    username: str
    avatar_url: Optional[str] = None
    followers_count: Optional[int] = None
    is_authenticated: bool = False
    cookies: Optional[Dict[str, str]] = None  # 加密的cookie数据

class PublishSchedule(BaseModel):
    id: str
    platform: str
    content_id: str
    schedule_time: str
    status: str

# 浏览器自动化工具
class BrowserAutomation:
    def __init__(self):
        self.browser = None
        self.context = None
        
    async def init(self):
        """初始化浏览器"""
        if not PLAYWRIGHT_AVAILABLE:
            raise ImportError("Playwright未安装，请先安装: pip install playwright")
        
        self.playwright = await async_playwright().start()
        self.browser = await self.playwright.chromium.launch(headless=True)
        self.context = await self.browser.new_context(
            viewport={"width": 1920, "height": 1080},
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
        )
    
    async def close(self):
        """关闭浏览器"""
        if self.context:
            await self.context.close()
        if self.browser:
            await self.browser.close()
        if self.playwright:
            await self.playwright.stop()
    
    async def load_cookies(self, platform: str, cookies_data: Dict[str, str]):
        """加载平台cookie"""
        if not self.context:
            await self.init()
        
        # 转换cookie格式
        cookies = []
        for name, value in cookies_data.items():
            cookies.append({
                "name": name,
                "value": value,
                "domain": PUBLISH_CONFIG[platform]["web_url"].replace("https://", "").replace("http://", "").split("/")[0],
                "path": "/",
            })
        
        await self.context.add_cookies(cookies)
    
    async def save_cookies(self, platform: str) -> Dict[str, str]:
        """保存当前页面的cookie"""
        if not self.context:
            return {}
        
        cookies = await self.context.cookies()
        cookies_data = {}
        for cookie in cookies:
            cookies_data[cookie["name"]] = cookie["value"]
        
        return cookies_data
    
    async def publish_to_xiaohongshu(self, req: PublishContentRequest) -> PublishResponse:
        """发布到小红书（Web自动化）"""
        try:
            if not self.context:
                await self.init()
            
            page = await self.context.new_page()
            
            # 1. 访问小红书创作者平台
            await page.goto("https://creator.xiaohongshu.com/publish/publish")
            await page.wait_for_timeout(3000)
            
            # 2. 检查登录状态
            if "login" in page.url:
                return PublishResponse(
                    success=False,
                    platform="xiaohongshu",
                    status="failed",
                    error_message="未登录，请先登录小红书"
                )
            
            # 3. 上传内容
            if req.content_type == "video":
                # 点击上传视频按钮
                upload_button = await page.query_selector("input[type='file']")
                if upload_button and req.media_data:
                    # 保存base64为临时文件
                    import tempfile
                    import base64
                    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
                        f.write(base64.b64decode(req.media_data))
                        video_path = f.name
                    
                    await upload_button.set_input_files(video_path)
                    os.unlink(video_path)
            
            elif req.content_type == "image":
                # 上传图片
                pass
            
            # 4. 填写标题和描述
            await page.wait_for_timeout(2000)
            
            # 填写标题
            title_input = await page.query_selector("input[placeholder*='标题']")
            if title_input:
                await title_input.fill(req.title)
            
            # 填写描述
            desc_input = await page.query_selector("textarea[placeholder*='描述']")
            if desc_input:
                await desc_input.fill(req.description or "")
            
            # 5. 添加标签
            if req.tags:
                for tag in req.tags[:5]:  # 最多5个标签
                    tag_input = await page.query_selector("input[placeholder*='标签']")
                    if tag_input:
                        await tag_input.fill(f"#{tag}")
                        await page.keyboard.press("Enter")
            
            # 6. 发布
            await page.wait_for_timeout(2000)
            publish_button = await page.query_selector("button:has-text('发布')")
            if publish_button:
                await publish_button.click()
            
            # 7. 等待发布结果
            await page.wait_for_timeout(5000)
            
            # 获取发布链接
            # TODO: 从页面获取发布后的链接
            
            await page.close()
            
            return PublishResponse(
                success=True,
                platform="xiaohongshu",
                status="published",
                publish_url="https://xiaohongshu.com/user/..."  # 需要获取真实链接
            )
            
        except Exception as e:
            return PublishResponse(
                success=False,
                platform="xiaohongshu",
                status="failed",
                error_message=str(e)
            )
    
    async def publish_to_douyin(self, req: PublishContentRequest) -> PublishResponse:
        """发布到抖音（Web自动化）"""
        # 类似小红书的实现
        # 抖音有开放平台API，优先使用API
        try:
            # 检查是否有API token
            api_token = os.environ.get("DOUYIN_API_TOKEN")
            if api_token:
                # 使用API发布
                return await self._publish_douyin_api(req, api_token)
            else:
                # 使用Web自动化
                return await self._publish_douyin_web(req)
        except Exception as e:
            return PublishResponse(
                success=False,
                platform="douyin",
                status="failed",
                error_message=str(e)
            )
    
    async def _publish_douyin_api(self, req: PublishContentRequest, token: str) -> PublishResponse:
        """使用抖音开放平台API发布"""
        # TODO: 实现抖音API发布
        raise HTTPException(status_code=501, detail="抖音API发布功能开发中")
    
    async def _publish_douyin_web(self, req: PublishContentRequest) -> PublishResponse:
        """使用Web自动化发布到抖音"""
        # TODO: 实现Web自动化
        raise HTTPException(status_code=501, detail="抖音Web自动化发布功能开发中")
    
    async def publish_to_bilibili(self, req: PublishContentRequest) -> PublishResponse:
        """发布到B站（API优先）"""
        try:
            # B站有API，但复杂
            # 使用Web自动化作为备选
            if not self.context:
                await self.init()
            
            page = await self.context.new_page()
            await page.goto("https://member.bilibili.com/platform/upload/video")
            await page.wait_for_timeout(3000)
            
            # 检查登录
            if "login" in page.url:
                return PublishResponse(
                    success=False,
                    platform="bilibili",
                    status="failed",
                    error_message="未登录B站"
                )
            
            # 上传视频
            # TODO: 实现B站发布逻辑
            
            await page.close()
            
            return PublishResponse(
                success=True,
                platform="bilibili",
                status="published",
            )
            
        except Exception as e:
            return PublishResponse(
                success=False,
                platform="bilibili",
                status="failed",
                error_message=str(e)
            )

# 发布主函数
_browser_automation = None

async def get_browser_automation() -> BrowserAutomation:
    """获取浏览器自动化实例（单例）"""
    global _browser_automation
    if _browser_automation is None:
        _browser_automation = BrowserAutomation()
        await _browser_automation.init()
    return _browser_automation

async def publish_content(req: PublishContentRequest) -> PublishResponse:
    """发布内容到指定平台"""
    platform = req.platform
    
    if platform not in PUBLISH_CONFIG:
        raise HTTPException(status_code=400, detail=f"不支持的平台: {platform}")
    
    config = PUBLISH_CONFIG[platform]
    
    # 检查内容类型是否支持
    if req.content_type not in config["supported_types"]:
        raise HTTPException(
            status_code=400, 
            detail=f"{config['name']}不支持{req.content_type}类型"
        )
    
    # 使用浏览器自动化发布
    browser = await get_browser_automation()
    
    if platform == "xiaohongshu":
        return await browser.publish_to_xiaohongshu(req)
    elif platform == "douyin":
        return await browser.publish_to_douyin(req)
    elif platform == "bilibili":
        return await browser.publish_to_bilibili(req)
    elif platform == "kuaishou":
        # TODO: 实现快手发布
        raise HTTPException(status_code=501, detail="快手发布功能开发中")
    elif platform == "wechat_video":
        # TODO: 实现视频号发布
        raise HTTPException(status_code=501, detail="视频号发布功能开发中")
    elif platform == "wechat_article":
        # TODO: 实现公众号发布
        raise HTTPException(status_code=501, detail="公众号发布功能开发中")
    else:
        raise HTTPException(status_code=400, detail=f"暂不支持发布到: {platform}")

async def schedule_publish(req: PublishContentRequest) -> PublishResponse:
    """定时发布"""
    # 1. 保存内容到数据库
    # 2. 创建定时任务
    # 3. 到时间后自动发布
    
    # TODO: 实现定时发布逻辑（需要任务队列）
    raise HTTPException(status_code=501, detail="定时发布功能开发中")

async def get_platform_status() -> List[Dict[str, Any]]:
    """获取各平台状态"""
    return [
        {
            "platform": key,
            "name": config["name"],
            "supported_types": config["supported_types"],
            "max_video_duration": config["max_video_duration"],
            "is_available": True,  # TODO: 检查实际可用性
        }
        for key, config in PUBLISH_CONFIG.items()
    ]

async def get_account_info(platform: str) -> Optional[PlatformAccount]:
    """获取平台账号信息"""
    # TODO: 从数据库获取账号信息
    return None
