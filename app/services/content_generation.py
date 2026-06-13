from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
from typing import Optional, List
import os
import httpx
import json

# 文案生成相关API

class GenerateScriptRequest(BaseModel):
    topic: str
    platform: str = "xiaohongshu"  # xiaohongshu, douyin, kuaishou, bilibili
    style: str = "casual"  # casual, professional, humorous, emotional,干货
    duration: Optional[int] = 60  # 视频时长（秒），仅视频脚本需要
    keywords: Optional[List[str]] = None

class GenerateScriptResponse(BaseModel):
    title: str
    hook: str
    script: str
    tags: List[str]
    platform: str
    word_count: int

class GenerateTitlesRequest(BaseModel):
    topic: str
    count: int = 5
    platform: str = "douyin"

class GenerateTitlesResponse(BaseModel):
    titles: List[str]
    topic: str
    platform: str

# 平台风格提示词模板
PLATFORM_TEMPLATES = {
    "xiaohongshu": {
        "style": "小红书风格：亲切、真实、种草感强，多用emoji，开头要有吸引力",
        "format": "标题 + 正文（分段，带emoji）+ 标签",
        "length": "300-800字",
    },
    "douyin": {
        "style": "抖音风格：口语化、节奏快、有悬念、直接说重点",
        "format": "钩子开头 + 内容 + 互动结尾",
        "length": "15-60秒脚本，100-300字",
    },
    "kuaishou": {
        "style": "快手风格：接地气、真实、老铁文化、直接",
        "format": "口语化讲述 + 互动",
        "length": "15-60秒脚本，100-300字",
    },
    "bilibili": {
        "style": "B站风格：专业但有趣、梗多、弹幕互动",
        "format": "开场白 + 内容 + 求三连",
        "length": "1-5分钟脚本，500-2000字",
    },
    "wechat": {
        "style": "公众号风格：深度、结构化、有干货、适合阅读",
        "format": "标题 + 导语 + 正文 + 总结 + 引导",
        "length": "1000-3000字",
    },
}

STYLE_DESCRIPTIONS = {
    "casual": "活泼轻松，像朋友聊天一样",
    "professional": "专业权威，有数据支撑",
    "humorous": "幽默搞笑，有梗有段子",
    "emotional": "情感共鸣，讲故事打动人",
    "干货": "纯干货输出，知识点密集",
}

async def call_openai_api(prompt: str, model: str = "gpt-4o") -> str:
    """调用OpenAI API"""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        # 如果没有API key，返回模拟数据（开发测试用）
        return None
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": "你是一个专业的自媒体文案创作助手，擅长创作各种平台的内容。"},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.8,
                "max_tokens": 2000,
            }
        )
        if response.status_code == 200:
            data = response.json()
            return data["choices"][0]["message"]["content"]
        else:
            raise HTTPException(status_code=500, detail=f"AI API调用失败: {response.status_code}")

def generate_script_prompt(req: GenerateScriptRequest) -> str:
    """生成脚本创作的提示词"""
    platform = PLATFORM_TEMPLATES.get(req.platform, PLATFORM_TEMPLATES["xiaohongshu"])
    style = STYLE_DESCRIPTIONS.get(req.style, STYLE_DESCRIPTIONS["casual"])
    
    keywords_str = ""
    if req.keywords:
        keywords_str = f"关键词：{', '.join(req.keywords)}\n"
    
    prompt = f"""请为{req.platform}平台创作一篇关于"{req.topic}"的文案。

要求：
- 平台风格：{platform['style']}
- 文案风格：{style}
- 格式：{platform['format']}
- 长度：{platform['length']}
{keywords_str}

请输出以下格式：

【标题】（5个候选标题，用换行分隔）

【钩子开头】（吸引注意力的前3句话）

【正文】（完整内容）

【标签】（5-10个相关标签，用#开头）
"""
    return prompt

def parse_script_response(content: str, platform: str) -> GenerateScriptResponse:
    """解析AI返回的文案内容"""
    lines = content.split("\n")
    
    title = ""
    hook = ""
    script = ""
    tags = []
    
    current_section = None
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        if "【标题】" in line or "标题：" in line:
            current_section = "title"
            continue
        elif "【钩子】" in line or "钩子" in line or "开头" in line:
            current_section = "hook"
            continue
        elif "【正文】" in line or "正文" in line or "内容" in line:
            current_section = "script"
            continue
        elif "【标签】" in line or "标签" in line or "Tag" in line:
            current_section = "tags"
            continue
        
        if current_section == "title" and not title:
            title = line.replace("1.", "").replace("2.", "").replace("3.", "").strip()
        elif current_section == "hook":
            hook += line + "\n"
        elif current_section == "script":
            script += line + "\n"
        elif current_section == "tags":
            # 提取标签
            tag_candidates = line.split()
            for tag in tag_candidates:
                tag = tag.strip("#，, ")
                if tag and len(tags) < 10:
                    tags.append(tag)
    
    # 如果没有解析到标题，用第一行作为标题
    if not title and lines:
        title = lines[0].strip()
    
    # 如果没有标签，生成默认标签
    if not tags:
        tags = ["自媒体", "创作", "AI", "内容营销"]
    
    return GenerateScriptResponse(
        title=title[:50] if title else "未命名文案",
        hook=hook[:200] if hook else "",
        script=script if script else content,
        tags=tags[:10],
        platform=platform,
        word_count=len(script) if script else len(content),
    )

# Mock数据生成（开发测试用，无API key时使用）
def generate_mock_script(req: GenerateScriptRequest) -> GenerateScriptResponse:
    """生成模拟文案数据"""
    platform_names = {
        "xiaohongshu": "小红书",
        "douyin": "抖音",
        "kuaishou": "快手", 
        "bilibili": "B站",
        "wechat": "公众号",
    }
    platform_name = platform_names.get(req.platform, req.platform)
    
    hooks = [
        f"姐妹们！今天必须跟你们分享这个{req.topic}的秘诀！",
        f"我发现了一个关于{req.topic}的惊天大秘密！",
        f"花了3个月研究{req.topic}，终于悟了！",
        f"99%的人不知道{req.topic}还能这样做！",
    ]
    
    titles = [
        f"关于{req.topic}，你必须知道的几件事",
        f"{req.topic} - 这样做效果翻倍！",
        f"99%的人不知道{req.topic}的正确做法",
        f"这个{req.topic}技巧，让我收入翻3倍",
    ]
    
    hook = hooks[hash(req.topic) % len(hooks)]
    title = titles[hash(req.topic + "title") % len(titles)]
    
    script = f"""{hook}

首先，{req.topic}的核心要点是什么？
1. 准备工作要做好
2. 关键步骤不能少
3. 小技巧让你事半功倍

接下来详细展开：
- 第一步：了解基础知识
- 第二步：掌握核心技巧
- 第三步：实战演练

最后总结：
这个{req.topic}的方法真的太好用了，建议收藏！

记得点赞关注，更多干货持续分享！"""
    
    tags = [req.topic, "爆款", "种草", "干货", "AI创作", "自媒体", "内容营销", "技巧分享", "教程", platform_name]
    
    return GenerateScriptResponse(
        title=title,
        hook=hook,
        script=script,
        tags=tags,
        platform=platform_name,
        word_count=len(script),
    )

async def generate_script(req: GenerateScriptRequest) -> GenerateScriptResponse:
    """生成文案主函数"""
    # 尝试调用AI API
    prompt = generate_script_prompt(req)
    ai_response = await call_openai_api(prompt)
    
    if ai_response:
        # 解析AI返回的内容
        return parse_script_response(ai_response, req.platform)
    else:
        # 使用模拟数据
        return generate_mock_script(req)

async def generate_titles(req: GenerateTitlesRequest) -> GenerateTitlesResponse:
    """生成标题"""
    templates = [
        f"{req.topic} - 这样做效果翻倍！",
        f"99%的人不知道{req.topic}的正确做法",
        f"关于{req.topic}，我花了3个月才悟出来的道理",
        f"{req.topic}的真相，原来我们都错了",
        f"这个{req.topic}技巧，让我收入翻3倍",
        f"{req.topic}入门到精通，一篇就够",
        f"为什么你的{req.topic}总是做不好？",
        f"{req.topic}这样做，小白也能变大神",
        f"震惊！{req.topic}居然还能这样玩",
        f"{req.topic}避坑指南，新手必看",
    ]
    
    # 根据topic和count选择标题
    count = min(req.count, len(templates))
    selected = templates[:count]
    
    return GenerateTitlesResponse(
        titles=selected,
        topic=req.topic,
        platform=req.platform,
    )
