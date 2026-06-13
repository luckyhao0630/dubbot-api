import pytest
from fastapi.testclient import TestClient
from app.main import app, Base, engine
import time

client = TestClient(app)

# Setup test database
Base.metadata.create_all(bind=engine)

def get_unique_email():
    """生成唯一邮箱地址"""
    return f"test_{int(time.time() * 1000)}@example.com"

def test_health_check():
    """测试健康检查端点"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "dubbot" in data["service"]

def test_register_user():
    """测试用户注册"""
    email = get_unique_email()
    response = client.post("/api/v1/auth/register", json={
        "email": email,
        "password": "test123",
        "display_name": "Test User"
    })
    assert response.status_code == 200
    data = response.json()
    assert "token" in data
    assert data["email"] == email

def test_login_user():
    """测试用户登录"""
    # 先注册
    email = get_unique_email()
    client.post("/api/v1/auth/register", json={
        "email": email,
        "password": "test123",
        "display_name": "Login Test"
    })
    
    # 再登录
    response = client.post("/api/v1/auth/login", json={
        "email": email,
        "password": "test123"
    })
    assert response.status_code == 200
    data = response.json()
    assert "token" in data
    assert "user" in data
    assert data["user"]["email"] == email

def test_generate_script():
    """测试生成文案"""
    # 注册并获取token
    email = get_unique_email()
    reg_response = client.post("/api/v1/auth/register", json={
        "email": email,
        "password": "test123",
        "display_name": "Script Test"
    })
    token = reg_response.json()["token"]
    
    # 生成脚本
    response = client.post("/api/v1/ai/generate-script", json={
        "topic": "AI工具推荐",
        "platform": "小红书",
        "style": "干货",
        "duration": 60
    }, headers={"Authorization": f"Bearer {token}"})
    
    assert response.status_code == 200
    data = response.json()
    assert "title" in data
    assert "script" in data

def test_generate_titles():
    """测试生成标题"""
    # 注册并获取token
    email = get_unique_email()
    reg_response = client.post("/api/v1/auth/register", json={
        "email": email,
        "password": "test123",
        "display_name": "Titles Test"
    })
    token = reg_response.json()["token"]
    
    # 生成标题
    response = client.post("/api/v1/ai/generate-titles", json={
        "topic": "夏季护肤",
        "count": 5,
        "platform": "小红书"
    }, headers={"Authorization": f"Bearer {token}"})
    
    assert response.status_code == 200
    data = response.json()
    assert "titles" in data
    assert len(data["titles"]) == 5

def test_api_providers_status():
    """测试API Providers状态"""
    response = client.get("/api/v1/ai/providers/status")
    assert response.status_code == 200
    data = response.json()
    assert "providers" in data
    assert "deepseek" in data["providers"]
    assert "openai" in data["providers"]

def test_dashboard():
    """测试仪表盘"""
    # 注册并获取token
    email = get_unique_email()
    reg_response = client.post("/api/v1/auth/register", json={
        "email": email,
        "password": "test123",
        "display_name": "Dashboard Test"
    })
    token = reg_response.json()["token"]
    
    # 获取仪表盘
    response = client.get("/api/v1/dashboard", headers={
        "Authorization": f"Bearer {token}"
    })
    
    assert response.status_code == 200
    data = response.json()
    assert "stats" in data
    assert "tasks" in data
    assert "hotspots" in data

def test_content_crud():
    """测试内容CRUD"""
    # 注册并获取token
    email = get_unique_email()
    reg_response = client.post("/api/v1/auth/register", json={
        "email": email,
        "password": "test123",
        "display_name": "Content Test"
    })
    token = reg_response.json()["token"]
    
    # 创建内容
    create_response = client.post("/api/v1/contents", json={
        "title": "测试内容",
        "description": "这是一个测试内容",
        "content_type": "video"
    }, headers={"Authorization": f"Bearer {token}"})
    
    assert create_response.status_code == 200
    content_id = create_response.json()["id"]
    
    # 列表内容
    list_response = client.get("/api/v1/contents", headers={
        "Authorization": f"Bearer {token}"
    })
    
    assert list_response.status_code == 200
    assert len(list_response.json()) > 0
    
    # 获取内容
    get_response = client.get(f"/api/v1/contents/{content_id}", headers={
        "Authorization": f"Bearer {token}"
    })
    
    assert get_response.status_code == 200
    assert get_response.json()["title"] == "测试内容"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
