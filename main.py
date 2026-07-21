import os
from fastapi import FastAPI, HTTPException, Depends, Body
from fastapi.responses import StreamingResponse
import httpx

# 初始化后端服务
app = FastAPI(title="魔搭ModelScope中转API | Zeabur部署版")

# 从平台环境变量读取密钥（安全隔离，不会上传代码泄露）
MS_KEY = os.getenv("MS_KEY")
# 自定义访问密码，防止陌生人调用你的接口
APP_SECRET = os.getenv("APP_SECRET")

# 校验环境变量是否配置成功
if not MS_KEY or not APP_SECRET:
    raise RuntimeError("请在Zeabur后台配置 MS_KEY、APP_SECRET 两个环境变量！")

# 全局鉴权函数，所有对话接口强制校验密码
def auth_verify(token: str = Body(embed=True)):
    if token != APP_SECRET:
        raise HTTPException(status_code=401, detail="访问密钥错误，拒绝调用")

# 兼容OpenAI格式流式对话接口（主流AI客户端通用）
@app.post("/v1/chat/completions", dependencies=[Depends(auth_verify)])
async def chat_stream(body: dict = Body(...)):
    headers = {
        "Authorization": f"Bearer {MS_KEY}",
        "Content-Type": "application/json"
    }
    try:
        async with httpx.AsyncClient(timeout=None) as client:
            resp = await client.post(
                "https://api-inference.mo
