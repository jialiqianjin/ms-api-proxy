import os
from fastapi import FastAPI, HTTPException, Depends, Body, UploadFile, File
from fastapi.responses import StreamingResponse
import httpx

# 初始化后端服务
app = FastAPI(title="魔搭ModelScope中转API | 支持图文上传")

# 从平台环境变量读取密钥
MS_KEY = os.getenv("MS_KEY")
APP_SECRET = os.getenv("APP_SECRET")

# 校验环境变量
if not MS_KEY or not APP_SECRET:
    raise RuntimeError("请配置 MS_KEY、APP_SECRET 环境变量！")

# 全局鉴权
def auth_verify(token: str = Body(embed=True)):
    if token != APP_SECRET:
        raise HTTPException(status_code=401, detail="访问密钥错误，拒绝调用")

# 健康检测
@app.get("/ping")
def ping():
    return {"status": "running"}

# ---------------------- 1. 流式对话接口（原有OpenAI兼容对话） ----------------------
async def stream_generator(payload):
    headers = {
        "Authorization": f"Bearer {MS_KEY}",
        "Content-Type": "application/json"
    }
    async with httpx.AsyncClient(timeout=110.0) as client:
        async with client.stream(
            "POST",
            "https://modelscope.cn/api/v1/services/aigc/text-generation/generation",
            json=payload,
            headers=headers
        ) as res:
            async for chunk in res.aiter_bytes():
                yield chunk.decode("utf-8")

@app.post("/v1/chat/completions", dependencies=[Depends(auth_verify)])
async def chat_stream(body: dict = Body(...)):
    send_data = {
        "model": body.get("model", "qwen-turbo"),
        "input": {"messages": body.get("messages", [])},
        "parameters": {
            "max_tokens": 1000,
            "stream": True
        }
    }
    return StreamingResponse(
        stream_generator(send_data),
        media_type="text/event-stream"
    )

# ---------------------- 2. 图片/文件上传接口（新增） ----------------------
@app.post("/upload_file", dependencies=[Depends(auth_verify)])
async def upload_file(
    token: str = Body(embed=True),
    file: UploadFile = File(..., description="支持图片jpg/png、文档txt/pdf等")
):
    # 限制文件大小 10MB
    MAX_SIZE = 10 * 1024 * 1024
    file_content = await file.read()
    if len(file_content) > MAX_SIZE:
        raise HTTPException(status_code=400, detail="文件不能超过10MB")
    
    # 获取基础信息
    filename = file.filename
    content_type = file.content_type

    # 图片/文件二进制数据，你可以在这里：
    # 方案1：直接传给魔搭多模态识图模型
    # 方案2：临时存储、上传对象存储、解析文本内容
    return {
        "msg": "文件上传成功",
        "file_name": filename,
        "content_type": content_type,
        "file_size_bytes": len(file_content)
    }

# ---------------------- 3. 单独图片识图专用接口 ----------------------
@app.post("/upload_image_chat", dependencies=[Depends(auth_verify)])
async def upload_image_chat(
    token: str = Body(embed=True),
    prompt: str = Body(embed=True, description="针对图片提问的文字"),
    image: UploadFile = File(..., description="仅上传图片 jpg/png")
):
    # 仅允许图片格式
    allow_img_type = ["image/jpeg", "image/png", "image/jpg"]
    if image.content_type not in allow_img_type:
        raise HTTPException(status_code=400, detail="仅支持 jpg/png 图片")
    
    img_bytes = await image.read()
    if len(img_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="图片不能超过10MB")

    # 此处可扩展：调用魔搭多模态图文大模型，传入图片二进制+prompt提问
    return {
        "prompt": prompt,
        "msg": "图片接收完成，可对接多模态模型识别"
    }

