import os
import base64
from fastapi import FastAPI, HTTPException, Depends, Body, UploadFile, File
from fastapi.responses import StreamingResponse
import httpx

# 初始化后端服务
app = FastAPI(title="魔搭ModelScope中转API | 文本+图文多模态完整版")

# 从平台环境变量读取密钥（安全隔离，不会上传代码泄露）
MS_KEY = os.getenv("MS_KEY")
# 自定义访问密码，防止陌生人调用你的接口
APP_SECRET = os.getenv("APP_SECRET")

# 校验环境变量是否配置成功
if not MS_KEY or not APP_SECRET:
    raise RuntimeError("请在平台后台配置 MS_KEY、APP_SECRET 两个环境变量！")

# 全局鉴权函数，所有接口强制校验密码
def auth_verify(token: str = Body(embed=True)):
    if token != APP_SECRET:
        raise HTTPException(status_code=401, detail="访问密钥错误，拒绝调用")

# 健康检测接口（测试服务是否启动）
@app.get("/ping")
def ping():
    return {"status": "running", "version": "full-text-image"}

# ====================== 1. 流式文本对话接口（OpenAI兼容） ======================
async def text_stream_generator(payload):
    headers = {
        "Authorization": f"Bearer {MS_KEY}",
        "Content-Type": "application/json"
    }
    # 修正：魔搭API正确域名 dashscope.aliyuncs.com
    async with httpx.AsyncClient(timeout=110.0) as client:
        async with client.stream(
            "POST",
            "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation",
            json=payload,
            headers=headers
        ) as res:
            async for chunk in res.aiter_bytes():
                # 修复SSE流式协议，必须拼接data前缀，前端才能正常解析
                yield f"data: {chunk.decode('utf-8')}\n\n"

@app.post("/v1/chat/completions", dependencies=[Depends(auth_verify)])
async def chat_stream(body: dict = Body(...)):
    send_data = {
        "model": body.get("model", "qwen-turbo"),
        "input": {"messages": body.get("messages", [])},
        "parameters": {
            "max_tokens": 1000,
            "stream": True,
            "result_format": "message"
        }
    }
    return StreamingResponse(
        text_stream_generator(send_data),
        media_type="text/event-stream"
    )

# ====================== 2. 通用文件上传接口 ======================
@app.post("/upload_file", dependencies=[Depends(auth_verify)])
async def upload_file(
    token: str = Body(embed=True),
    file: UploadFile = File(..., description="支持图片、文档txt/pdf等任意文件")
):
    # 限制单文件大小 10MB
    MAX_SIZE = 10 * 1024 * 1024
    file_content = await file.read()
    if len(file_content) > MAX_SIZE:
        raise HTTPException(status_code=400, detail="文件大小不能超过 10MB")

    return {
        "msg": "文件上传成功",
        "file_name": file.filename,
        "content_type": file.content_type,
        "file_size_bytes": len(file_content)
    }

# ====================== 3. 图片识图对话接口（对接魔搭多模态大模型） ======================
@app.post("/upload_image_chat", dependencies=[Depends(auth_verify)])
async def upload_image_chat(
    token: str = Body(embed=True),
    prompt: str = Body(embed=True, description="针对图片提问的文字，例如：描述图片内容、图里有什么"),
    image: UploadFile = File(..., description="仅支持 jpg/png/jpeg 格式图片")
):
    # 1. 校验图片格式
    allow_img_type = ["image/jpeg", "image/png", "image/jpg"]
    if image.content_type not in allow_img_type:
        raise HTTPException(status_code=400, detail="仅支持 jpg / png 格式图片")

    # 2. 读取图片二进制并限制大小
    img_bytes = await image.read()
    MAX_IMG_SIZE = 10 * 1024 * 1024
    if len(img_bytes) > MAX_IMG_SIZE:
        raise HTTPException(status_code=400, detail="图片文件不能超过 10MB")

    # 3. 二进制图片转 Base64 字符串（魔搭多模态接口必填格式）
    img_base64 = base64.b64encode(img_bytes).decode("utf-8")

    # 4. 组装魔搭多模态图文请求体
    request_payload = {
        "model": "qwen-vl-plus",
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": f"data:{image.content_type};base64,{img_base64}"}
                    ]
                }
            ]
        },
        "parameters": {
            "max_tokens": 1000,
            "stream": False
        }
    }

    # 5. 请求魔搭多模态 API（修正官方域名）
    headers = {
        "Authorization": f"Bearer {MS_KEY}",
        "Content-Type": "application/json"
    }
    try:
        async with httpx.AsyncClient(timeout=110.0) as client:
            resp = await client.post(
                url="https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
                json=request_payload,
                headers=headers
            )
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="魔搭接口请求超时，图片过大或网络波动")

    # 6. 处理返回结果，异常捕获
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=f"魔搭接口报错：{resp.text}")

    api_result = resp.json()

    # 标准化返回给前端
    return {
        "user_prompt": prompt,
        "model": "qwen-vl-plus",
        "image_file_name": image.filename,
        "ai_answer": api_result["Output"]["choices"][0]["message"]["content"],
        "request_id": api_result["RequestId"]
    }


