# 导入必要的库：FastAPI用于构建API，UploadFile和File用于处理文件上传
from fastapi import FastAPI, UploadFile, File
# 导入os库用于文件路径和目录操作
import os
# 导入List用于类型提示
from typing import List
# 导入nltk库用于自然语言处理
import nltk
# 从nltk导入sent_tokenize用于句子分割
from nltk.tokenize import sent_tokenize
# 导入uuid用于生成唯一文件ID
import uuid

# 创建FastAPI应用实例
app = FastAPI()

# 定义文件上传目录
UPLOAD_DIR = "uploaded_docs"
# 创建上传目录（如果不存在则创建）
os.makedirs(UPLOAD_DIR, exist_ok=True)

def semantic_split(text: str, window_size: int = 5, overlap: int = 2) -> List[str]:
    """
    基于语义的文本切分，支持重叠窗口和上下文保持
    window_size: 每个窗口包含的句子数
    overlap: 窗口重叠的句子数
    """
    # 将文本分割成句子列表
    sentences = sent_tokenize(text)
    # 用于存储切分后的文本块
    chunks = []
    # 初始化索引
    i = 0
    # 循环切分句子列表
    while i < len(sentences):
        # 截取从i开始的window_size个句子作为一个块
        chunk = sentences[i:i+window_size]
        # 将句子列表合并成字符串并添加到chunks
        chunks.append(" ".join(chunk))
        # 更新索引，考虑重叠部分（每次移动window_size - overlap个位置）
        i += window_size - overlap
    # 返回切分后的文本块列表
    return chunks

def parse_document(file_path: str) -> str:
    """
    简单文档解析，支持txt和docx
    """
    # 如果是txt文件
    if file_path.endswith('.txt'):
        # 以UTF-8编码读取文件内容并返回
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    # 如果是docx文件
    elif file_path.endswith('.docx'):
        try:
            # 动态导入python-docx库的Document类
            from docx import Document
        except ImportError:
            # 如果导入失败，抛出运行时错误提示安装库
            raise RuntimeError("请先安装python-docx库: pip install python-docx")
        # 读取docx文件
        doc = Document(file_path)
        # 提取所有段落文本并拼接成字符串返回
        return "\n".join([p.text for p in doc.paragraphs])
    else:
        # 不支持的文件类型，抛出值错误
        raise ValueError("仅支持txt和docx文件")

# 定义POST类型的/upload/接口
@app.post("/upload/")
# 异步处理函数，接收上传的文件和可选的窗口大小、重叠数参数
async def upload_file(file: UploadFile = File(...), window_size: int = 5, overlap: int = 2):
    # 生成唯一的文件ID
    file_id = str(uuid.uuid4())
    # 构建文件保存路径（上传目录 + 唯一ID_原始文件名）
    file_location = os.path.join(UPLOAD_DIR, f"{file_id}_{file.filename}")
    # 将上传的文件内容写入到本地文件
    with open(file_location, "wb") as f:
        f.write(await file.read())
    # 文档解析
    try:
        # 调用parse_document解析文件内容为文本
        text = parse_document(file_location)
    except Exception as e:
        # 如果解析出错，返回错误信息
        return {"error": str(e)}
    # 语义切分
    try:
        # 调用semantic_split对文本进行切分
        chunks = semantic_split(text, window_size, overlap)
    except Exception as e:
        # 如果切分出错，返回错误信息
        return {"error": "语义切分失败: " + str(e)}
    # TODO: 嵌入处理、存储（待完成的功能）
    # 返回处理结果
    return {
        "filename": file.filename,
        "file_id": file_id,
        "chunks": chunks,
        "chunk_count": len(chunks),
        "status": "uploaded and processed"
    }