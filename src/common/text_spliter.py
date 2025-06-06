'''
@author: mohy
@Date: 2025-02-26
'''

'''
文本分割器
'''
import re

def split_content_into_chunks(content, chunk_size=256):
    # 使用正则表达式按中文/英文句子分割（保留标点）
    sentences = [s.strip() for s in re.split(r'(?<=[。！？.!?])', content) if s.strip()]
    
    chunks = []
    current_chunk = []
    current_length = 0
    
    for sentence in sentences:
        sentence_length = len(sentence)
        
        # 如果当前句子本身超过 chunk_size，特殊处理
        if sentence_length > chunk_size:
            if current_chunk:
                chunks.append("".join(current_chunk))
                current_chunk = []
                current_length = 0
            chunks.append(sentence)
            continue
            
        # 检查是否超过当前 chunk 容量
        if current_length + sentence_length <= chunk_size:
            current_chunk.append(sentence)
            current_length += sentence_length
        else:
            if current_chunk:
                chunks.append("".join(current_chunk))
            current_chunk = [sentence]
            current_length = sentence_length
    
    # 添加最后一个 chunk
    if current_chunk:
        chunks.append("".join(current_chunk))
    
    return chunks