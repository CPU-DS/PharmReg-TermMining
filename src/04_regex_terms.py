'''
@author: mohy
@Date: 2025-02-26
'''

'''
采用正则方法提取所有文本中含有（英文，缩写）的术语，得到一个文件，包含（文件名，原文，英文，中文，缩写）列
'''
import re
from common.db_mysql import DBMySQL
from config.my_config_parser import MyConfigParser
my_config = MyConfigParser()
from common.text_spliter import split_content_into_chunks
from common.llm_client import OllamaClient
import pandas as pd
import os
from pathlib import Path


def regex_english_and_abbrev(text):
    pattern = r'[（(]((?=.*[a-z])[A-Za-z\s]+)[，,][\s]*([A-Za-z-]+)[)）]'
    matches = re.findall(pattern, text)
    return matches

def get_data():
    # 获取原始文本数据
    db = DBMySQL(my_config.get_mysql_connect_info())
    sql = f"""
    SELECT sc.full_name, sc.content
    FROM source_content sc
    WHERE sc.full_name REGEXP '^[0-9]' limit 100;
    """
    results = db.select_by_sql(sql)
    print(f"数据查询结束, 一共获取到 {len(results)} 个文件")
    data_rows = []
    for full_name, content in results:
        chunks = split_content_into_chunks(content)
        for chunk in chunks:
            data_rows.append({
                "file_name": full_name,
                "input": chunk
            })
    return pd.DataFrame(data_rows)

def output_is_legal(output, text):
    # 空值不合法
    if not output:
        return False
    if not str(output) in text:
        return False
    # output中不能包含括号、英文字符、换行符
    pattern = r'^[^\uFF08\uFF09()\n\ra-zA-Z]*$'
    if not re.fullmatch(pattern, output):
        return False
    return True


def regex_terms(data, client, output_path, max_retry=3):
    # 初始化配置
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    text_to_file = {row['input']: row['file_name'] for _, row in data.iterrows()}
    sys_prompt = my_config.get_regex_prompt("system_prompt")
    user_prompt = my_config.get_regex_prompt("user_prompt")
    
    # 加载历史结果文件
    processed_texts = set()
    results = []
    if Path(output_path).exists():
        existing_df = pd.read_excel(output_path)
        processed_texts = set(existing_df["原文"].unique())
        results = existing_df.to_dict('records')
    
    # 正则匹配英文呢、缩写，llm匹配中文
    for idx, text in enumerate([t for t in data["input"].unique() if t not in processed_texts], 1):
        try:
            matches = regex_english_and_abbrev(text)
            if not matches:
                continue
            
            # 正则匹配英文和缩写
            current_batch = []
            for eng, abbrev in matches:
                output = '初始化值 init value'
                try_num = 0
                while (not output_is_legal(output, text)) and (try_num < max_retry):
                    output, _ = client.generate(
                        queries={"english": eng, "text": text},
                        instruction=user_prompt,
                        system=sys_prompt
                    )
                    output = output[0]  # 单条输入时，返回的列表中取第一条
                    try_num += 1
                
                print(f"英文：{eng}，中文：{output}，缩写：{abbrev}")
                if output_is_legal(output, text):
                    current_batch.append({
                        "文件名": text_to_file.get(text, ""),
                        "原文": text,
                        "英文": eng,
                        "中文": output,
                        "缩写": abbrev
                    })
            
            # 统一保存逻辑
            if current_batch:
                results.extend(current_batch)
                pd.DataFrame(results).to_excel(output_path, index=False)
            
        except Exception as e:
            if results:  # 异常处理保持内联
                pd.DataFrame(results).to_excel(output_path, index=False)
            print(f"处理失败: {str(e)}\n已保存当前进度")
            raise


if __name__ == '__main__':
    output_path = os.path.join(my_config.get_root_dir(), "data/output/正则匹配术语.xlsx")
    client = OllamaClient("qwen2.5:7b-instruct-fp16")
    data = get_data()
    regex_terms(data, client, output_path)