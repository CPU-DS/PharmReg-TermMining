'''
@author: mohy
@Date: 2025-02-26
'''


from common.text_spliter import split_content_into_chunks
from common.max_match import MaxMatch
import json
import os
import random

from common.db_mysql import DBMySQL
from config.my_config_parser import MyConfigParser
import pandas as pd
config = MyConfigParser()

def anno_dataset(data: list[tuple[str, str]], terms: list[str]) -> pd.DataFrame:
    """
    根据人工术语表采用前后向最大匹配算法标注数据集
    :param data: 数据库查询结果列表，格式为[(filename, content), ...]
    :param terms: 术语列表
    :return: 标注后的DataFrame，包含input/output/filename三列
    """
    # 将查询结果转换为DataFrame
    df = pd.DataFrame(data, columns=['filename', 'content'])
    
    # 生成文本片段
    chunks_df = pd.DataFrame()
    for _, row in df.iterrows():
        chunks = split_content_into_chunks(row['content'])
        chunks_df = pd.concat([
            chunks_df,
            pd.DataFrame({
                'input': chunks,
                'filename': row['filename']
            })
        ], ignore_index=True)
    
    # 初始化最大匹配算法
    dic_max_length = max([len(term) for term in terms])
    mm = MaxMatch(dic=terms, max_len=dic_max_length)
    
    # 标注术语
    chunk_to_label = {}
    for chunk in chunks_df['input'].tolist():
        anno_terms = list(set(mm.match(chunk)))
        chunk_to_label[chunk] = ','.join(anno_terms)
    
    chunks_df['output'] = chunks_df['input'].map(chunk_to_label)
    return chunks_df[['input', 'output', 'filename']]


def split_dataset_and_format(
    dataset_df: pd.DataFrame,
    instruction: str,
    valid_size: float,
    test_size: float,
    save_dir: str
) -> dict[str, pd.DataFrame]:
    """
    数据集分割并保存为Alpaca格式
    :param dataset_df: 原始数据集DataFrame，包含input/output/filename三列
    :param instruction: 模型指令
    :param valid_size: 验证集比例
    :param test_size: 测试集比例
    :param save_dir: 保存目录，将alpaca格式的数据集保存到该目录下
    :return: 分割后的数据集字典，包含train/valid/test三个DataFrame
    """
    
    # 添加instruction列
    dataset_df['instruction'] = instruction
    
    # 按文件名分割数据集
    filenames = dataset_df['filename'].unique().tolist()
    random.seed(42)
    random.shuffle(filenames)
    
    # 计算分割点
    total_files = len(filenames)
    test_split = int(total_files * test_size)
    valid_split = int(total_files * (test_size + valid_size))
    
    # 分割文件名
    test_files = filenames[:test_split]
    valid_files = filenames[test_split:valid_split]
    train_files = filenames[valid_split:]
    
    # 创建数据集字典
    datasets = {
        'train': dataset_df[dataset_df['filename'].isin(train_files)],
        'valid': dataset_df[dataset_df['filename'].isin(valid_files)],
        'test': dataset_df[dataset_df['filename'].isin(test_files)]
    }

    # 保存xlsx格式
    os.makedirs(save_dir, exist_ok=True)
    for name, df in datasets.items():
        df.to_excel(os.path.join(save_dir, f'{name}.xlsx'), index=False)
    
    # 保存Alpaca格式
    for name, df in datasets.items():
        # 转换为Alpaca格式
        alpaca_data = []
        for _, row in df.iterrows():
            entry = {
                "instruction": row['instruction'],
                "input": row['input'],
                "output": row['output'] if not pd.isna(row['output']) else ""
            }
            alpaca_data.append(entry)
        
        # 保存JSON文件
        output_path = os.path.join(save_dir, f'{name}.json')
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(alpaca_data, f, indent=4, ensure_ascii=False)
    
    return datasets



if __name__ == '__main__':
    # 1、标注数据集
    connect_info = config.get_mysql_connect_info()
    db = DBMySQL(connect_info)

    content_sql = '''
    select full_name, content from source_content limit 15;
    '''
    content_res = db.select_by_sql(content_sql)

    terms_sql = '''
    select term from sft_dataset_term_vocab;
    '''
    term_res = db.select_by_sql(terms_sql)
    terms = [term[0] for term in term_res]
    
    annotated = anno_dataset(content_res, terms)
    print("\n标注后的数据集示例:")
    print(annotated['output'])
    

    # 2、分割数据集
    instruction = config.get_extract_prompt("user_prompt")
    valid_size, test_size = 0.1, 0.2
    save_dir = r"./data/datasets"
    datasets = split_dataset_and_format(annotated, instruction, valid_size, test_size, save_dir)

