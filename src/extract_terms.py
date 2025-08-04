'''
@author: mohy
@Date: 2025-01-10
'''

from common.db_mysql import DBMySQL
from config.my_config_parser import MyConfigParser
my_config = MyConfigParser()
from common.llm_client import HuggingFaceClient
from common.text_spliter import split_content_into_chunks
from common.utils import setup_logger
import pandas as pd
import numpy as np
import os
import torch
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import argparse
import time

def init_client(model_path, adapter_path):
    """每个子进程独立初始化客户端"""
    return HuggingFaceClient(model_path, adapter_path)

def predict(client, test_df, save_dir, chunk_id=None, batch_size=1):
    '''
    预测,实时保存和恢复机制（所有进程日志统一输出）
    :param chunk_id: 进程分块编号
    '''
    
    # 隔离存储路径设计
    if chunk_id is not None:
        save_dir = os.path.join(save_dir, f"chunk_{chunk_id}")
    os.makedirs(save_dir, exist_ok=True)
    temp_path = os.path.join(save_dir, "test_result_temp.xlsx")
    lock_path = temp_path + ".lock"

    # 原子性读取（通过文件锁）
    with FileLock(lock_path):
        if os.path.exists(temp_path):
            save_df = pd.read_excel(temp_path)
            merged = test_df.merge(save_df["input"], on="input", how="left", indicator=True)
            remaining_df = merged[merged["_merge"] == "left_only"].drop("_merge", axis=1)
        else:
            save_df = pd.DataFrame(columns=test_df.columns.tolist() + ["pred"])
            remaining_df = test_df.copy()

    print(f"[Process {chunk_id}] 剩余待处理: {len(remaining_df)}")


    if not remaining_df.empty:
        try:
            all_texts = remaining_df["input"].tolist()
            for i in range(0, len(all_texts), batch_size):
                input_texts = all_texts[i:i+batch_size]
                instructions = [my_config.get_extract_prompt("user_prompt")] * len(input_texts)
                systems = [my_config.get_extract_prompt("system_prompt")] * len(input_texts)
                print(f"开始处理batch：{len(input_texts)}")
                pred_outputs, _ = client.generate(
                    queries=input_texts,
                    instruction=instructions,
                    system=systems
                )
                new_rows = []
                for idx, (output, input_text) in enumerate(zip(pred_outputs, input_texts)):
                    output_util = OutputUtil(output)
                    processed_output = output_util.del_nested_short_terms(
                        output_util.del_not_in_chunk(
                            re.sub(r'<think>.*?<\/think>', '', output, flags=re.DOTALL).strip(),
                            input_text
                        ),
                        input_text
                    )
                    
                    new_row = remaining_df.iloc[idx].to_dict()
                    new_row["pred"] = processed_output
                    new_rows.append(new_row)
                    
                    current_count = len(save_df) + i + idx + 1
                    total_count = len(save_df) + len(remaining_df)
                    print(f"[Process {chunk_id}]【进度 {current_count}/{total_count}】: {processed_output}")

                with FileLock(lock_path):
                    updated_df = pd.concat([
                        pd.read_excel(temp_path) if os.path.exists(temp_path) else pd.DataFrame(),
                        pd.DataFrame(new_rows)
                    ])
                    updated_df.to_excel(temp_path, index=False)
                    
                print(f"[Process {chunk_id}] 批量完成 {len(new_rows)} 条")
            
        except Exception as e:
            print(f"[Process {chunk_id}] 批量处理失败: {str(e)}")
            raise

    return pd.read_excel(temp_path) if os.path.exists(temp_path) else pd.DataFrame()

def get_data():
    db = DBMySQL(my_config.get_mysql_connect_info())
    sql = f"""
    SELECT sc.full_name, sc.content
    FROM source_content sc
    LEFT JOIN term_dataset td ON sc.full_name = td.full_name
    WHERE td.full_name IS NULL
    AND sc.full_name REGEXP '^[0-9]';
    """
    results = db.select_by_sql(sql)
    print(f"数据查询结束, 一共获取到 {len(results)} 条数据")
    data_rows = []
    for full_name, content in results:
        chunks = split_content_into_chunks(content)
        for chunk in chunks:
            data_rows.append({
                "full_name": full_name,
                "input": chunk
            })
    return pd.DataFrame(data_rows)

def process_chunk(chunk_df, save_dir, chunk_id):
    """子进程处理函数"""
    try:
        client = init_client()  
        return predict(client, chunk_df, save_dir, chunk_id=chunk_id, batch_size=8)
    except Exception as e:
        print(f"子进程 {chunk_id} 失败: {str(e)}")
        raise

def split_and_process(test_df, save_dir, num_chunks=2):
    """主调度函数"""
    # 设置spawn方法（必须在main中调用）
    multiprocessing.set_start_method('spawn', force=True)
    
    chunks = np.array_split(test_df, num_chunks)
    os.makedirs(save_dir, exist_ok=True)

    with ProcessPoolExecutor(max_workers=num_chunks) as executor:
        futures = []
        for i, chunk in enumerate(chunks):
            future = executor.submit(
                process_chunk,
                chunk_df=chunk,
                save_dir=save_dir,
                chunk_id=i,
            )
            futures.append(future)
        
        results = []
        for future in futures:
            try:
                results.append(future.result())
            except Exception as e:
                print(f"分块处理异常: {str(e)}")
                exit()

    final_df = pd.concat(results)
    final_df.to_excel(os.path.join(save_dir, "final_result.xlsx"), index=False)
    print(f"处理完成，结果保存在 {os.path.join(save_dir, 'final_result.xlsx')}")
    return final_df

def get_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True,
                      help='模型路径')
    parser.add_argument('--adapter_path', type=str, default="",
                      help='适配器路径')                 
    parser.add_argument('--log_path', type=str, required=True, 
                      help='日志文件完整路径')
    parser.add_argument('--save_dir', type=str, required=True, 
                      help='保存路径')
    parser.add_argument('--num_process', type=int, default=2,
                      help='进程数量')
    return parser.parse_args()



if __name__ == "__main__":
    start_time = time.time()
    # 初始化设置
    torch.cuda.empty_cache()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # 解析参数
    args = get_args()
    
    # 初始化全局日志
    logger = setup_logger(args.log_path)

    logger.info(f"=== 程序启动 ===")
    logger.info(f"日志文件路径: {args.log_path}, 保存路径: {args.save_dir}")
    
    # 执行提取术语任务
    main_df = get_data()
    
    print(f"开始处理 {len(main_df)} 条数据，进程数: 2")
    split_and_process(main_df, args.save_dir, num_chunks=args.num_process)
    logger.info(f"=== 程序运行结束 ===")
    logger.info(f"一共耗时 {(time.time() - start_time) / 60.:2f}  分钟")