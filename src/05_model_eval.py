'''
@author: mohy
@Date: 2025-05-19
'''
"""
各个模型测试评估
"""

from common.metrics import p_r_f1_metric
from config.my_config_parser import MyConfigParser
my_config = MyConfigParser()
from common.llm_client import HuggingFaceClient, OllamaClient, OpenAIClient
from common.utils import ExtractOutputUtil
import pandas as pd
import os
import re
import json
import time
import pandas as pd
import sys


def model_eval(client, test_df, save_dir, max_retries=3):
    '''
    预测（带实时保存和断点继续）
    '''
    print(f"【本次测试使用的模型是】：{client}")

    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    temp_path = os.path.join(save_dir, "test_result_temp.xlsx")
    
    # 初始化保存DF
    if os.path.exists(temp_path):
        save_df = pd.read_excel(temp_path)
        # 找出未处理的数据（根据input列对比）
        merged = test_df.merge(save_df["input"], on="input", how="left", indicator=True)
        remaining_df = merged[merged["_merge"] == "left_only"].drop("_merge", axis=1)
    else:
        save_df = pd.DataFrame(columns=test_df.columns.tolist() + ["pred"])
        remaining_df = test_df.copy()

    print(f"本轮本次启动之前有{len(save_df)}条数据被处理过，还剩{len(remaining_df)}条数据需要处理")
    print("=" * 50)
    
    
    # 初始化输出工具类
    output_util = ExtractOutputUtil()

    # 如果没有剩余数据需要处理，直接跳到评估环节，还有数据，则执行下面的逻辑
    if not remaining_df.empty:
        start_time = time.time()
        remaining_df.fillna("", inplace=True)
        
        # 准备prompt
        instruction = my_config.get_extract_prompt("user_prompt")
        system_prompt = my_config.get_extract_prompt("system_prompt")
        print(f"【本次测试使用的指令是】：\n{instruction}")


        for idx, row in remaining_df.iterrows():
            input_text = row["input"]
            pred_output = "!"
            try_cnt = 0
            exception_occurred = False  # 异常标记
            
            # 生成预测结果
            while not output_util.is_legal(pred_output):
                if try_cnt >= max_retries:
                    if exception_occurred:  # 因异常达到上限才退出
                        print("因异常导致生成失败，达到最大尝试次数，退出程序")
                        sys.exit(1)
                    else:                  # 非异常情况继续处理
                        pred_output = ""
                        break
                try:
                    pred_output, _ = client.generate(input_text, instruction, system=system_prompt)
                    pred_output = re.sub(r'<think>.*?<\/think>', '', pred_output, flags=re.DOTALL).strip()
                    exception_occurred = False  # 重置异常标记
                except Exception as e:
                    print(f"生成失败: {str(e)}")
                    pred_output = "!"
                    exception_occurred = True  # 标记异常发生
                try_cnt += 1

            # 后处理
            modefied_output = output_util.del_nested_short_terms(
                output_util.del_not_in_chunk(pred_output, input_text),
                input_text
            )
            print(f"【{idx + 1}】:{modefied_output}")
            
            # 更新保存数据
            new_row = row.to_dict()
            new_row["pred"] = modefied_output
            save_df = pd.concat([save_df, pd.DataFrame([new_row])], ignore_index=True)
            
            # 实时保存（使用模式追加）
            try:
                # 如果是新文件则写入列头，否则追加
                if not os.path.exists(temp_path):
                    save_df.to_excel(temp_path, index=False)
                else:
                    # 读取现有数据避免覆盖
                    existing_df = pd.read_excel(temp_path)
                    updated_df = pd.concat([existing_df, pd.DataFrame([new_row])])
                    updated_df.to_excel(temp_path, index=False)
            except Exception as e:
                print(f"保存失败: {str(e)}")
            print(f"【进度 {len(save_df)}/{len(test_df)}】:{modefied_output}")

    # 最终评估
    nested_labels = [label.split(",") for label in test_df["output"].tolist() if isinstance(label, str)]
    label_terms = [item.strip() for sublist in nested_labels for item in sublist if item.strip()]
    
    nested_preds = [pred.split(",") for pred in save_df["pred"].tolist() if isinstance(pred, str)]
    pred_terms = [item.strip() for sublist in nested_preds for item in sublist if item.strip()]
    
    metrics = p_r_f1_metric(pred_terms, label_terms)
    print(metrics)
    print(f"总耗时：{(time.time() - start_time)/60:.2f}分钟")

    # 把预测结果、标签保存到json中
    save_json = {"pred": list(preds), "label": list(labels), "metrics": metrics}
    save_json_path = os.path.join(save_dir, "extract_module_result.json")
    with open(save_json_path, "w", encoding='utf-8') as f:
        json.dump(save_json, f, ensure_ascii=False, indent=4)
    print(f"最终测试结果保存在：{save_json_path}")
    
    return save_df, set(pred_terms), set(label_terms)


def count_test_result_files(save_dir: str):
    """
    检测目录下 test_result_数字.xlsx 文件的数量和最大编号
    
    Args:
        save_dir: 目标目录路径
        
    Returns:
    """
    file_count = 0
    max_number = 0
    filenames = []
    
    # 遍历目录下所有文件
    for filename in os.listdir(save_dir):
        # 使用正则匹配文件名格式
        match = re.match(r'^test_result_(\d+)\.xlsx$', filename)
        if match:
            file_count += 1
            filenames.append(filename)
            # 提取数字并更新最大值
            current_num = int(match.group(1))
            if current_num > max_number:
                max_number = current_num
    return file_count, max_number, filenames

def parse_args():
    parser = argparse.ArgumentParser(description='模型测试评估')
    parser.add_argument('--test_data_path', type=str, default='./test.xlsx', help='测试数据路径', required=True)
    parser.add_argument('--save_dir', type=str, default='./outputs', help='保存路径', required=True)
    parser.add_argument('--client_type', type=str, default='hf', help='大模型客户端类型，可选：hf，ollama，openai。hf使用HuggingFaceClient，ollama使用OllamaClient，openai使用OpenAIClient', required=True)
    parser.add_argument('--model_name_or_path', type=str, default='', help='模型名称或路径', required=True)
    parser.add_argument('--adapter_path', type=str, default='', help='适配器路径', required=False)
    parser.add_argument('--base_url', type=str, default='', help='ollama服务或api服务地址', required=False)
    parser.add_argument('--api_key', type=str, default='', help='API密钥', required=False)

    return parser.parse_args()


if  __name__ == "__main__":
    
    args = parse_args()
    test_df = pd.read_excel(args.test_data_path)
    os.makedirs(args.save_dir, exist_ok=True)

    # 初始化大模型客户端
    if args.client_type == 'hf':
        client = HuggingFaceClient(args.model_name_or_path, args.adapter_path)
    elif args.client_type == 'ollama':
        client = OllamaClient(args.model_name_or_path)
    elif args.client_type == 'openai':
        client = OpenAIClient(args.model_name_or_path, args.api_key, args.base_url)

    # 评估模型
    res_df, pred_set, label_set = model_eval(client, test_df, args.save_dir)

