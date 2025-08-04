
'''
计算c-value、nc-value、pos-score、domain-score、custom-score，并筛选术语
'''
from common.db_mysql import DBMySQL
from common.term_scorer import TermScorer
from config.my_config_parser import MyConfigParser
my_config = MyConfigParser()
from common.metrics import p_r_f1_metric
import pandas as pd
import numpy as np
from collections import defaultdict
import os
import re
import time
import argparse


def calculate_score(candidate_terms: list, save_path: str, domain_path: str=""):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    print(f"正在计算{len(candidate_terms)}个术语的评分...")
    # 如果没有传入domain_path, 则不计算领域得分
    if domain_path != "":
        df = pd.read_excel(domain_path)
        domain_term_to_scores = {row["term_name"]: [row["domain-score"]] for _, row in df.iterrows()}
    # 获取语料库
    db = DBMySQL(my_config.get_mysql_connect_info())
    sql = f"""
    SELECT source_content.full_name, source_content.content FROM source_content;
    """
    results = db.select_by_sql(sql)
    corpus = [row[1] for row in results]

    # 获取标题及其层级
    sql = f"""
    SELECT heading, heading_level, full_name FROM heading_level;
    """
    results = db.select_by_sql(sql)
    heading_levels = [(row[0], row[1]) for row in results]
    db.close()


    # 计算各个评分
    stt = time.time()
    term_scorer = TermScorer(corpus, candidate_terms)
    print(f"评分器初始化成功，耗时：【{time.time()- stt:.2f}】s")
    stt = time.time()
    term_scorer.calculate_c_value()
    print(f"c-value获取成功, 耗时：【{time.time()- stt:.2f}】s")
    stt = time.time()
    term_scorer.calculate_nc_value()
    print(f"nc-value获取成功, 耗时：【{time.time() - stt:.2f}】s")
    stt = time.time()
    term_scorer.calcultate_custom_score()
    print(f"custom-score获取成功, 耗时：【{time.time() - stt:.2f}】s")
    stt = time.time()
    term_scorer.calculate_pos_score(heading_levels)
    print(f"pos-score获取成功，耗时：【{time.time() - stt:.2f}】s")
    stt = time.time()
    term_scorer.calculate_domain_score(domain_term_to_scores)
    print(f"domain-score获取成功，耗时：【{time.time() - stt:.2f}】s")
    stt = time.time()
    term_scorer.calculate_tfidf()
    print(f"tf-idf获取成功，耗时：【{time.time() - stt:.2f}】s")
    stt = time.time()
    term_scorer.calculate_custom_score()
    print(f"custom-score获取成功，耗时：【{time.time() - stt:.2f}】s")
    # 获取所有评分结果
    scores = term_scorer.get_scores()

    # 保存结果
    df = pd.DataFrame.from_dict(scores).reset_index()
    df.columns = ['term_name'] + list(scores.keys())
    df.to_excel(save_path, index=False)
    return scores

def _smooth_normalize(x, x_min, x_max, steepness=5.0):
    """
    非线性平滑映射到[0,1]区间
    使用Sigmoid函数实现平滑过渡
    
    参数：
        x: 输入值
        x_min: 输入范围下限
        x_max: 输入范围上限
        steepness: 控制曲线陡峭度（默认5.0）
    
    返回：
        规范化后的值（平滑过渡到[0,1]边界）
    """
    # 先线性转换到[-1,1]区间
    centered = 2 * ((x - x_min) / (x_max - x_min)) - 1
    # Sigmoid变换
    sigmoid = 1 / (1 + np.exp(-steepness * centered))
    # 调整输出范围到[0,1]
    return (sigmoid - np.exp(-steepness)) / (1 - 2*np.exp(-steepness))


def do_filter(scores: dict, methods: list, truncate_ratio: float=0.4, domain_threshold: float=4, save_path: str="filtered.xlsx"):
    origin_total_num = len(scores["domain-score"])
    # 如果methods中有不在scores.keys()中的方法，则报错
    for method in methods:
        if method not in scores.keys():
            raise ValueError(f"{method} 方法不支持")
        
    # 先把领域得分低于domain_threshold的删除
    scores["domain-score"] = {k: v for k, v in scores["domain-score"].items() if v >= domain_threshold}

    # 根据给定的methods筛选术语
    sum_scores = defaultdict(float)
    for method in methods:
        # 规范化
        v_min, v_max = min(scores[method].values()), max(scores[method].values())
        scores[method] = {k: _smooth_normalize(v, v_min, v_max) for k, v in scores[method].items() if k in scores["domain-score"].keys()}
        for k, v in scores[method].items():
            sum_scores[k] += v
    
    # 筛选
    sorted_scores = sorted(sum_scores.items(), key=lambda x: x[1], reverse=True)
    truncated_num = min(int(origin_total_num * truncate_ratio), len(sorted_scores))
    sorted_scores = sorted_scores[:truncated_num]

    # 保存结果
    df = pd.DataFrame(sorted_scores, columns=["term_name", "score"])
    df.to_excel(save_path, index=False)
    return sorted_scores

def method_eval(scores: dict, regex_path: str):
    methods = ["domain-score"]
    print('=' * 20 + str(methods) + '=' * 20)
    sorted_scores = do_filter(scores, methods)

    # 评估
    db = DBMySQL(my_config.get_mysql_connect_info())
    sql = """
    select output from term_dataset where dset_type=1;
    """
    res = db.select_by_sql(sql)
    label_str_list = [row[0] for row in res]
    nested_labels = [label.split(",") for label in label_str_list if isinstance(label, str)]
    labels = [item.strip() for sublist in nested_labels for item in sublist if item.strip()]

    # 获取正则结果
    with open(regex_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                reg_preds.append(line.strip())
    reg_preds = [term for term in reg_preds if term in labels]

    preds = reg_preds + [term for term, score in sorted_scores]
    metrics = p_r_f1_metric(preds, labels)
    print(f"'P': {metrics['P']:.3f}, 'R': {metrics['R']:.3f}, 'F1': {metrics['F1']:.3f}")


def filter_terms(scores_df: pd.DataFrame, truncate_ratio: float=0.4, domain_threshold: float=4, methods: list=["domain-score", "custom-score"]):
    # 对整个候选术语库的筛选
   
    # 对整个候选术语库的筛选
    df.fillna(0, inplace=True)
    scores = {
        col: df.set_index('term_name')[col].to_dict()
        for col in df.columns 
        if col != 'term_name'  
    }

    sorted_scores = do_filter(scores = scores, methods=methods, truncate_ratio=truncate_ratio, domain_threshold=4)
    filtered_df = pd.DataFrame(sorted_scores, columns=["term_name", "score"])
    filtered_df.to_excel(r"/home/mohongyi/00-proj/pharmreg-terminology-extract/data/outputs/术语筛选/filtered.xlsx", index=False)
    print(f"筛选完成")
    
    # 计算候选术语综合得分
    scores = calculate_score(candidates, domain_path=domain_path, save_path=r"F:\mohongyi-thesis\code\pharmreg-terminology-extract\data\outputs\术语筛选\测试\tf-idf.xlsx")
    cal_time = time.time()
    print(f"计算得分总耗时：【{cal_time - start_time:.2f}】s")

    # 筛选
    sorted_scores = do_filter(scores = scores, methods=["domain-score", "custom-score", "pos-score"], truncate_ratio=1, domain_threshold=4)
    filtered_df = pd.DataFrame(sorted_scores, columns=["term_name", "score"])
    filtered_df.to_excel(r"/home/mohongyi/00-proj/pharmreg-terminology-extract/data/outputs/术语筛选/filtered.xlsx", index=False)
    print(f"筛选耗时：{time.time() - cal_time:.2f}s")

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidates_path', type=str, required=True, help='候选术语文件路径')
    parser.add_argument('--domain_path', type=str, required=True, help='术语领域得分文件路径')
    return parser.parse_args()
    

if __name__ == "__main__":
    # # 测试筛选方法
    # method_eval(scores=scores, regex_path=regex_path)
    # 筛选整个候选术语库
    args = get_args()
    candidates = pd.read_excel(args.candidates_path)["term_name"].tolist()
    scores = calculate_score(candidates, domain_path=args.domain_path, save_path='scores.xlsx')
    do_filter(scores=scores, methods=["domain-score", "custom-score", "pos-score"], truncate_ratio=0.4, domain_threshold=4, save_path='filtered.xlsx')



    
    

