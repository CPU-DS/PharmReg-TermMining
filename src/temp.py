'''
@author: mohy
@Date: 2025-04-15
'''
from common.db_mysql import DBMySQL
from config.my_config_parser import my_config
import pandas as pd
import re
import os


def match_P_R_F1(text):
    # 使用正则匹配 P, R, F1 的值
    pattern = r"'P': ([\d.]+).*'R': ([\d.]+).*'F1': ([\d.]+)"
    matches = re.findall(pattern, text)

    res = []
    if matches:
        for match in matches:
            P = float(match[0])
            R = float(match[1])
            F1 = float(match[2])
            res.append({"P": P, "R": R, "F1": F1})
        return res
    else:
        return None
    

def merged_files():
    # 合并scores文件
    dir_path = r"/home/mohongyi/00-proj/pharmreg-terminology-extract/data/outputs/术语筛选"
    file_pattern = r'^scores_\d+_\d+.xlsx$'
    
    merged_df = pd.DataFrame()
    for file in os.listdir(dir_path):
        if re.match(file_pattern, file):
            df = pd.read_excel(os.path.join(dir_path, file))
            merged_df = pd.concat([merged_df, df], ignore_index=True)

    merged_df.to_excel(os.path.join(dir_path, "scores.xlsx"))


if __name__ == "__main__":
    df1_path = r"F:\mohongyi-thesis\code\pharmreg-terminology-extract\data\outputs\术语筛选\测试\scores_new_6.xlsx"
    df2_path = r"F:\mohongyi-thesis\code\pharmreg-terminology-extract\data\outputs\术语筛选\测试\scores.xlsx"

    df1 = pd.read_excel(df1_path)
    df2 = pd.read_excel(df2_path)

    term2tfidf = {}
    for term_name, domain_score in zip(df1['term_name'], df1['tf-idf']):
        term2tfidf[term_name] = domain_score

    df2["tf-idf"] = df2["term_name"].map(term2tfidf)

    df2.to_excel(df1_path.replace('scores_new_6.xlsx', 'scores_new.xlsx'), index=False)