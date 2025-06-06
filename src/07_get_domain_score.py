'''
@author: mohy
@Date: 2025-04-15
'''


from common.ollama_client import OllamaClient
from config.my_config_parser import MyConfigParser
from common.term_scorer import LLMScorer
from common.db_mysql import DBMySQL
import pandas as pd
from datetime import datetime

if __name__ == "__main__":
    my_config = MyConfigParser()
    # 初始化client
    client = OllamaClient("qwen2.5:7b-instruct-fp16")
    
    # 读取候选术语
    db = DBMySQL(my_config.get_mysql_connect_info())
    sql = f"""
    select pred from candidate_terms;
    """
    rows = db.select_by_sql(sql)
    candidates = []
    for row in rows:
        if row[0]:
            candidates += row[0].split(",")
    candidates = list(set(candidates))

    # 创建评分器实例
    scorer = LLMScorer(client, candidates)

    # 获取提示词模板
    system_prompt = my_config.get_scoring_prompt("system_prompt")
    user_prompt = my_config.get_scoring_prompt("user_prompt")

    # 执行评分（自动续传）
    scorer.score_terms(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_retries=3
    )

    # 保存最终结果
    scorer.save_final_results("domain_scores.xlsx")
    print(f"评分完成,当前时间：{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}")
