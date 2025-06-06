'''
@author: mohy
@Date: 2025-05-12
'''

'''
将人工标注的术语表term_vocab.xlsx存入数据库pharmreg中的sft_dataset_term_vocab表中
'''

from common.db_mysql import DBMySQL
from config.my_config_parser import MyConfigParser
import pandas as pd

if __name__ == '__main__':
    config = MyConfigParser()
    connect_info = config.get_mysql_connect_info()
    db = DBMySQL(connect_info)

    term_vocab_path = r"F:\mohongyi-thesis\数据\01-术语挖掘\02-术语提取数据集\vocabs\term_vocab.xlsx"
    df = pd.read_excel(term_vocab_path)

    db.insert_bulk('sft_dataset_term_vocab', df)



