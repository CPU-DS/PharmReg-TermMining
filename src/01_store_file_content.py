'''
@author: mohy
@Date: 2024-12-24
'''

from common.db_mysql import DBMySQL
from common.document_parser import DocumentLoader, PDFLoader
import shutil
import os
import re
import pandas as pd
import logging
from config.my_config_parser import MyConfigParser
import argparse

class StorePipeline:
    
    def nomalize_filename(self, dir_path):
         '''
         规范化文件名称，发布日期_发布机构_文件名称。
         '''
         # 部分文件名称中不包含下划线，统一规范成包含下划线的
         for root, dirs, files in os.walk(dir_path):
              for file in files:
                   old_path = os.path.join(root, file)
                   os.rename(old_path, old_path.replace(' ', '_'))

    def document2txt(self, dir_path):
     # 将pdf、doc、docx文件转换为txt文件
     for root, dirs, files in os.walk(dir_path):
          for file in files:
               file_ext = os.path.splitext(file)[1]
               if file_ext not in ['.pdf', '.doc', '.docx']:
                    print(f"【{file}】文件类型不支持，跳过")
                    continue
               file_path = os.path.join(root, file)
               if os.path.exists(file_path.replace(file_ext, '.txt')):
                    print(f"【{file}】已经处理过，跳过")
                    continue
               print(f"开始处理：【{file_path}】 ...")
               if file_ext == '.pdf':
                    pdf_loader = PDFLoader(file_path)
                    paras = pdf_loader.load_paragraphs()
               else:
                    doc_loader = DocumentLoader(file_path)
                    paras = doc_loader.load_paragraphs()
               # 如果遇到空文件，先跳过，把这个文件移动到error文件夹
               if paras == []:
                    error_dir = os.path.join(os.path.dirname(dir_path), 'error')
                    dest_path = file_path.replace(dir_path, error_dir)
                    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
                    shutil.move(file_path, dest_path)
                    print(f"【{file}】读取错误，已经移动到【{error_dir}】")
                    continue
               with open(file_path.replace(file_ext, '.txt'), 'w', encoding='utf-8') as f:
                    f.writelines('\n'.join(paras))
               print(f"【{file}】读取结束")

    @staticmethod 
    def _aggregate_categories(group):
         # 文件去重，合并category
         group['category'] = ','.join(group['category'])
         return group.iloc[0]     

    def get_df(self, dir_path):
         '''
         提取 full_name, file_name, publication_date, organization , category和content。
         读取txt文件的内容
         '''
         rows = []
         for root, dirs, files in os.walk(dir_path):
              for file in files:
                   if not file.endswith('.txt'):
                        continue
                   full_name = os.path.splitext(file)[0]
                   file_name = full_name.split('_')[-1]

                   # 提取发布日期和发布机构
                   pattern_full_name = r'^(?P<date>\d{8})(?:_(?P<org>[A-Z]+))?'
                   match = re.match(pattern_full_name, full_name)
                   if match:
                        publication_date = match.group('date')
                        organization = match.group('org') or None
                   else:
                        publication_date = None
                        organization = None

                   # 根据文件路径提取分类信息，并清理编号和多余空格
                   relative_path = os.path.relpath(root, dir_path)
                   path_parts = [part.strip() for part in relative_path.split(os.sep) if part.strip()]
                   cleaned_category_parts = [re.sub(r'\b\d+(\.\d+)*\.?\s*|\A\d+(\.\d+)*\.?\s*', '', part) for part in path_parts]
                   cleaned_category_parts = [part for part in cleaned_category_parts if part]
                   category = '_'.join(cleaned_category_parts)

                   # 读取txt文件内容
                   file_path = os.path.join(root, file)
                   content = open(file_path, 'r', encoding='utf-8').read()

                   # 整合多列
                   row = {
                        "full_name": full_name,
                        "file_name": file_name,
                        "publication_date": publication_date,
                        "organization": organization,
                        "category": category,
                        "content": content
                   }
                   rows.append(row)
         df = pd.DataFrame(rows)
         logging.info(f"一共读取【{len(df)}】个文件")
         # 文件去重，合并category
         df = df.groupby('full_name').apply(StorePipeline._aggregate_categories).reset_index(drop=True)
         return df
    
    def store(self, db_connect_info, table_name, df):
         db = DBMySQL(db_connect_info)
         db.insert_bulk(table_name, df)
         db.close()

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--table_name', type=str, required=True, help='数据库表名称')
    return parser.parse_args()


if __name__ == "__main__":
     my_config = MyConfigParser()
     args = get_args()

     storepipe = StorePipeline()
     dir_path = os.path.join(my_config.get_root_dir(), "data/source_files")
     storepipe.nomalize_filename(dir_path)
     storepipe.document2txt(dir_path)
     df = storepipe.get_df(dir_path)
     connect_info = my_config.get_mysql_connect_info()
     storepipe.store(connect_info, args.table_name, df)


