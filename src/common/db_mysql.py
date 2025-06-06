'''
@author: mohy
@Date: 2024-12-26
'''

import mysql.connector
import pandas as pd
from mysql.connector import IntegrityError, Error

class DBMySQL:
    def __init__(self, connect_info: dict):
        """
        初始化 DBMySQL 类的实例，建立与 MySQL 数据库的连接。
        :param connect_info: 连接 MySQL 数据库所需的信息。
        """
        self.connection = None
        try:
            self.connection = mysql.connector.connect(**connect_info)
            if self.connection.is_connected():
                print("数据库连接成功！")
        except Exception as e:
            print(f"数据库连接失败！错误信息：{e}")
        self.cursor = self.connection.cursor()

    def insert(self, table_name: str, data: dict):
        """
        向指定数据库表插入单条记录，主键重复时跳过并提示。
        :param table_name: 目标表名。例: 'users'
        :param data: 待插入数据字典，键为列名，值为数据。例: {'id': 1, 'name': '张三', 'age': 25}
        """
        sql = f"INSERT INTO {table_name} ({','.join(data.keys())}) VALUES ({','.join(['%s']*len(data))})"
        try:
            self.cursor.execute(sql, tuple(data.values()))
            self.connection.commit()
            print(f"数据插入成功: {data}")
        except IntegrityError as ie:
            # 捕获主键错误
            print(f"遇到主键错误，跳过插入: {data}，{str(ie)}")
            self.connection.rollback()  # 回滚事务以保持一致性
        except Error as e:
            # 捕获其他可能的错误
            print(f"发生错误: {e}")
            self.connection.rollback()

    def delete_by_id(self, table_name: str, id: int):
        """
        根据指定的表名和 id 删除数据库表中的记录。
        :param table_name: 目标表名，字符串类型。例：'users'
        :param id: 要删除记录的 id，整数类型。例：1
        """
        sql = f"DELETE FROM {table_name} WHERE id = {id}"
        self.cursor.execute(sql)
        self.connection.commit()

    def insert_bulk(self, table_name, df: pd.DataFrame, column_mapping: dict = None):
        """
        将数据批量插入到指定的数据库表中，并打印插入成功的数据的 id。
        如果遇到主键重复，则跳过该条数据并打印提示信息。
        :param table_name: 要插入数据的目标表名
        :param df: 包含要插入数据的DataFrame
        :param column_mapping: 列名映射字典 {DataFrame列名: 数据库列名}
        """
        if not isinstance(df, pd.DataFrame):
            raise ValueError("df 参数必须是 pandas DataFrame 类型")

        # 处理列名映射
        if column_mapping:
            df = df.rename(columns=column_mapping)
            valid_columns = [col for col in df.columns if col in column_mapping.values()]
            df = df[valid_columns]
        else:
            valid_columns = df.columns.tolist()

        columns = ', '.join([f"`{col}`" for col in valid_columns])
        placeholders = ', '.join(['%s'] * len(valid_columns))
        sql_query = f"INSERT INTO `{table_name}` ({columns}) VALUES ({placeholders})"

        successful_inserts = []
        failed_records = []

        chunk_size = 1000
        for i in range(0, len(df), chunk_size):
            chunk = df.iloc[i:i + chunk_size]
            records = [tuple(x) for x in chunk.values]

            try:
                self.cursor.executemany(sql_query, records)
                self.connection.commit()

                self.cursor.execute("SELECT LAST_INSERT_ID()")
                last_insert_id = self.cursor.fetchone()[0]
                inserted_ids = range(last_insert_id, last_insert_id + len(records))

                successful_inserts.extend(zip(chunk.iloc[:,0], inserted_ids))
            except IntegrityError as ie:
                self.connection.rollback()
                print(f"遇到主键错误，尝试单条插入。")
                
                for record in records:
                    try:
                        self.cursor.execute(sql_query, record)
                        self.connection.commit()

                        self.cursor.execute("SELECT LAST_INSERT_ID()")
                        last_insert_id = self.cursor.fetchone()[0]
                        successful_inserts.append((record[0], last_insert_id))
                    except IntegrityError as sub_ie:
                        failed_records.append(record)
                        print(f"数据主键错误，跳过插入: {dict(zip(chunk.columns, record))}")
            except Error as e:
                print(f"数据插入错误: {e}")
                self.connection.rollback()

        for first_col_v, inserted_id in successful_inserts:
            print(f"成功插入数据 with ID: {inserted_id}")
        if failed_records:
            print(f"共有 {len(failed_records)} 条记录因主键错误而未插入。")


    def select_by_sql(self, sql: str):
        """
        执行自定义 SQL 查询并返回结果。
        :param sql: 要执行的 SQL 查询语句
        :return: 查询结果
        """
        self.cursor.execute(sql)
        result = self.cursor.fetchall()
        return result
    
    
    def close(self):
        """
        关闭 MySQL 数据库连接。
        """
        if self.connection.is_connected():
            self.cursor.close()
            self.connection.close()
            print("数据库连接已关闭！")
        else:
            print("数据库连接已关闭！")
        


if __name__ == '__main__':
    from config.my_config_parser import MyConfigParser
    my_config = MyConfigParser()
    
    connect_info = my_config.get_mysql_connect_info()
    db = DBMySQL(connect_info)
    
    # 查询
    sql = f"select * from source_content where id = 10"
    results = db.select_by_sql(sql)
    print(results)
    

    # 批量插入
    db = DBMySQL(connect_info)
    df = pd.DataFrame({
        'term': ['term1', 'term2', 'term3'],
        'content': ['content1', 'content2', 'content3']
    })
    column_mapping = {'term': 'cacul_name'}
    db.insert_bulk('test', df, column_mapping)
    db.close()
