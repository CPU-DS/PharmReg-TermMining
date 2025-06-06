'''
@author: mohy
@Date: 2025-02-19
'''


import configparser
import os
from typing import Dict, Optional

class MyConfigParser(configparser.ConfigParser):
    _ROOT_SECTION = 'ROOT_DIR'
    _OCR_SECTION = 'OCR_MODEL'
    _MYSQL_SECTION = 'MYSQL'
    _EXTRACT_SECTION = 'EXTRACT_PROMPT'
    _SCORING_SECTION = 'TERM_SCORING_PROMPT'
    _REGEX_SECTION = 'REGEX-PROMPT'

    def __init__(self, config_file: str = 'config.ini'):
        super().__init__()
        self.config_file = os.path.join(os.path.dirname(__file__), config_file)
        if not os.path.exists(self.config_file):
            raise FileNotFoundError(f"配置文件不存在: {self.config_file}")
        self.read(self.config_file, encoding='utf-8')

    def _get_section_option(self, section: str, option: str) -> str:
        """统一配置项获取方法"""
        if not self.has_section(section):
            raise configparser.NoSectionError(f"缺少Section: {section}")
        if not self.has_option(section, option):
            raise configparser.NoOptionError(f"[{section}]中缺少Option:{option} ")
        return self.get(section, option)

    def get_root_dir(self) -> str:
        """获取项目根目录"""
        return self._get_section_option(self._ROOT_SECTION, 'root_dir')

    def get_ocr_model_path(self) -> str:
        """获取OCR模型路径"""
        ocr_dir = self._get_section_option(self._OCR_SECTION, 'ocr_model_path')
        ocr_path = os.path.join(self.get_root_dir(), ocr_dir)
        return ocr_path

    def get_mysql_connect_info(self) -> Dict[str, str]:
        """获取MySQL配置"""
        return {
            'host': self._get_section_option(self._MYSQL_SECTION, 'host'),
            'port': self.getint(self._MYSQL_SECTION, 'port'),
            'user': self._get_section_option(self._MYSQL_SECTION, 'user'),
            'password': self._get_section_option(self._MYSQL_SECTION, 'password'),
            'database': self._get_section_option(self._MYSQL_SECTION, 'database')
        }


    def get_extract_prompt(self, prompt_type: str) -> str:
        """获取抽取术语模型提示词"""
        return self._get_section_option(self._EXTRACT_SECTION, prompt_type)

    def get_scoring_prompt(self, prompt_type: str) -> str:
        """获取打分模型提示词"""
        template = self._get_section_option(self._SCORING_SECTION, prompt_type)
        return template

    def get_regex_prompt(self, prompt_type: str) -> str:
        """获取正则模型提示词"""
        return self._get_section_option(self._REGEX_SECTION, prompt_type)
    

    def reload(self) -> None:
        """重新加载配置文件"""
        self.read(self.config_file, encoding='utf-8')



if __name__ == '__main__':
    config = MyConfigParser()
    connect_info = config.get_mysql_connect_info()
    print(connect_info)

    prompt = config.get_scoring_prompt("user_prompt")
    print(prompt)
