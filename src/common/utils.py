'''
@author: mohy
@Date: 2025-05-20
'''

def setup_logger(log_path):
    """全局日志配置"""
    # 获取根记录器
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # 关键1：移除所有现有Handler
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # 关键2：禁止传播到父记录器
    logger.propagate = False

    # 文件Handler（唯一输出到日志文件）
    file_handler = logging.FileHandler(log_path, mode='a')
    file_handler.setFormatter(
        logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
    )
    logger.addHandler(file_handler)

    # 关键3：重定向标准输出到日志系统
    class StreamToLogger:
        def __init__(self, level=logging.INFO):
            self.level = level
            
        def write(self, message):
            if message.strip():
                logger.log(self.level, message.strip())
        
        def flush(self):
            pass  # 这是一个必要的空实现
    
    sys.stdout = StreamToLogger(logging.INFO)
    sys.stderr = StreamToLogger(logging.ERROR)

    return logger

class ExtractOutputUtil:
    '''
    大模型提取术语输出格式检查工具
    '''
    def __init__(self, output):
        self.output = output

    def is_legal(self):
        '''
        检查大模型的输出是否符合格式约束
        :return: 是否合法
        '''
        # 如果output是空串，也是合法的
        if not self.output.strip() or self.output.strip() == '""':
            return True
        # 约束1：是否符合格式：元素1,元素2,元素3...，元素可以包含中文、英文、数字、顿号、中英文括号、空格、希腊字母（\u03b1-\u03c9）、罗马字符（\u2160-\u2188），’，.（例如中药3.1类），'，但是不能包含其他符号，元素长度不超过100个字符
        pattern = r'^([\u4e00-\u9fa5a-zA-Z0-9\u03b1-\u03c9\u2160-\u2188\、\s\-’/（）\(\)\.\']{1,120})(,[\u4e00-\u9fa5a-zA-Z0-9\u03b1-\u03c9\u2160-\u2188\、\s\-’/（）\(\)\.\']{1,120})*$'
        if not re.match(pattern, self.output):
            return False
        return True
        
    def del_not_in_chunk(self, chunk):
        '''
        删除输出的词中不包含在原文块中的词、包含括号的词
        :param chunk: 输入文本
        :return: 修改过的output
        '''
        # 约束2：检查output中的每个元素是否包含在chunk中, 以及输出词是否包含括号，例如：药品生产质量管理规范（GMP）
        if not self.output:  # 如果output是空串，也是合法的
            return self.output
        new_output_list = []
        output_list = list(set(output.split(",")))
        pattern = r"^[^\s（(]+[（(][^）)]+?[）)]$"
        for element in output_list:
            if element in chunk and not re.match(pattern, word):
                new_output_list.append(element)
        new_output = ",".join(new_output_list)
        return new_output

    def del_nested_short_terms(self, chunk):
        '''
        删除嵌套短词
        :param chunk: 输入文本
        :return: 修改过的output
        '''
        dic = self.output.split(',')
        max_len = max([len(word) for word in dic])
        mm = MaxMatch(dic, max_len=max_len)
        terms = list(set(mm.match(chunk)))
        return ",".join(terms)

