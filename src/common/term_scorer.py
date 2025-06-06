import math
from collections import defaultdict
import jieba  


class TermScorer:
    def __init__(self, corpus, terms):
        """
        初始化 TermScorer 类
        :param corpus: 语料库，包含多篇文档（列表形式）
        :param terms: 候选术语集（列表形式）
        """
        self.corpus = corpus
        self.terms = terms
        self._load_custom_dict()  # 加载术语表到 jieba 自定义词典
        self.processed_corpus = self._preprocess_corpus()  # 预处理语料库
        self.term_freq = defaultdict(int)  # 术语频率
        self.nested_freq = defaultdict(int)  # 嵌套术语频率总和
        self.term_length = defaultdict(int)  # 术语长度
        self.context_scores = {} # 术语的上下文词部分得分
        self.term_idf = {} # 术语的 IDF 值
        self.term_max_freq = defaultdict(int)  # 术语在语料库各个文档中出现的最大次数
        self.scores = {}  # 存储所有评分指标的结果

    def _load_custom_dict(self):
        """
        将术语表加载到 jieba 自定义词典中
        """
        for term in self.terms:
            jieba.add_word(term, freq=1000)  # 将术语添加到 jieba 词典，设置较高频率以确保优先切分

    def _preprocess_corpus(self):
        """
        预处理语料库，对中文进行分词
        :return: 分词后的语料库（列表的列表）
        """
        processed_corpus = []
        for doc in self.corpus:
            # 使用 jieba 进行中文分词
            words = list(jieba.cut(doc))
            processed_corpus.append(words)
        return processed_corpus

    def _calculate_term_freq(self):
        """
        计算术语频率、术语长度、语料库中该术语在各个文档中出现的最大次数
        """
        for term in self.terms:
            self.term_length[term] = len(term)
            for doc in self.processed_corpus:
                current = sum(1 for word in doc if term in word)
                self.term_max_freq[term] = max(self.term_max_freq.get(term, 0), current)
                self.term_freq[term] += current

            
    def _calculate_nested_freq(self):
        """
        计算每个术语对应的嵌套术语频率总和
        {term: ∑tf_p_terms}
        """
        for term in self.terms:
            self.nested_freq[term] = sum(self.term_freq[other_term] for other_term in self.terms if term != other_term and term in other_term)
            

    def calculate_c_value(self):
        """
        计算每个术语的 C-value
        """
        if self.term_freq == {}:
            self._calculate_term_freq()
        if self.nested_freq == {}:
            self._calculate_nested_freq()

        c_values = {}
        for term in self.terms:
            if self.nested_freq[term] != 0:
                # 计算包含当前术语的更长术语的数量
                n_ta = sum(1 for other_term in self.terms
                          if term != other_term and term in other_term)
                c_values[term] = math.log2(self.term_length[term]) * \
                                 (self.term_freq[term] - (1 / n_ta) * self.nested_freq[term])
            else:
                c_values[term] = math.log2(self.term_length[term]) * self.term_freq[term]

        # 将结果存储到 self.scores 中
        self.scores["c-value"] = c_values

    
    def _get_context_words(self, term, window_size=1):
        """
        获取术语的上下文词及其频率
        :param term: 术语
        :param processed_corpus: 分词后的语料库
        :param window_size: 窗口大小
        :return: 上下文词频率字典
        """
        context_freq = defaultdict(int)
        term_words = term.split()  # 假设术语已经分词

        for doc in self.processed_corpus:
            for i in range(len(doc) - len(term_words) + 1):
                if doc[i:i + len(term_words)] == term_words:
                    # 提取左侧上下文词
                    left_context = doc[max(0, i - window_size):i]
                    for word in left_context:
                        context_freq[word] += 1
                    # 提取右侧上下文词
                    right_context = doc[i + len(term_words):i + len(term_words) + window_size]
                    for word in right_context:
                        context_freq[word] += 1

        return context_freq
    
    def _calculate_context_score(self, term, window_size=1):
        """
        计算术语的上下文词部分得分
        :param term: 术语
        :param processed_corpus: 分词后的语料库
        :param window_size: 窗口大小
        :return: 上下文词部分的得分
        """
        # 获取上下文词及其频率
        context_freq = self._get_context_words(term, window_size)

        # 计算上下文词的权重（这里直接使用频率作为权重）
        context_weight = {word: freq for word, freq in context_freq.items()}

        # 计算上下文词部分得分
        context_score = sum(freq * context_weight[word] for word, freq in context_freq.items())

        return context_score
    
    def calculate_nc_value(self, window_size=1, alpha=0.8):
        """
        计算每个术语的 NC-value
        :window_size: 上下文窗口大小，默认为 2
        :param alpha: 权重参数，默认为 0.8
        """
        if "c-value" not in self.scores:
            self.calculate_c_value()
        
        # 计算 NC-value
        nc_values = {}
        for term in self.terms:
            self.context_scores[term] = self._calculate_context_score(term, window_size)
            nc_values[term] = alpha * self.scores["c-value"][term] + (1 - alpha) * self.context_scores[term]

        # 将结果存储到 self.scores 中
        self.scores["nc-value"] = nc_values

    def _calculate_idf(self):
        """
        计算每个术语的 IDF 值
        """
        N = len(self.processed_corpus)  # 文档总数
        for term in self.terms:
            self.term_idf[term] = math.log2(N / (1 + sum(1 for doc in self.processed_corpus if term in doc)))

    def calculate_tfidf(self):
        """
        计算每个术语的 TF-IDF 值
        """
        if self.term_idf == {}:
            self._calculate_idf()
        if self.term_freq == {}:
            self._calculate_term_freq()

        term_tfidf = {}
        for term in self.terms:
            term_tfidf[term] = self.term_freq[term] * self.term_idf[term]

        self.scores["tf-idf"] = term_tfidf


    def calculate_custom_score(self):
        """
        计算每个术语的自定义评分值, tf使用log缩放归一化
        """

        if self.term_idf == {}:
            self._calculate_idf()
        if self.term_freq == {}:
            self._calculate_term_freq()
        
        # 计算平均词频
        avg_term_freq = sum(self.term_freq.values()) / len(self.terms)

        # 计算自定义评分
        custom_scores = {}
        for term in self.terms:
            custom_scores[term] = math.log(1 + self.term_freq[term]) * self.term_idf[term] * math.sqrt(self.term_max_freq[term] / avg_term_freq) * (1 / (1 + math.exp(-self.term_length[term])))

        self.scores["custom-score"] = custom_scores

    def calculate_custom_score_v2(self):
        """
        计算每个术语的自定义评分值，tf不使用归一化
        """

        if self.term_idf == {}:
            self._calculate_idf()
        if self.term_freq == {}:
            self._calculate_term_freq()
        
        # 计算平均词频
        avg_term_freq = sum(self.term_freq.values()) / len(self.terms)

        # 计算自定义评分
        custom_scores = {}
        for term in self.terms:
            custom_scores[term] = self.term_freq[term] * self.term_idf[term] * math.sqrt(self.term_max_freq[term] / avg_term_freq) * (1 / (1 + math.exp(-self.term_length[term])))

        self.scores["custom-score-2"] = custom_scores


    def calculate_custom_score_v3(self):
        """
        计算每个术语的自定义评分值，tf使用相对频率归一化
        相对频率 = 术语频率 / 语料库中所有术语的总频率
        """
        if self.term_idf == {}:
            self._calculate_idf()
        if self.term_freq == {}:
            self._calculate_term_freq()
        
        # 计算平均词频
        avg_term_freq = sum(self.term_freq.values()) / len(self.terms)

        # 计算自定义评分
        custom_scores = {}
        for term in self.terms:
            custom_scores[term] = (self.term_freq[term] / sum(self.term_freq.values())) * self.term_idf[term] * math.sqrt(self.term_max_freq[term] / avg_term_freq) * (1 / (1 + math.exp(-self.term_length[term])))

        self.scores["custom-score-3"] = custom_scores


    def calculate_custom_score_v4(self):
        """
        计算每个术语的自定义评分值，tf使用相对频率归一化，无后面的max词频项
        相对频率 = 术语频率 / 语料库中所有术语的总频率
        """
        if self.term_idf == {}:
            self._calculate_idf()
        if self.term_freq == {}:
            self._calculate_term_freq()


        # 计算自定义评分
        custom_scores = {}
        for term in self.terms:
            custom_scores[term] = (self.term_freq[term] / sum(self.term_freq.values())) * self.term_idf[term] * (1 / (1 + math.exp(-self.term_length[term])))

        self.scores["custom-score-4"] = custom_scores


    def calculate_custom_score_v5(self):
        """
        计算每个术语的自定义评分值，tf使用相对频率归一化，无后面的max词频项，直接len
        相对频率 = 术语频率 / 语料库中所有术语的总频率
        """
        if self.term_idf == {}:
            self._calculate_idf()
        if self.term_freq == {}:
            self._calculate_term_freq()


        # 计算自定义评分
        custom_scores = {}
        for term in self.terms:
            custom_scores[term] = (self.term_freq[term] / sum(self.term_freq.values())) * self.term_idf[term] * self.term_length[term]

        self.scores["custom-score-4"] = custom_scores
        
        
        
    def add_custom_metric(self, metric_name, metric_func):
        """
        添加自定义评分指标
        :param metric_name: 指标名称
        :param metric_func: 计算指标的函数
        """
        self.scores[metric_name] = metric_func(self.terms, self.processed_corpus, self.scores)

    def get_scores(self) -> dict:
        """
        获取所有评分指标的结果
        :return: 包含所有评分指标的字典
        """
        return self.scores
    
    def calculate_pos_score(self, heading_levels, weights={0:0.25, 1:0.25, 2:0.25, 3:0.25}, alpha=0.7):
        '''
        引入位置得分
        :param heading_levels: 标题层级列表，格式为 [(标题文本, 标题层级)]
        :param weights: 字典类型，各级标题及其对应的权重参数
        :param alpha: α参数，覆盖度的调节参数，默认为0.7
        '''
        
        pos_scores = {}
        for term in self.terms:
            jieba.add_word(term, freq=1000)
            level_coverage = defaultdict(float)
            for heading, level in heading_levels:
                if term in heading:
                    heading_words = list(jieba.cut(heading))
                    term_freq_in_h = sum(1 for word in heading_words if term in word)
                    coverage = len(term) * term_freq_in_h / len(heading)  # 覆盖度
                    level_coverage[level] += coverage ** alpha
            pos_scores[term] = sum(weights.get(level, 0) * level_coverage.get(level, 0) for level in range(4))
        self.scores["pos-score"] = pos_scores

    def calculate_domain_score(self, term_to_scores: dict[str, list[float]]):
        '''
        引入领域得分
        :param term_to_scores: 字典类型，存储每个术语及其对应的领域得分列表
        '''
        domain_scores = {}
        domain_scores = {term: sum(scores) / len(scores) for term, scores in term_to_scores.items()}
        self.scores["domain-score"] = domain_scores


import re
import pandas as pd
from pathlib import Path
from typing import List, Dict

class LLMScorer:
    def __init__(self, client, candidates: Dict[str, list[str]]):
        ""
        """
        初始化评分器
        
        :param client: 大模型客户端实例
        :param candidates: 待评分术语及其上下文 {term: [context1, context2, ...]}
        """
        self.client = client
        self.candidates = candidates
        self.temp_path = Path("temp.xlsx")
        self.results = self._load_temp_results()
        self.error_terms = []

    def _is_legal_output(self, output: str) -> bool:
        """
        验证输出是否为0-10之间的合法数值
        
        :param output: 模型输出字符串
        :return: 是否合规
        """
        pattern = r'^(10(\.0)?|\d(\.\d)?)$'  # 匹配0-10的整数或一位小数
        if not re.match(pattern, output):
            return False
        return 0 <= float(output) <= 10

    def _load_temp_results(self) -> zip[str, str, float]:
        """加载临时结果文件"""
        if self.temp_path.exists():
            try:
                df = pd.read_excel(self.temp_path)
                return list(zip(df["term_name"], df["context"], df["domain-score"]))
            except Exception as e:
                print(f"加载临时文件失败: {e}")
        return []

    def _save_temp_results(self):
        """保存当前进度到临时文件"""
        if self.results:
            df = pd.DataFrame(
                list(self.results), 
                columns=["term_name", "context", "domain-score"]
            )
            df.to_excel(self.temp_path, index=False)

    def score_terms(self, system_prompt: str, user_prompt: str, max_retries: int = 3):
        """
        执行评分流程
        
        :param system_prompt: 系统提示词
        :param user_prompt: 用户指令
        :param max_retries: 最大重试次数
        """
        # 生成待处理项（术语+上下文组合）
        processed = {(term, ctx) for term, ctx, _ in self.results}
        pending_items = [
            (term, ctx)
            for term in self.candidates
            for ctx in self.candidates[term]
            if (term, ctx) not in processed
        ]
        
        print(f"待处理术语-上下文组合数: {len(pending_items)}/{sum(len(v) for v in self.candidates.values())}")

        for term, context in pending_items:
            score = None
            query_params = {"term": term, "text": context}
            
            for attempt in range(1, max_retries + 1):
                try:
                    output, _ = self.client.generate(
                        query=query_params,
                        instruction=user_prompt,
                        system=system_prompt
                    )
                    
                    if self._is_legal_output(output.strip()):
                        score = float(output)
                        break
                except Exception as e:
                    print(f"术语 '{term}' 上下文[{context[:20]}...] 第{attempt}次尝试失败: {e}")

            # 记录结果
            if score is not None:
                self.results.append((term, context, score))
                self._save_temp_results()
                print(f"✅ {term} [{context[:20]}...]: {score}")
            else:
                self.results.append((term, context, 0.0))
                self.error_terms.append((term, context))
                print(f"❌ {term} [{context[:20]}...]: 评分失败，默认赋值0")

    def save_final_results(self, output_path: str):
        """保存最终结果"""
        if self.results:
            final_df = pd.DataFrame(
                list(self.results),
                columns=["term_name", "context", "domain-score"]
            ).sort_values("domain-score", ascending=False)
            final_df.to_excel(output_path, index=False)
        print(f"结果已保存到: {output_path}")
        print(f"异常术语列表: {self.error_terms}")


if __name__ == "__main__":
    from common.ollama_client import OllamaClient
    from config.my_config_parser import MyConfigParser
    my_config = MyConfigParser()
    # 初始化参数
    client = OllamaClient("qwen2.5:7b-instruct-fp16")
    candidates = {
        "药物警戒": ["药物警戒制度很重要。", "药物警戒标准程序"], 
        "溶出度": ["溶出度是指药物在人体中的溶解度。"],
        "GMP认证": ["GMP认证是一种用于检验药物是否符合GMP标准的认证程序。"]
        }
    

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
    scorer.save_final_results("final_scores.xlsx")

    exit()

    corpus = [
        "这是一个用于术语提取的示例文档。",
        "术语提取是自然语言处理中的重要任务。",
        "我们使用 C-value 和 NC-value 算法进行术语提取。",
        "C-value 是一个基于文档频率的指标，而 NC-value 则结合了文档频率和上下文权重。",
    ]

    terms = ["示例", "文档", "术语", "提取", "自然语言处理", "C-value", "NC-value"]

    term_scorer = TermScorer(corpus, terms)

    term_scorer.calculate_c_value()
    term_scorer.calculate_nc_value()
    term_scorer.calcultate_custom_score()
    term_scorer.calculate_tfidf()
    term_scorer.calculate_pos_score([("这是一个用于术语提取的示例文档。", 0), ("术语提取是自然语言处理中的重要任务。", 1), ("我们使用 C-value 和 NC-value 算法进行术语提取。", 2)])
    term_scorer.calculate_domain_score({"示例": [2, 2, 4], "文档": [3, 2], "术语": [5, 4, 5], "提取": [3], "自然语言处理": [5, 5, 5],"C-value": [5, 5, 5]})

    scores = term_scorer.get_scores()

    print("Term frequencies:", term_scorer.term_freq)
    print("Term Nest:", term_scorer.nested_freq)

    print(f"C-value: {scores['c-value']}")
    print(f"NC-value: {scores['nc-value']}")
    print(f"Custom Score: {scores['custom-score']}")
    print(f"TF-IDF: {scores['tf-idf']}")
    print(f"POS Score: {scores['pos-score']}")
    print(f"Domain Score: {scores['domain-score']}")
