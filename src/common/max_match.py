
'''
@author: mohy
@Date: 2024-10-22
'''
# 前后向最大匹配算法实现
'''
前向最大匹配：输入一句话，（1）从前向后取max_len个字作为字串，依次扫描词典，如果遇到词，则输出，如果遇不到，则去掉字串的最后一个字作为新的字串，（2）用新的字串，再重复步骤（1）
后向最大匹配：与前向最大匹配的不同是，从后往前取max_len个字，匹配失败，去掉最前的一个字
双向最大匹配：综合判断两种方式的结果，根据规则，取其中一种。
'''
class MaxMatch:
    def __init__(self, dic, max_len=5):
        # dic: str或list，str则是path，list是词列表
        self.max_len = max_len
        if isinstance(dic, str):
            self.dic = open(dic, encoding='utf-8').read().split('\n')
            self.dic = [word.strip() for word in self.dic if word]
        if isinstance(dic, list): self.dic = dic
    def forward_match(self, text):
        # 前向最大匹配
        result = []
        start_index = 0
        text_len = len(text)
        while text_len > start_index:
            for end_index in range(self.max_len + start_index, start_index, -1):
                sub_str = text[start_index: end_index]
                if sub_str in self.dic: 
                    result.append(sub_str)
                    start_index = end_index -1 
                    break # 退出for循环
            start_index += 1
        return result
    
    def backward_match(self, text):
        # 后向最大匹配
        result = []
        end_index = len(text)
        while end_index > 0:
            for start_index in range(end_index - self.max_len, end_index):
                sub_str = text[start_index: end_index]
                if sub_str in self.dic: 
                    result.append(sub_str)
                    end_index = start_index -1 
                    break
            end_index -= 1
        result.reverse()
        return result
    
    def match(self, text):
        # 双向最大匹配
        # 如果两者结果列表相同，则随便输出一个结果
        # 如果结果列表不同，返回最大词长更长的列表
        forward_res = self.forward_match(text)
        backward_res = self.backward_match(text)
        if forward_res == backward_res: return forward_res
        forward_max_len = max([len(word) for word in forward_res])
        backward_max_len = max([len(word) for word in backward_res])
        return forward_res if forward_max_len >= backward_max_len else backward_res

if __name__ == '__main__':
    text = '对于本通知要求的各省遴选的拟开展委托生产的试点品种上市申请，符合《食品药品监管总局关于解决药品注册申请积压实行优先审评审批的意见》（食药监药化管〔2016〕19号）的，申请人可以提出申请，国家食品药品监督管理总局药品审评中心纳入优先审评审批的，其研制现场核查、临床试验数据核查、生产现场检查、样品检验以及药品GMP认证等一并予以优先办理。在仿制药质量和疗效一致性评价工作中，药品批准文号持有人在报送通过一致性评价申请时，可以一并申请成为持有人。食品药品监管总局在批准通过一致性评价的同时明确持有人。'
    # 获取所有术语
    vocab_path = r"F:\mohongyi-thesis\code\pharmreg-terminology-extract\data\vocab.txt"
    with open(vocab_path, 'r', encoding='utf-8') as f:
        terms = [line.strip() for line in f.readlines() if line.strip()]
    dic = terms

    max_len = max([len(word) for word in dic])
    mm = MaxMatch(dic, max_len=max_len)

    backward_res = list(set(mm.backward_match(text)))
    res = list(set(mm.match(text)))

    # backward_res 和 res 列表中不相同的术语，集合并集减去交集
    not_same = list((set(backward_res) | set(res)) - (set(backward_res) & set(res)))

    print(f"双向和后向匹配的不同：{not_same}")
    print(f"双向有：{[term for term in not_same if term not in backward_res]}")
    print(f"后向有：{[term for term in not_same if term not in res]}")


    
