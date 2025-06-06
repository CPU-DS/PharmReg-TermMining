from modelscope import snapshot_download

# 在初始化QwenTrainer前添加下载逻辑
model_dir = snapshot_download('qwen/Qwen2.5-7B-Instruct', 
                            cache_dir='/home/houfengzhen/mohongyi/PharmReg-TermMining/model_cache')

