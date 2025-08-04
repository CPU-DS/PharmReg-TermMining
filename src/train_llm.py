'''
@author: mohy
@Date: 2025-01-10
'''

from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForSeq2Seq, EvalPrediction, TrainerCallback
from datasets import Dataset, DatasetDict
from peft import get_peft_model, PeftModel, LoraConfig, TaskType
import torch
torch.cuda.empty_cache()
import pandas as pd
import os
from functools import partial
import argparse
import warnings
warnings.filterwarnings("ignore")  # 忽略警告信息

# 设置环境变量
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"

class QwenTrainer:
    def __init__(
        self,
        model_name_or_path,  # 支持本地模型路径或远程模型名称
        dataset_dir,         # 存放训练集、验证集和测试集的文件夹路径
        train_name,       # 训练集名称
        valid_name,       # 验证集名称
        output_dir="./results",
        use_flash_attn2=True, # 是否使用flash attention 2
        num_train_epochs=3,
        per_device_train_batch_size=4,
        max_length=1024,
        prompt_info = {},
    ):
        self.model_name_or_path = model_name_or_path
        self.dataset_dir = dataset_dir
        self.train_name = train_name
        self.valid_name = valid_name
        self.train_path = os.path.join(self.dataset_dir, self.train_name)
        self.valid_path = os.path.join(self.dataset_dir, self.valid_name)
        self.output_dir = output_dir
        self.attn_implementation = "flash_attention_2" if use_flash_attn2 else "eager"
        self.num_train_epochs = num_train_epochs
        self.per_device_train_batch_size = per_device_train_batch_size
        self.max_length = max_length
        self.prompt_info = prompt_info

        # 加载预训练模型和分词器
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_name_or_path, device_map={"": "cuda:0"},low_cpu_mem_usage=True, torch_dtype=torch.bfloat16, attn_implementation = self.attn_implementation, use_cache = False)

        # 加载本地数据集
        self.dataset = DatasetDict()
        self.load_dataset()
        print(f"训练集大小：{len(self.dataset['train'])}，验证集大小：{len(self.dataset['valid'])}")
        
    def load_dataset(self):
        # 加载本地数据集
        train_df = pd.read_excel(self.train_path)
        valid_df = pd.read_excel(self.valid_path)
        
        train_dataset = Dataset.from_pandas(train_df)
        self.dataset["train"] = train_dataset.map(partial(data_process_func, tokenizer=self.tokenizer, max_length=self.max_length, prompt_info=self.prompt_info), remove_columns=train_dataset.column_names,batched=False)
        valid_dataset = Dataset.from_pandas(valid_df)
        self.dataset["valid"] = valid_dataset.map(partial(data_process_func, tokenizer=self.tokenizer, max_length=self.max_length, prompt_info=self.prompt_info), remove_columns=valid_dataset.column_names, batched=False)

        
    def _eval_metric(self, eval_pred: EvalPrediction):
        # 解码预测和标签
        predictions, labels = eval_pred
        decoded_preds = self.tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = self.tokenizer.batch_decode(labels, skip_special_tokens=True)
        
        # 提取术语（去掉后缀）
        def extract_terms(term_list):
            terms = []
            for term_str in term_list:
                if term_str and type(term_str) == str:  
                    terms += [term.strip() for term in term_str.split(",")]
            return terms
        preds = extract_terms(decoded_preds)
        labels = extract_terms(decoded_labels)
        
        # 计算 P,R,F1
        pred_set = set(preds)
        label_set = set(labels)
        TP = len(pred_set & label_set)
        FP = len(pred_set - label_set)  
        FN = len(label_set - pred_set) 
        print(f"TP:{TP},FP:{FP},FN:{FN}")
        P = TP / (TP + FP)
        R = TP / (TP + FN)
        F1 = 2 * P * R / (P + R)
        
        metrics = {"P": P, "R": R, "F1": F1}
        return metrics
        
        
    def train(self):
        # 定义训练参数
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=self.num_train_epochs,
            per_device_train_batch_size=self.per_device_train_batch_size,
            gradient_accumulation_steps=4,  # 梯度累积步数
            learning_rate=1e-4,
            save_strategy="epoch",
            # save_steps=500,
            # save_total_limit=2,
            logging_dir="./logs",
            logging_steps=500,
            eval_strategy="steps",
            eval_steps=500,
            save_on_each_node=True,
            # load_best_model_at_end=True,
            gradient_checkpointing=True, # 用于启用或禁用梯度检查点技术，启用能解决显存不足问题
            
        )
        
        # 定义lora微调参数
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,   # 任务类型，自回归、序列到序列...
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],  # 指定要更新的模块
            inference_mode=False, # 训练模式
            r=8, # Lora 秩，秩越低，参数越少，模型越轻量。
            lora_alpha=32, # Lora的缩放因子
            lora_dropout=0.1# Dropout 比例
        )
        self.model = get_peft_model(self.model, lora_config)

        # 开启梯度检查点
        self.model.enable_input_require_grads()
        
        # 初始化Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.dataset["train"],  
            eval_dataset=self.dataset["valid"],  
            # compute_metrics=self._eval_metric,
            data_collator=DataCollatorForSeq2Seq(tokenizer=self.tokenizer, padding=True), 
        )
        
        # 添加自定义回调函数，日志打印训练集、验证集指标
        custom_callback = CustomMetricsCallback(trainer)
        trainer.add_callback(custom_callback)

        # 开始训练
        trainer.train()

        # 保存模型
        trainer.save_model(self.output_dir)
        
class CustomMetricsCallback(TrainerCallback):
    '''
    自定义计算训练集和验证集指标并在logging_steps和eval_steps时打印
    '''
    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state, control, **kwargs):
        # 在每个eval_steps时打印训练集和验证集的指标
        if state.global_step % args.eval_steps == 0:
            # 计算训练集指标
            train_metrics = self.trainer.evaluate(eval_dataset=self.trainer.train_dataset, metric_key_prefix="train")
            print(f"Step {state.global_step} - Train Metrics: {train_metrics}")

            # 计算验证集指标（自动调用 compute_metrics）
            eval_metrics = self.trainer.evaluate(eval_dataset=self.trainer.eval_dataset, metric_key_prefix="eval")
            print(f"Step {state.global_step} - Eval Metrics: {eval_metrics}")
    
def data_process_func(row, tokenizer, max_length, prompt_info: dict):
    """
    自定义数据集处理函数
    """
    request = tokenizer(f"<|im_start|>system\n{prompt_info.get('system_prompt', '')}<|im_end|>\n<|im_start|>user\n{prompt_info.get('user_prompt', '') + row['input']}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
    response = tokenizer(f"{row['output']}", add_special_tokens=False)
    input_ids = request["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    attention_mask = request["attention_mask"] + response["attention_mask"] + [1]  # eos token补充为1
    labels = [-100] * len(request["input_ids"]) + response["input_ids"] + [tokenizer.pad_token_id]  
    if len(input_ids) > max_length:  # 做一个截断
        input_ids = input_ids[:max_length]
        attention_mask = attention_mask[:max_length]
        labels = labels[:max_length]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }
    
def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name_or_path', type=str, required=True, help='模型名称或路径')
    parser.add_argument('--dataset_dir', type=str, required=True, help='数据集文件夹')
    parser.add_argument('--output_dir', type=str, default='./outputs', help='保存路径')
    parser.add_argument('--num_train_epochs', type=int, default=3, help='训练轮数')
    parser.add_argument('--per_device_train_batch_size', type=int, default=8, help='训练批次大小')
    parser.add_argument('--learning_rate', type=float, default=5e-5, help='学习率')
    parser.add_argument('--max_length', type=int, default=1024, help='最大长度')
    parser.add_argument('--use_flash_attn2', type=bool, default=True, help='是否使用flash attention 2')
    return parser.parse_args()

    


if __name__ == "__main__":
    from config.my_config_parser import MyConfigParser
    my_config = MyConfigParser()

    args = get_args()
    
    # 初始化QwenTrainer
    qwen_trainer = QwenTrainer(
        model_name_or_path=args.model_name_or_path, 
        dataset_dir=args.dataset_dir, 
        train_name="train.xlsx",       
        valid_name="valid.xlsx",      
        output_dir=args.output_dir,
        use_flash_attn2=args.use_flash_attn2,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        max_length=args.max_length,
        prompt_info = {
            "system_prompt": my_config.get_extract_prompt('system_prompt'), 
            "user_prompt": my_config.get_extract_prompt('user_prompt')
            },
    )

    # 开始微调
    qwen_trainer.train()