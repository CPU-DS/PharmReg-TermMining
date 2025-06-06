'''
@author: mohy
@Date: 2025-03-07
'''

from peft import  PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import requests
import json
from typing import Optional, Callable
from tenacity import retry, stop_after_attempt, wait_fixed


class BaseLLMClient:
    """大模型客户端基类"""
    def __init__(self, model_name: str):
        self.model_name = model_name
    
    def _prepare_messages(self, queries: list[str | dict] | str | dict, instruction: list | str, system: list | str) -> list[list[dict]]:
        """
        通用消息准备方法，将输入的查询、指令和系统提示转换为符合格式要求的消息列表。

        :param queries: 字典列表或字符串列表（批量处理），也可以是字符串或字典。
        :param instruction: 指令，可以是单个字符串或与queries等长的列表。
        :param system: 系统提示词，可以是单个字符串或与queries等长的列表。
        :return: 符合格式要求的消息列表，列表中的每个元素是一个消息子列表，每个消息子列表包含系统提示词和用户提示词的字典。
        """
        
        queries = [queries] if isinstance(queries, str) or isinstance(queries, dict) else list(queries)
        instruction = [instruction] * len(queries) if isinstance(instruction, str) else instruction
        system = [system] * len(queries) if isinstance(system, str) else system
        
        return [
            [
                {"role": "system", "content": sys},
                {"role": "user", "content": inst.format(**q) if isinstance(q, dict) else inst.format(q)}
            ]
            for q, inst, sys in zip(queries, instruction, system)
        ]

class HuggingFaceClient(BaseLLMClient):
    """本地模型调用"""
    def __init__(self, model_path: str, adapter_path: str = ""):
        super().__init__(os.path.basename(model_path))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_path = model_path
        self.adapter_path = adapter_path
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                use_fast=False,
                trust_remote_code=True,
                padding_side="left"
            )
        except Exception as e:
            raise RuntimeError(f"Tokenizer加载失败: {str(e)}")

        try:
            load_config = {
                "device_map": "auto",
                "torch_dtype": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                "trust_remote_code": True,
                "low_cpu_mem_usage": True  
            }

            if self.adapter_path:
                if not os.path.exists(adapter_path):
                    raise FileNotFoundError(f"适配器路径不存在: {adapter_path}")
                
                base_model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    **load_config
                )
                self.model = PeftModel.from_pretrained(
                    base_model,
                    self.adapter_path,
                    **load_config
                )
                self.model = self.model.merge_and_unload()  # 合并适配器
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    **load_config
                )

            # 多GPU
            if torch.cuda.device_count() > 1:
                self.model = torch.nn.DataParallel(self.model)
            
            self.model.to(self.device).eval()

        except Exception as e:
            raise RuntimeError(f"模型加载失败: {str(e)}")

    def __str__(self):
        return f"HuggingFaceClient(model_name={self.model_name},adapter_path={self.adapter_path}, device={self.device})"

    def generate(self, 
                 queries: list[str | dict] | str | dict, 
                 instruction: list[str] | str, 
                 system: list[str] | str = ""
                 ) -> tuple[list[str], int]:
        """
        模型生成，支持批量处理。

        :param queries: 字典列表或字符串列表（批量处理），也可以是字符串或字典。
        :param instruction: 指令，可以是单个字符串或与queries等长的列表。
        :param system: 系统提示词，默认为空字符串，可以是单个字符串或与queries等长的列表。
        :return: 包含输出结果列表和总token数量的元组。
        """

        # 参数标准化与消息构建
        messages_batch = self._prepare_messages(queries, instruction, system)
        
        # 批量化tokenize
        inputs = self.tokenizer.apply_chat_template(
            messages_batch,
            add_generation_prompt=True,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=4096,  
            pad_to_multiple_of=64,  # 显存对齐
            return_dict=True
        ).to(self.device)
        
        # 批量生成
        gen_kwargs = {
            "inputs_embeds": inputs.get("inputs_embeds"),
            "attention_mask": inputs["attention_mask"],
            "max_new_tokens": 1024,
            "do_sample": True,
            "top_p": 0.9,  # 使用top-p采样
            "temperature": 0.7,
            "repetition_penalty": 1.1,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        }
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                **gen_kwargs
            )
            
            # 计算总tokens
            input_length = inputs['input_ids'].shape[1]
            generated_tokens = outputs[:, input_length:]
            total_tokens = (input_length + generated_tokens.shape[1]) * len(queries)
            
            # 解码结果
            results = [
                self.tokenizer.decode(ids, skip_special_tokens=True)
                for ids in generated_tokens
            ]

        return results, total_tokens


class OllamaClient(BaseLLMClient):
    def __init__(self, model_name: str, base_url: str = 'http://localhost:11434'):
        super().__init__(model_name)
        self.base_url = base_url

    def __str__(self):
        return f"OllamaClient(model_name={self.model_name}, base_url={self.base_url})"
        
    def generate(self, queries: list[str | dict] | str | dict, instruction: list[str] | str, system: list[str] | str | None = None, callback: Callable | None = None) -> tuple[list[str], int] | tuple[None, None]:
        """
        模型生成，支持批量处理，并可传入回调函数处理流式响应。

        :param queries: 字典列表或字符串列表（批量处理），也可以是字符串或字典。
        :param instruction: 指令，可以是单个字符串或与queries等长的列表。
        :param system: 系统提示词，默认为None，可以是单个字符串或与queries等长的列表。
        :param callback: 回调函数，用于处理流式响应的每个块，默认为None。
        :return: 包含输出结果列表和总token数量的元组；若生成失败，返回 (None, None)。
        """
        try:
            # 处理批量请求
            queries = [queries] if isinstance(queries, str) or isinstance(queries, dict) else list(queries)
            instruction = [instruction] * len(queries) if isinstance(instruction, str) else instruction
            system = [system] * len(queries) if isinstance(system, str) else system
            
            all_results = []
            total_tokens = 0  # token计数器
            
            for q, inst, sys in zip(queries, instruction, system):
                url = f"{self.base_url}/api/generate"
                payload = {
                    "model": self.model_name,
                    "prompt": inst.format(**q) if isinstance(q, dict) else inst.format(q),
                    "system": sys,
                    "stream": True
                }
                # 过滤空值参数
                payload = {k: v for k, v in payload.items() if v is not None}
                
                full_response = ""
                current_tokens = 0  # 当前请求的token计数
                
                with requests.post(url, json=payload, stream=True) as response:
                    response.raise_for_status()
                    
                    for line in response.iter_lines():
                        if line:
                            chunk = json.loads(line)
                            if callback:
                                callback(chunk)
                            
                            # 捕获token使用量
                            if chunk.get("done"):
                                current_tokens = chunk.get("eval_count", 0) + chunk.get("prompt_eval_count", 0)
                            
                            if not chunk.get("done"):
                                full_response += chunk.get("response", "")
                                
                    total_tokens += current_tokens  
                    all_results.append(full_response)
                        
            return all_results, total_tokens
            
        except Exception as e:
            print(f"生成失败: {str(e)}")
            return None, None  # 保持错误时返回None, None



class OpenAIClient(BaseLLMClient):
    def __init__(self, model_name: str, api_key: str, base_url: str):
        super().__init__(model_name)
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.stream = False  # 默认关闭流式传输

    def __str__(self):
        return f"OpenAIClient(model_name={self.model_name}, base_url={self.client.base_url})"

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(2))  # 重试3次，每次间隔2秒
    def generate(self, queries: list[str | dict] | str | dict, instruction: list[str] | str, system: list[str] | str = "") -> tuple[list[str], int]:
        """
        模型生成方法，支持批量处理用户输入。

        :param queries: 字典列表或字符串列表（批量处理），也可以是字符串或字典。
        :param instruction: 指令，可以是单个字符串或与queries等长的列表。
        :param system: 系统提示词，默认为空字符串，可以是单个字符串或与queries等长的列表。
        :return: 包含输出结果列表和总token数量的元组。
        """
        messages_batch = self._prepare_messages(queries, instruction, system)
        total_tokens = 0
        all_results = []
        
        for messages in messages_batch:
            create_kwargs = {
                "model": self.model_name,
                "messages": messages,
                "stream": self.stream,
            }
            
            if self.stream:
                create_kwargs["stream_options"] = {"include_usage": True}
                
            response = self.client.chat.completions.create(**create_kwargs)
            
            # 流式响应处理
            if self.stream:
                content = ""
                for chunk in response:
                    if chunk.choices:
                        delta = chunk.choices[0].delta
                        content += delta.content or ""
                total_tokens += chunk.usage.total_tokens
            # 非流式响应处理    
            else:
                content = response.choices[0].message.content
                total_tokens += response.usage.total_tokens
            
            all_results.append(content)
        
        return all_results, total_tokens

if __name__ == "__main__":
    model_path = r"/home/mohongyi/00-proj/LLaMA-Factory/my_model_cache/qwen/Qwen2.5-7B-Instruct"
    adapter_path = r""
    client = TFClient(model_path, adapter_path)
    instruction = "You are a helpful assistant."
    # query = "请问你叫什么名字"  # 输入单个句子也可以
    query = ["请问你叫什么名字", "请简单介绍奥卡姆剃刀原理"]
    res, consume_tokens = client.generate(query, instruction)
    print(res)