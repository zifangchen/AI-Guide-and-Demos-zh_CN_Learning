import os
import time
import re
import pickle
import json
import traceback

import openai
import tiktoken  # 用于 prompt_token_num()
import jinja2
from tqdm import tqdm

class OpenAIModel:
    """
    封装OpenAI API调用和缓存机制的类。
    
    用于调用OpenAI API，处理响应，并缓存结果以提高效率。
    
    属性:
        cache_file (str): 缓存文件的路径
        cache_dict (dict): 内存中的缓存字典
    """
    
    def __init__(self, cache_file="openai_cache"):
        """
        初始化OpenAI模型对象，设置缓存文件路径并加载缓存。
        
        参数:
            cache_file (str): 缓存文件的路径，默认为"openai_cache"
        """
        self.cache_file = cache_file
        self.cache_dict = self.load_cache()  # 加载缓存

    def save_cache(self):
        """
        将当前缓存保存到文件中。
        """
        with open(self.cache_file, "wb") as f:
            pickle.dump(self.cache_dict, f)

    def load_cache(self, allow_retry=True):
        """
        从文件加载缓存，支持重试机制。
        
        参数:
            allow_retry (bool): 是否允许重试加载缓存，默认为True
            
        返回:
            dict: 加载的缓存字典，如果文件不存在则返回空字典
        """
        if os.path.exists(self.cache_file):
            while True:
                try:
                    with open(self.cache_file, "rb") as f:
                        cache = pickle.load(f)
                    break
                except Exception:
                    if not allow_retry:
                        assert False
                    print("Pickle Error: 5秒后重试...")
                    time.sleep(5)
        else:
            # 如果文件不存在则初始化缓存
            cache = {}
        return cache

    def set_cache_file(self, file_name):
        """
        设置缓存文件名并重新加载缓存。
        
        参数:
            file_name (str): 新的缓存文件路径
        """
        self.cache_file = file_name
        self.cache_dict = self.load_cache()

    def get_response(self, content):
        """
        获取模型完成的文本，先检查缓存，若无则请求生成。
        
        参数:
            content (str): 提供给模型的输入内容
            
        返回:
            str: 模型生成的回复文本，如果出错则返回None
        """
        # 如果选择检查缓存，则会导致同问题不同trial的结果相同，这与实际想表达的内容不符，故注释
        # if content in self.cache_dict:
        #     return self.cache_dict[content]
        for _ in range(3):  # 尝试三次
            try:
                # 调用模型生成内容
                response = client.chat.completions.create(
                    model="qwen-turbo",
                    messages=[{"role": "user", "content": content}],
                    temperature=1.0,
                )
                completion = response.choices[0].message.content
                self.cache_dict[content] = completion
                return completion
            except Exception as e:
                print(e, "\n")
                time.sleep(1)
        return None

    def is_valid_key(self):
        """
        检查API密钥是否有效。
        
        返回:
            bool: 如果API密钥有效则返回True，否则返回False
        """
        for _ in range(4):  # 尝试四次
            try:
                response = client.chat.completions.create(
                    model="qwen-turbo",
                    messages=[{"role": "user", "content": "hi there"}],
                    temperature=1.0,
                    max_tokens=1
                )
                return True
            except Exception as e:
                traceback.print_exc()
                time.sleep(1)
        return False

    def prompt_token_num(self, prompt):
        """
        计算prompt的token数量。
        
        参数:
            prompt (str): 要计算token数量的prompt
            
        返回:
            int: token的数量
        """
        try:
            # 使用 gpt-3.5-turbo 的编码器，因为 tiktoken 库不支持自动识别 qwen-turbo 模型
            encoding = tiktoken.get_encoding("cl100k_base")  # 这是 GPT-3.5-turbo 所使用的编码器
            # 将 prompt 编码成 token，并返回 token 数量
            tokens = encoding.encode(prompt)
            return len(tokens)
        except Exception as e:
            print(f"计算 token 数量时出错: {e}")
            return 0

    def two_stage_completion(self, question, content):
        """
        两阶段完成：首先获取推理（注意，这里并非推理模型的思维链，而是直接输入 content 后得到的回复），再获取最终答案。
        
        参数:
            question (str): 原始问题
            content (str): 提供给模型的输入内容
            
        返回:
            dict: 包含prompt、推理过程和答案的字典
        """
        rationale = self.get_response(content)
        if not rationale:
            return {
                "prompt": content,
                "rationale": None,
                "answer": None
            }

        ans = self.get_response(content=f"Q:{question}\nA:{rationale}\nThe answer to the original question is (a number only): ")
        return {
            "prompt": content,
            "rationale": rationale,
            "answer": ans
        }

# 初始化模型
my_model = OpenAIModel()