这是一个学习项目
来源于Github
https://github.com/Hoper-J/AI-Guide-and-Demos-zh_CN?tab=readme-ov-file

00.大模型API获取
在阿里云百炼上创建阿里API Key：sk-71052776fb984faf9f117c4a781ba3ec

01.初识 LLM API：环境配置与多轮对话演示
在Linux上设置环境变量：
    export OPENAI_API_KEY="your-api-key"
写入配置文件：
    echo 'export OPENAI_API_KEY="your-api-key"' >> ~/.bashrc
    source ~/.bashrc  # 重新加载配置文件
os.getenv() 是 Python 中 os 模块的一个函数，用于获取系统环境变量的值，语法：
    os.getenv('VARIABLE_NAME', default_value)
'VARIABLE_NAME': 
    要获取的环境变量的名称。
default_value (可选): 
    如果环境变量不存在，可以指定一个默认值，当环境变量未设置时将返回该默认值。
流式输出Streaming Output:
    使用直接的对话模式需要等待大模型生成结束后，才传回每个部分拼接后的结果，而流式输出可以实时了解到生成的信息，
    让使用者在模型生成的时候进行阅读，从而利用上中间的等待时间，这是一个可以同步进行的事情，等待浪费了我们的时间。
    毕竟有些回答刚一开口就可以否决掉。

02.简单入门：通过 API 与 Gradio 构建 AI 应用
导入库gradio：
    使用 Gradio 可以将复杂的 API 调用封装在一个简单的交互界面中，
    用户可以通过文本框、按钮、滑块等 UI 元素与大模型进行交互。
    每次运行前，注意连接API导入和配置正确，可以运行 python init_API.py

03.进阶指南：自定义 Prompt 提升大模型解题能力
暂时略，后续需要的时候再回来学习

04.认识 LoRA：从线性层到注意力机制
LoRA：全称 Low-Rank Adaptation，是一种用于微调大型预训练模型的技术。
    它的核心思想是通过低秩分解减少微调时的参数量，而不牺牲模型的性能。
    论文原文：LoRA: Low-Rank Adaptation of Large Language Models
    LoRA 的核心在于利用低秩分解来近似模型权重的更新，这一思想源自之前的研究。
    这些研究表明：过参数化（over-parametrized）模型的学习特征位于一个低维的内在子空间中。
在 LoRA 中，作者提出了一个重要的假设：
    在模型适配（adaptation）或者说微调的过程中，权重的变化（即 ∆W）同样是“低秩”的。
    LoRA可以用于线性层、单头注意力层（用于Q=XW的W里）。
注意：nn.Parameter()里面的参数就是要训练的数据，PyTorch会自动计算更新它们的梯度。
仅有 LoRA 模型没用，需要原始的预训练模型。

05.理解 Hugging Face 的 AutoModel 系列：不同任务的自动模型加载类
Hugging Face：
    为开发者提供了丰富的预训练模型，覆盖各种自然语言处理任务。
    为了简化模型的加载和使用，Hugging Face 中的 Transformers 库提供了一系列 AutoModel 类，
    这些类能够根据模型名称自动选择适当的模型架构和预训练权重。
特征提取或自定义任务：使用 AutoModel。
    文本生成：使用 AutoModelForCausalLM。
    填空任务：使用 AutoModelForMaskedLM。
    机器翻译、文本摘要：使用 AutoModelForSeq2SeqLM。
    抽取式问答：使用 AutoModelForQuestionAnswering。
    命名实体识别：使用 AutoModelForTokenClassification。
    文本分类：使用 AutoModelForSequenceClassification。
实际上，Hugging Face 中本就有一个快捷的方式查看这个模型的作用：
    点击模型页面右侧的 Use this model 按钮。
    对于语言模型，通常你会看到 Transformers，点击它。
查看模型的参数信息：
    切换到 Files and versions 页面。
    点击模型文件名后的小图标。
    另外，config.json 也非常值得关注，它描述了模型的架构和超参数，也同样决定了 AutoModel 应该如何加载这个模型。
查看 __init__ forward ：可以使用 inspect.source(model.__init___) 等或 help 快速查看
    __init__ 方法是模型的初始化函数，定义了模型的基本架构，包括预训练权重的加载和任务特定层的添加。
    forward 方法定义了模型的前向传播逻辑，负责处理输入并生成输出。通常对应于 model(x) 的调用。

06.开始实践：部署你的第一个语言模型
部署：下载到本地后，启动一个服务（如Flask或FastAPI应用），让模型可以相应外部请求，持续运行
模型部署流程：
    准备模型：设置为评估模式 model.eval()
    准备输入：文本 → token ID → 移动到设备
    生成：使用束搜索生成 200 个 token 的文本
    输出：token ID → 可读文本并打印
部署模型为API服务：可以选用FastAPI和Flask
    暂时略，后续需要的时候再回来学习

07.探究模型参数与显存的关系以及不同精度造成的影响
模型的参数量一般直接影响它的学习和表示能力：
    参数数量 = Σ每层（权重weight + 偏置bias）
模型大小（字节）= 参数数量 × 每个参数的字节数
对于一个拥有 10 亿（1B / 1,000,000,000） 参数的模型，使用 32 位浮点数（float32, 简称 FP32） 表示，每个参数占用 
32 ÷ 8 = 4 字节，即:模型大小 = 1,000,000,000 × 4 字节  = 4 GB。由此可得，1B (十亿) FP32 参数约等于 4 GB 显存。
消费级 GPU（如 RTX 4090 最高 48G）。
而在实际部署模型时，GPU 不仅需要容纳模型参数，还需要处理其他数据，这意味着更大的显存占用量。
FP,BF,INT的区别在于 bit 的分配，例如 FP32 由 1 位 sign 和 8 位 exponent 和 23 位 mantissa 构成。
训练时的显存占用主要由以下部分组成：
    模型参数：模型的权重和偏置。
    优化器状态：如动量和二阶矩估计等，取决于优化器的类型，单纯的 SGD 不占显存。
    Adam 优化器：需要存储一阶和二阶动量，各自占用模型参数大小的空间。
    梯度：每个参数对应一个梯度，数据类型与模型参数相同。
    中间激活值：前向传播过程中产生的激活值，需要在反向传播中使用，其显存占用与 Batch Size、序列长度以及模型架构相关。
    批量大小（Batch Size）：一次处理的数据样本数量。
    其他开销：CUDA 上下文、显存碎片等。
推理时的显存占用主要包括：
    模型参数：同训练阶段一致。
    中间激活值：仅保留当前步的激活值，相较于训练阶段，小非常多。
    批量大小（Batch Size）：一次处理的数据样本数量。
训练阶段的显存占用：
    以 1B 参数的模型为例，假设训练时使用 Adam，精度使用 FP32，仅考虑与模型参数挂钩的显存计算：
    模型参数：4 GB
    梯度：4 GB
    优化器状态（Adam：一阶和二阶动量）：8 GB（2 × 4 GB）
    总显存 = 4 GB（参数）+ 4 GB（梯度）+ 8 GB（优化器状态）= 16 GB
测试阶段的显存占用：
    模型参数：4 GB
    总显存 = 4 GB（参数）
不同数值精度格式来储存模型参数也可以降低显存占用。
VRAM Estimator 可以用于计算所需显存：https://vram.asmirnov.xyz/?ref=blog.runpod.io
PyTorch 提供了 torch.cuda.amp 模块：
    from torch.cuda.amp import GradScaler, autocast
    scaler = GradScaler()  # 初始化梯度缩放器
    with autocast():  # 启用混合精度，默认 FP16
使用 Hugging Face 的模型，可以直接使用 Accelerate 库：
    from accelerate import Accelerator
    accelerator = Accelerator(fp16=True) # 初始化 Accelerator，开启混合精度
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)
    # 使用 accelerator.prepare() 函数包装模型、优化器和数据加载器

08. 尝试微调 LLM：让它会写唐诗

09. 深入理解 Beam Search：原理, 示例与代码实现

10. Top-K vs Top-P：生成式模型中的采样策略与 Temperature 的影响

11. DPO 微调示例：根据人类偏好优化 LLM 大语言模型

12. Inseq 特征归因：可视化解释 LLM 的输出

13. 了解人工智能可能存在的偏见

14. PEFT：在大模型中快速应用 LoRA

15. 用 API 实现 AI 视频摘要：动手制作属于你的 AI 视频助手

16. 用 LoRA 微调 Stable Diffusion：拆开炼丹炉，动手实现你的第一次 AI 绘画

17. 浅谈 RTN 模型量化：非对称 vs 对称.md

18. 模型量化技术概述及 GGUF & GGML 文件格式解析

19a. 从加载到对话：使用 Transformers 本地运行量化 LLM 大模型（GPTQ & AWQ）
19b. 从加载到对话：使用 Llama-cpp-python 本地运行量化 LLM 大模型（GGUF）

20. RAG 入门实践：从文档拆分到向量数据库与问答构建

21. BPE vs WordPiece：理解 Tokenizer 的工作原理与子词分割方法

22a. 微调 LLM：实现抽取式问答
22b. 作业 - Bert 微调抽取式问答