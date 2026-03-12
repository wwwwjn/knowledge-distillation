from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.model_selection import train_test_split
from torch.optim import Adam
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_scheduler
import optuna
from functools import partial
import joblib
import pandas as pd
import torch
import torch.nn.functional as F
import sys
import os

# 将 deepseek-distillation 目录添加到系统路径中以允许导入 loss
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from loss.Total_Loss import total_loss as distillation_loss

def objective(trial):
    # 从贝叶斯优化器获得超参数
    # 使用 suggest_float 替换 suggest_uniform 和 suggest_loguniform
    learning_rate = trial.suggest_float("learning_rate", 1e-6, 1e-4, log=True)
    temperature = trial.suggest_float("temperature", 1.0, 10.0)
    lambda_ = trial.suggest_float("lambda_", 0.1, 0.9)  # lambda_ 对应 alpha
    batch_size = trial.suggest_categorical("batch_size", [4, 8, 12, 16, 32, 64])

    # AdaTempKD 超参数
    gamma = trial.suggest_float("gamma", 0.1, 5.0)  # 样本级温度调整系数
    decay_rate = trial.suggest_float("decay_rate", 0.8, 0.99)  # 训练级温度衰减率

    # 移动到GPU（如果可用）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 定义模型路径
    student_model_path = r"D:\deepseek-distillation\deepseek-distillation\Back_propagation\DistilBERT"
    teacher_model_path = r"D:\deepseek-distillation\deepseek-distillation\Back_propagation\DeepSeek_R1_1.5B"

    # 加载分词器和模型
    try:
        # 学生模型
        student_tokenizer = AutoTokenizer.from_pretrained(student_model_path, local_files_only=True)
        student_model = AutoModelForSequenceClassification.from_pretrained(student_model_path, num_labels=15, local_files_only=True)
        student_model.to(device)

        # 教师模型
        teacher_tokenizer = AutoTokenizer.from_pretrained(teacher_model_path, local_files_only=True)
        teacher_model = AutoModelForSequenceClassification.from_pretrained(teacher_model_path, num_labels=15, local_files_only=True, trust_remote_code=True)
        teacher_model.to(device)

    except Exception as e:
        print(f"加载模型或分词器时出错: {e}")
        # 在 Optuna 中，如果无法进行评估，可以返回一个很大的值或引发一个特殊的异常
        raise optuna.exceptions.TrialPruned()

    # 如果分词器没有 pad token，则设置一个
    if student_tokenizer.pad_token is None:
        student_tokenizer.pad_token = student_tokenizer.eos_token
        student_model.config.pad_token_id = student_model.config.eos_token_id
        
    if teacher_tokenizer.pad_token is None:
        teacher_tokenizer.pad_token = teacher_tokenizer.eos_token
        teacher_model.config.pad_token_id = teacher_model.config.eos_token_id

    # 加载和预处理数据
    df = pd.read_csv(r'D:\deepseek-distillation\deepseek-distillation\data\processed\train_balanced.csv')

    # 编码标签
    from sklearn.preprocessing import LabelEncoder
    label_encoder = LabelEncoder()
    df['Label_encoded'] = label_encoder.fit_transform(df['Label'])
    num_labels = len(label_encoder.classes_)

    # 准备输入数据
    # 注意：确保使用学生模型的分词器来处理输入，因为最终是学生模型在学习
    texts = df['Text'].tolist()
    labels = df['Label_encoded'].tolist()
    inputs = student_tokenizer(texts, padding=True, truncation=True, return_tensors="pt", max_length=512)
    
    # 将所有输入数据移动到同一个设备
    inputs = {key: val.to(device) for key, val in inputs.items()}
    y = torch.tensor(labels, device=device)

    # 创建 DataLoader
    dataset = TensorDataset(inputs['input_ids'], inputs['attention_mask'], y)
    
    # 划分训练集和验证集
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    epochs = 5 # 训练轮数

    # 初始化优化器
    optimizer = Adam(student_model.parameters(), lr=learning_rate)

    # --- 添加学习率调度器 ---
    num_training_steps = epochs * len(train_loader)
    # 通常设置 warmup_steps 为总步数的 5-10%
    num_warmup_steps = int(0.1 * num_training_steps) 

    lr_scheduler = get_scheduler(
        name="linear", # 使用线性衰减
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps
    )
    # --- 结束 ---

    # 训练学生模型并计算损失
    for epoch in range(epochs):  # 假设训练 5 个 epoch 进行实验
        # 训练级温度调度 (指数衰减)
        current_base_temp = temperature * (decay_rate ** epoch)
        
        student_model.train()  # 设置学生模型为训练模式
        teacher_model.eval()  # 设置教师模型为评估模式

        for batch in train_loader:
            optimizer.zero_grad()

            input_ids, attention_mask, true_labels = [b.to(device) for b in batch]
            batch_inputs = {'input_ids': input_ids, 'attention_mask': attention_mask}
            
            # 学生模型的前向传播
            student_outputs = student_model(**batch_inputs)
            student_logits = student_outputs.logits  # 从输出中获取 logits

            # 教师模型的前向传播 (禁用教师模型的梯度计算)
            with torch.no_grad():
                teacher_outputs = teacher_model(**batch_inputs)
                teacher_logits = teacher_outputs.logits  # 从输出中获取 logits
                
                # 计算教师模型的输出分布和熵
                teacher_probs = F.softmax(teacher_logits, dim=-1)
                entropy = -(teacher_probs * torch.log(teacher_probs + 1e-8)).sum(dim=-1) # shape: (batch_size,)
                
                # 计算样本级温度 (AdaTempKD), 形状为 (batch_size,)
                sample_temperatures = current_base_temp * (1 + gamma * entropy)

            # 计算知识蒸馏损失
            total_l, soft_l, hard_l = distillation_loss(
                student_logits=student_logits,
                teacher_logits=teacher_logits,
                true_labels=true_labels,  # 真实标签
                temperature=sample_temperatures, # 使用自动调节的样本级温度张量
                alpha=lambda_  # lambda_ 对应 alpha
            )

            total_l.backward()
            optimizer.step()
            lr_scheduler.step() # 更新学习率

    # 在这里，我们应该在验证集上评估模型，并返回验证损失或准确率
    # 为了简化，我们仍然返回最后一个 batch 的训练损失
    return total_l.item()  # 返回损失值 