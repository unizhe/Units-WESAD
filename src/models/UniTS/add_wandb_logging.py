import os

file_path = "exp/exp_sup.py"

with open(file_path, "r") as f:
    lines = f.readlines()

new_lines = []
imported_wandb = False

for i, line in enumerate(lines):
    # 1. 在文件开头导入 wandb
    if "import torch" in line and not imported_wandb:
        new_lines.append("import wandb\n")
        imported_wandb = True
    
    new_lines.append(line)

    # 2. 记录训练 Loss (Train Loss)
    # 找到打印 loss 的地方，在后面加上 wandb.log
    if 'print(f"** Epoch {epoch+1} train loss: {train_loss}")' in line:
        indent = line[:line.find("print")]
        new_lines.append(f"{indent}if wandb.run is not None:\n")
        new_lines.append(f"{indent}    wandb.log({{'train_loss': train_loss, 'epoch': epoch + 1}})\n")

    # 3. 记录 AUC 指标
    # 找到计算完 AUC 的地方
    if 'auc_pr = average_precision_score(gt, test_energy)' in line:
        indent = line[:line.find("auc_pr")]
        new_lines.append(f"{indent}if wandb.run is not None:\n")
        new_lines.append(f"{indent}    wandb.log({{'AUC_ROC': auc_roc, 'AUC_PR': auc_pr, 'epoch': epoch}})\n")

    # 4. 记录 F1 和其他详细指标
    # 找到计算完各项指标的地方 (tnr 计算是最后一步)
    if 'tnr = tn / (tn + fp)' in line:
        indent = line[:line.find("tnr")]
        new_lines.append(f"{indent}if wandb.run is not None:\n")
        new_lines.append(f"{indent}    wandb.log({{\n")
        new_lines.append(f"{indent}        f'f1_score_ar{{anomaly_ratio}}': f_score,\n")
        new_lines.append(f"{indent}        f'precision_ar{{anomaly_ratio}}': precision,\n")
        new_lines.append(f"{indent}        f'recall_ar{{anomaly_ratio}}': recall,\n")
        new_lines.append(f"{indent}        f'accuracy_ar{{anomaly_ratio}}': accuracy,\n")
        new_lines.append(f"{indent}        'epoch': epoch\n")
        new_lines.append(f"{indent}    }})\n")

with open(file_path, "w") as f:
    f.writelines(new_lines)

print("成功！已向 exp/exp_sup.py 添加了 wandb.log 代码。")
