'''
@author: mohy
@Date: 2025-02-24
'''


def p_r_f1_metric(preds: list, labels: list) -> dict:
    """
    计算精确率、召回率和 F1 值。
    
    :param preds: 预测术语列表
    :param labels: 真实术语列表
    :return: 包含 P、R、F1 值的字典
    """
    pred_set = set(preds)
    label_set = set(labels)
    print(f"pred:{len(pred_set)},gold:{len(label_set)}")
    TP = len(pred_set & label_set)
    FP = len(pred_set - label_set)  # 被错误地标记为术语
    FN = len(label_set - pred_set)  # 未能识别出的真正术语
    print(f"TP: {TP},FP: {FP},FN: {FN}")
    P = TP / (TP + FP)
    R = TP / (TP + FN)
    F1 = 2 * P * R / (P + R)
    metrics = {"P": P, "R": R, "F1": F1}
    return metrics



if __name__ == '__main__':
    pass



