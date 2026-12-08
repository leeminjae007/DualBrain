import numpy as np
from sklearn.metrics import (auc, balanced_accuracy_score, cohen_kappa_score,
                             f1_score, precision_recall_curve, roc_auc_score)


def metrics(task, logits, labels):
    truth = labels.numpy()
    if task == "binary":
        probability = logits.float().sigmoid().numpy()
        prediction = (probability >= 0.5).astype(np.int64)
        precision, recall, _ = precision_recall_curve(truth, probability, pos_label=1)
        return {"balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
                "auprc": float(auc(recall, precision)),
                "auroc": float(roc_auc_score(truth, probability))}
    prediction = logits.argmax(dim=-1).numpy()
    return {"balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
            "kappa": float(cohen_kappa_score(truth, prediction)),
            "weighted_f1": float(f1_score(truth, prediction, average="weighted"))}
