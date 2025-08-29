from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    roc_auc_score, matthews_corrcoef, brier_score_loss,
    confusion_matrix, roc_curve
)
import matplotlib.plt as plt

def draw_acc_loss_plots(train_losses, val_losses, val_accuracies, accuracies_train):
    plt.figure(figsize=(16, 10))
    plt.plot(range(1, len(train_losses)+1), train_losses, label='Train Loss', marker='o')
    plt.plot(range(1, len(val_losses)+1), val_losses, label='Validation Loss', marker='o')
    plt.title('Train vs Validation Loss over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    plt.savefig("loss_over_epochs.png")
    plt.close()

    plt.figure(figsize=(16, 10))
    plt.plot(range(1, len(val_accuracies) + 1), val_accuracies, label='Validation Accuracy', marker='o', color='green')
    plt.plot(range(1, len(accuracies_train) + 1), accuracies_train, label='Train Accuracy', marker='o', color='blue')
    plt.title('Validation Accuracy vs Train Accuracy over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.legend()
    plt.savefig("accuracy_over_epochs.png")
    plt.close()


def get_lambda_u(epoch, warmup_epochs=10, total_epochs=100):
    if epoch < warmup_epochs:
        return 0.0
    else:
        return 1.0 * (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
    

def calculate_all_metrics(y_true, y_pred, y_prob, logger, model_name="Student"):
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')
        
        try:
            auc_score = roc_auc_score(y_true, y_prob)
        except ValueError:
            auc_score = 0.5  
            logger.warning("Single class detected, AUC set to 0.5")
        
        mcc = matthews_corrcoef(y_true, y_pred)
        
        brier = brier_score_loss(y_true, y_prob)
        
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        
        balanced_acc = (recall + specificity) / 2
        
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        
        roc_rates = {
                'fpr_val': fpr,
                'tpr_val': tpr
            }
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc_score,
            'mcc': mcc,
            'brier': brier,
            'specificity': specificity,
            'npv': npv,
            'balanced_accuracy': balanced_acc,
            'confusion_matrix': {'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn},
            'roc_rates': roc_rates
        }
        
        return metrics
    
def cycle_dataloader(dataloader):
    while True:
        for batch in dataloader:
            yield batch