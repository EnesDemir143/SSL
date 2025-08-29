from .set_seeds import set_all_seeds
import torch
import torch.nn as nn
from tqdm import tqdm
import sys
sys.path.append('..')
from FetureExtract.utils_feature import extract_feature_tensor
from FixMatch.helperFixMatch import calculate_all_metrics, cycle_dataloader
from .sharpening import sharpen_binary
import torch.nn.functional as F

def validate_allmatch(backbone, head_mlp, val_labeled_dataloader, 
                     val_unlabeled_dataloader,
                     device, threshold, thr_pred, lambda_u, logger, epoch, ema_teacher=None, 
                     lambda_bc: float = 0.5, bc_temp: float | None = 0.5, use_mask_for_bc: bool = True):
    
    g = set_all_seeds(42)
    
    backbone.eval()
    head_mlp.eval()
    
    loss_fn = nn.CrossEntropyLoss()
    
    val_labeled_loss = 0
    val_unlabeled_loss = 0
    val_total_loss = 0
    val_correct = 0
    val_total = 0
    val_batch_count = 0
    val_bc_loss = 0.0
    
    val_teacher_correct = 0 
    val_teacher_labeled_loss = 0 
    
    all_val_preds = []
    all_val_labels = []
    all_val_probs = []
    
    all_val_teacher_preds = [] 
    all_val_teacher_probs = [] 
    
    all_val_weak_preds = [] 
    all_val_weak_probs = [] 
    
    all_val_strong_preds = [] 
    all_val_strong_probs = [] 
    
    with torch.no_grad():
        val_unlabeled_iter = cycle_dataloader(val_unlabeled_dataloader)
        
        for val_x, val_labels in tqdm(val_labeled_dataloader, desc=f'Validate Epoch {epoch+1}', leave=False):
            val_x, val_labels = val_x.to(device), val_labels.to(device)
            
            # ===== LABELED VALIDATION =====
            backbone_features = backbone(val_x)
            feature_tensor = extract_feature_tensor(backbone_features)
            predictions = head_mlp(feature_tensor)
            
            labeled_loss = loss_fn(predictions, val_labels)
            val_labeled_loss += labeled_loss.item()
            
            probs = torch.softmax(predictions, dim=1)
            if thr_pred is not None:
                preds = (probs[:, 1] > thr_pred).long()
            else:
                preds = torch.argmax(predictions, dim=1)
            
            val_correct += (preds == val_labels).sum().item()
            val_total += val_labels.size(0)
            
            all_val_preds.extend(preds.cpu().numpy())
            all_val_labels.extend(val_labels.cpu().numpy())
            all_val_probs.extend(probs[:, 1].cpu().numpy())
            
            # ===== EMA TEACHER VALIDATION =====
            teacher_predictions = ema_teacher.predict(val_x)
            teacher_loss = loss_fn(teacher_predictions, val_labels)
            val_teacher_labeled_loss += teacher_loss.item()
            
            teacher_probs = torch.softmax(teacher_predictions, dim=1)
            if thr_pred is not None:
                teacher_preds = (teacher_probs[:, 1] > thr_pred).long()
            else:
                teacher_preds = torch.argmax(teacher_predictions, dim=1)
            
            val_teacher_correct += (teacher_preds == val_labels).sum().item()
            
            all_val_teacher_preds.extend(teacher_preds.cpu().numpy())
            all_val_teacher_probs.extend(teacher_probs[:, 1].cpu().numpy())
            
            # ===== UNLABELED VALIDATION =====
            unlabeled_loss = 0

            val_unlabeled_weak_x, val_unlabeled_strong_x = next(val_unlabeled_iter)
            
            val_unlabeled_weak_x = val_unlabeled_weak_x.to(device)
            val_unlabeled_strong_x = val_unlabeled_strong_x.to(device)
            
            weak_predictions = ema_teacher.predict(val_unlabeled_weak_x)
                
            weak_probs = torch.softmax(weak_predictions, dim=1)
            
            max_probs, pseudo_labels = torch.max(weak_probs, dim=1)
            mask = max_probs >= threshold
            
            all_val_weak_probs.extend(weak_probs[:, 1].cpu().numpy())
            all_val_weak_preds.extend(pseudo_labels.cpu().numpy()) 
            
            B = val_unlabeled_weak_x.size(0)
            m = mask.sum()

            if mask.sum() > 0:
                strong_features = backbone(val_unlabeled_strong_x)
                strong_feature_tensor = extract_feature_tensor(strong_features)
                strong_predictions = head_mlp(strong_feature_tensor)

                strong_probs = torch.softmax(strong_predictions, dim=1)
                strong_preds = torch.argmax(strong_predictions, dim=1)                    
                
                mean_selected = loss_fn(strong_predictions[mask], pseudo_labels[mask])
                unlabeled_loss = mean_selected * (m.float() / B) 
                
                all_val_strong_probs.extend(strong_probs[:, 1].cpu().numpy())
                all_val_strong_preds.extend(strong_preds.cpu().numpy())
                
                t_prob = weak_probs[:, 1]  # teacher weak probs (detach zaten no_grad içindeyiz)
                if bc_temp is not None:
                    t_prob = sharpen_binary(t_prob, bc_temp)

                s_prob = strong_probs[:, 1]  # student strong probs

                if use_mask_for_bc:
                    if m.item() > 0:
                        bc_loss = F.binary_cross_entropy(s_prob[mask], t_prob[mask])
                    else:
                        bc_loss = torch.tensor(0.0, device=device)
                else:
                    bc_loss = F.binary_cross_entropy(s_prob, t_prob)
            else:   
                strong_preds = torch.zeros_like(pseudo_labels)
                strong_probs = torch.zeros(pseudo_labels.size(0), 2).to(device)
                unlabeled_loss = torch.tensor(0.0).to(device)
                bc_loss = torch.tensor(0.0, device=device)
                
            val_unlabeled_loss += unlabeled_loss.item()
            total_batch_loss = labeled_loss + lambda_u * unlabeled_loss + lambda_bc * bc_loss
            val_total_loss += total_batch_loss.item()
            val_bc_loss += float(bc_loss.item())
            val_batch_count += 1
    
    val_accuracy = val_correct / val_total if val_total > 0 else 0
    val_teacher_accuracy = val_teacher_correct / val_total if val_total > 0  else 0
    avg_val_labeled_loss = val_labeled_loss / val_batch_count
    avg_val_teacher_labeled_loss = val_teacher_labeled_loss / val_batch_count
    avg_val_unlabeled_loss = val_unlabeled_loss / val_batch_count
    avg_val_total_loss = val_total_loss / val_batch_count
    avg_val_bc_loss = val_bc_loss / val_batch_count if val_batch_count > 0 else 0.0

    
    pseudo_label_usage = 0
    total_unlabeled_samples = 0
        
    with torch.no_grad():
        for val_unlabeled_weak_x, _ in val_unlabeled_dataloader:
            val_unlabeled_weak_x = val_unlabeled_weak_x.to(device)
            
            weak_predictions = ema_teacher.predict(val_unlabeled_weak_x)
                
            weak_probs = torch.softmax(weak_predictions, dim=1)
            max_probs, _ = torch.max(weak_probs, dim=1)
            
            pseudo_label_usage += (max_probs >= threshold).sum().item()
            total_unlabeled_samples += val_unlabeled_weak_x.size(0)
    
    pseudo_label_ratio = pseudo_label_usage / total_unlabeled_samples if total_unlabeled_samples > 0 else 0
    
    student_metrics = calculate_all_metrics(
            all_val_labels, all_val_preds, all_val_probs, logger, "Student"
        )
    
    teacher_metrics = {}
    if  len(all_val_teacher_preds) > 0:
        teacher_metrics = calculate_all_metrics(
            all_val_labels, all_val_teacher_preds, all_val_teacher_probs, logger, "Teacher"
        )
    
    logger.info(f"=== DETAILED METRICS EPOCH {epoch+1} ===")
    
    logger.info("--- STUDENT MODEL ---")
    logger.info(f"Accuracy: {student_metrics['accuracy']:.4f}")
    logger.info(f"Precision: {student_metrics['precision']:.4f}")
    logger.info(f"Recall (Sensitivity): {student_metrics['recall']:.4f}")
    logger.info(f"F1-Score: {student_metrics['f1']:.4f}")
    logger.info(f"AUC: {student_metrics['auc']:.4f}")
    logger.info(f"MCC: {student_metrics['mcc']:.4f}")
    logger.info(f"Brier Score: {student_metrics['brier']:.4f}")
    logger.info(f"Specificity: {student_metrics['specificity']:.4f}")
    logger.info(f"NPV: {student_metrics['npv']:.4f}")
    logger.info(f"Balanced Accuracy: {student_metrics['balanced_accuracy']:.4f}")
    
    cm = student_metrics['confusion_matrix']
    logger.info(f"Confusion Matrix: TP={cm['TP']}, TN={cm['TN']}, FP={cm['FP']}, FN={cm['FN']}")
    
    if teacher_metrics:
        logger.info("--- TEACHER MODEL ---")
        logger.info(f"Teacher Accuracy: {teacher_metrics['accuracy']:.4f}")
        logger.info(f"Teacher Precision: {teacher_metrics['precision']:.4f}")
        logger.info(f"Teacher Recall: {teacher_metrics['recall']:.4f}")
        logger.info(f"Teacher F1: {teacher_metrics['f1']:.4f}")
        logger.info(f"Teacher AUC: {teacher_metrics['auc']:.4f}")
        logger.info(f"Teacher MCC: {teacher_metrics['mcc']:.4f}")
        logger.info(f"Teacher Brier: {teacher_metrics['brier']:.4f}")
        
        logger.info("--- TEACHER vs STUDENT ---")
        logger.info(f"AUC Diff (T-S): {teacher_metrics['auc'] - student_metrics['auc']:.4f}")
        logger.info(f"F1 Diff (T-S): {teacher_metrics['f1'] - student_metrics['f1']:.4f}")
        logger.info(f"MCC Diff (T-S): {teacher_metrics['mcc'] - student_metrics['mcc']:.4f}")
    
    logger.info(f"Pseudo-label Usage: {pseudo_label_ratio:.2%}")
    logger.info("=" * 60)
    
    validation_results = {
        'student_accuracy': val_accuracy,
        'labeled_loss': avg_val_labeled_loss,
        'unlabeled_loss': avg_val_unlabeled_loss,
        'total_loss': avg_val_total_loss,
        'pseudo_label_ratio': pseudo_label_ratio,
        'predictions': all_val_preds,
        'labels': all_val_labels,
        'probabilities': all_val_probs,
        'val_model_strong_outputs':{
            'val_probs': all_val_strong_probs,
            'val_preds': all_val_strong_preds
        },
        'bc_loss': avg_val_bc_loss,
        'lambda_bc': lambda_bc,
        'bc_temp': bc_temp,
        'use_mask_for_bc': use_mask_for_bc,
        'student_metrics': student_metrics,
    }
    
    validation_results.update({
        'teacher_accuracy': val_teacher_accuracy,
        'teacher_labeled_loss': avg_val_teacher_labeled_loss,
        'teacher_predictions': all_val_teacher_preds,
        'teacher_probabilities': all_val_teacher_probs,
        'teacher_metrics': teacher_metrics,
    })
    validation_results.update({
        'val_model_weak_outputs':{
            'val_probs': all_val_weak_probs,
            'val_preds': all_val_weak_preds
        }
    })
    
    return validation_results