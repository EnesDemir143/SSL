import torch
import torch.nn as nn
from tqdm import tqdm
import sys
sys.path.append('..')
from AllMatch.sharpening import sharpen_binary
from Train.set_seeds import set_all_seeds
from Logger.logger import create_log
from FetureExtract.utils_feature import extract_feature_tensor
from FixMatch.EMA_teacher import EMATeacher
from FixMatch.helperFixMatch import get_lambda_u, calculate_all_metrics, draw_acc_loss_plots, cycle_dataloader
from .AllMatch_val import validate_allmatch
from FixMatch.MemoryAndTimeTracker import ResourceTracker
from .AdaptiveThreshold import ClassWiseThreshold
import torch.nn.functional as F
import psutil
import time
import json
import pickle

NUM_CLASSES=2

def train_AllMatch(backbone, head_mlp, labeled_dataloader, 
                   unlabeled_dataloader, val_labeled_dataloader, 
                   val_unlabeled_dataloader,
                   device, optimizer, log_path, patience=8, thr_pred=None, EPOCHS=100, 
                   lambda_u: float = 1.0,
                   ema_decay: float = 0.999,
                   track_resources: bool = True, log_interval: int = 10, all_val_flag: bool = False
                   ,lambda_bc: float = 0.5, bc_temp: float | None = 0.5, use_mask_for_bc: bool = True):
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=0)   
    class_threshold = ClassWiseThreshold(num_classes=NUM_CLASSES, base_tau=0.95, ema=0.9, min_tau=0.7, device=device)
    resource_tracker = None
    if track_resources:
        resource_tracker = ResourceTracker(log_interval=log_interval)
        resource_tracker.start_tracking()
    
    g = set_all_seeds(42)
    app_logger = create_log(log_path)
    app_logger.info(f'Starting AllMatch training for {EPOCHS} epochs with resource tracking: {track_resources}')
    
    if track_resources:
        ram_total = psutil.virtual_memory().total / (1024**3)  # GB
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU"
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0
        
        system_info = (
            f"\n🖥️  System Information:\n"
            f"  💾 RAM: {ram_total:.1f} GB\n"
            f"  🎮 GPU: {gpu_name}\n"
            f"  📊 GPU Memory: {gpu_memory:.1f} GB\n"
            f"  🔍 Tracking Interval: {log_interval}s"
        )
        print(system_info)
        app_logger.info(system_info)
    
    train_losses = []
    val_losses = []
    
    
    # Teacher metrics dictionary
    teacher_metrics = {    
        'accuracies_val': [],
        'specificitys_val': [],
        'recall_val': [],
        'precision_val': [],
        'confusion_matrix_val': {
            "TP": [], "TN": [],
            "FP": [], "FN": []
        },
        'f1_val_list': [],
        'auc_val_list': [],
        'mcc_val': [],
        'brier_val': [],
        'npv_val': [],
        'balanced_accuracy_val': [],
        'roc_val': [],
        'val_model_supervised_outputs_per10': {
            "val_preds": [],
            "val_probs": [],
            "val_labels": []
        },
        'val_model_weak_outputs_per10': {
            "val_preds": [],
            "val_probs": [],
            "val_labels": []
        },
        'train_model_weak_outputs_per10': {
            "train_preds": [],
            "train_probs": [],
        }
    }
    
    student_metrics = {    
        'accuracies_val': [],
        'accuracies_train': [],
        'specificitys_train': [],
        'specificitys_val': [],
        'recall_train': [],
        'recall_val': [],
        'precision_val': [],
        'precision_train': [],
        'confusion_matrix_val': {
            "TP": [], "TN": [],
            "FP": [], "FN": []
        },
        'confusion_matrix_train': {
            "TP": [], "TN": [],
            "FP": [], "FN": []
        },
        'roc_val': [],
        'roc_train': [],
        'f1_val_list': [],
        'f1_train_list': [],
        'auc_val_list': [],
        'auc_train_list': [],
        'mcc_val': [],
        'mcc_train': [],
        'brier_val': [],
        'brier_train': [],
        'npv_val': [],
        'npv_train': [],
        'balanced_accuracy_val': [],
        'balanced_accuracy_train': [],
        'val_model_strong_outputs_per10': {
            "val_preds": [],
            "val_probs": [],
        },
        'val_model_supervised_outputs_per10': {
            "val_preds": [],
            "val_probs": [],
            "val_labels": []
        },
        'train_model_supervised_outputs_per10': {
            "train_preds": [],
            "train_probs": [],
            "train_labels": []
        },
        'train_model_strong_outputs_per10': {
            "train_preds": [],
            "train_probs": []
        }
    }
    
    head_mlp.to(device)
    backbone.to(device)
    
    ema_teacher = None
    ema_teacher = EMATeacher(backbone, head_mlp, ema_decay, 'cuda')
    ema_teacher.teacher_backbone.to(device)
    ema_teacher.teacher_head.to(device)
    app_logger.info(f'EMA Teacher initialized with decay rate: {ema_decay}')
    
    loss_fn = nn.CrossEntropyLoss()
    
    best_auc = 0
    best_f1 = 0
    
    patience_counter = 0
    
    for epoch in range(EPOCHS):  
        epoch_start_time = time.time()
        app_logger.info(f'Epoch {epoch+1}/{EPOCHS}')
        lambda_bc = lambda_bc * min(1.0, epoch / 10)
        lambda_u = get_lambda_u(epoch, 15, EPOCHS)
        
        all_pred_train = []
        all_labels_train = []
        all_probs_train = []
        total_loss = 0
        total_supervised_loss = 0
        total_unsupervised_loss = 0
        batch_count = 0
        unsupervised_batch_count = 0    
        
        all_train_weak_preds = [] 
        all_train_weak_probs = [] 
        
        all_train_strong_preds = [] 
        all_train_strong_probs = [] 
        
        head_mlp.train()
        backbone.train()
        ema_teacher
        
        
        unlabeled_cycle = cycle_dataloader(unlabeled_dataloader)
        
        for labeled_x, labels in tqdm(labeled_dataloader, desc=f'Train Epoch {epoch+1}', leave=False):
            labeled_x, labels = labeled_x.to(device), labels.to(device)
            
            # ===== SUPERVISED LOSS (Labeled Data) =====
            backbone_features = backbone(labeled_x)
            feature_tensor = extract_feature_tensor(backbone_features)
            predictions = head_mlp(feature_tensor)
            
            supervised_loss = loss_fn(predictions, labels)
            
            probs_train = torch.softmax(predictions, dim=1)[:, 1]
            if thr_pred is not None:
                preds_train = (probs_train > thr_pred).long()
            else:
                preds_train = torch.argmax(predictions, dim=1)
            
            all_pred_train.extend(preds_train.cpu().numpy())
            all_labels_train.extend(labels.cpu().numpy())
            all_probs_train.extend(probs_train.detach().cpu().numpy())
            
            # ===== UNSUPERVISED LOSS (Unlabeled Data) =====
            unsupervised_loss = 0
            
            unlabeled_weak_x, unlabeled_strong_x = next(unlabeled_cycle)
            
            unlabeled_weak_x = unlabeled_weak_x.to(device)
            unlabeled_strong_x = unlabeled_strong_x.to(device)
            
            with torch.no_grad():
                weak_predictions = ema_teacher.predict(unlabeled_weak_x)
                app_logger.debug("Using EMA teacher for pseudo-labels")
                
                weak_probs = torch.softmax(weak_predictions, dim=1)
                
                max_probs, pseudo_labels = torch.max(weak_probs, dim=1)
                class_threshold.update(max_probs, pseudo_labels)          
                threshold = class_threshold.get(pseudo_labels)      
                mask = max_probs >= threshold   
                                
                all_train_weak_probs.extend(weak_probs[:, 1].cpu().numpy())
                all_train_weak_preds.extend(pseudo_labels.cpu().numpy())
            
            B = unlabeled_weak_x.size(0)
            m = mask.sum()
            
            if mask.any():  
                strong_features = backbone(unlabeled_strong_x)
                strong_feature_tensor = extract_feature_tensor(strong_features)
                strong_predictions = head_mlp(strong_feature_tensor)
                
                strong_preds = torch.argmax(strong_predictions, dim=1)
                
                strong_probs = torch.softmax(strong_predictions, dim=1)
                all_train_strong_probs.extend(strong_probs[:, 1].cpu().numpy())
                all_train_strong_preds.extend(strong_preds.detach().cpu().numpy())
                
                mean_selected = loss_fn(strong_predictions[mask], pseudo_labels[mask])
                unsupervised_loss = mean_selected * (m.float() / B)
                
                # --- YENİ: Binary Consistency ---
                # teacher weak -> pozitif sınıf olasılığı (stop-grad)
                t_prob = weak_probs[:, 1].detach()
                if bc_temp is not None:
                    t_prob = sharpen_binary(t_prob, bc_temp)

                # student strong -> pozitif sınıf olasılığı
                s_prob = strong_probs[:, 1]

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
                unsupervised_loss = torch.tensor(0.0).to(device)
                bc_loss = torch.tensor(0.0, device=device)
                    
            unsupervised_batch_count+=1
            
            # ===== TOTAL LOSS =====
            total_batch_loss = supervised_loss + lambda_u * unsupervised_loss + bc_loss * lambda_bc
            
            optimizer.zero_grad()
            total_batch_loss.backward()
            optimizer.step()
        
            ema_teacher.update(backbone, head_mlp)

            total_loss += total_batch_loss.item()
            total_supervised_loss += supervised_loss.item()
            total_unsupervised_loss += unsupervised_loss.item() if isinstance(unsupervised_loss, torch.Tensor) else 0
            batch_count += 1
            
            if batch_count % 20 == 0:
                app_logger.info(
                    f"Batch {batch_count}: "
                    f"Total Loss = {total_batch_loss.item():.4f}, "
                    f"Supervised = {supervised_loss.item():.4f}, "
                    f"Unsupervised = {unsupervised_loss.item() if isinstance(unsupervised_loss, torch.Tensor) else 0:.4f}",
                    f"BC={bc_loss.item() if isinstance(bc_loss, torch.Tensor) else 0:.4f}"
                )
        
        avg_loss = total_loss / batch_count
        avg_supervised_loss = total_supervised_loss / batch_count
        avg_unsupervised_loss = total_unsupervised_loss / unsupervised_batch_count
        
        app_logger.info(
            f"Epoch {epoch+1} Training completed - "
            f"Avg Loss: {avg_loss:.4f}, "
            f"Avg Supervised: {avg_supervised_loss:.4f}, "
            f"Avg Unsupervised: {avg_unsupervised_loss:.4f}"
        )
        
        train_student_metrics = calculate_all_metrics(
            all_labels_train, all_pred_train, all_probs_train, app_logger, "Student supervised Train"
        )
        
        # Save student training metrics
        if ((epoch+1) % 10 == 0 or epoch==EPOCHS-1):
            student_metrics['train_model_supervised_outputs_per10']['train_preds'].append(all_pred_train)
            student_metrics['train_model_strong_outputs_per10']['train_preds'].append(all_train_strong_preds)
            student_metrics['train_model_strong_outputs_per10']['train_probs'].append(all_train_strong_probs)
            student_metrics['train_model_supervised_outputs_per10']['train_probs'].append(all_probs_train)
            student_metrics['train_model_supervised_outputs_per10']['train_labels'].append(all_labels_train)  
            
        student_metrics['accuracies_train'].append(train_student_metrics['accuracy'])
        student_metrics['precision_train'].append(train_student_metrics['precision'])
        student_metrics['recall_train'].append(train_student_metrics['recall'])
        student_metrics['f1_train_list'].append(train_student_metrics['f1'])
        student_metrics['auc_train_list'].append(train_student_metrics['auc'])
        student_metrics['specificitys_train'].append(train_student_metrics['specificity'])
        student_metrics['mcc_train'].append(train_student_metrics['mcc'])
        student_metrics['roc_train'].append(train_student_metrics['roc_rates'])
        student_metrics['brier_train'].append(train_student_metrics['brier'])
        student_metrics['npv_train'].append(train_student_metrics['npv'])
        student_metrics['balanced_accuracy_train'].append(train_student_metrics['balanced_accuracy'])
        
        # Save student training confusion matrix
        train_cm = train_student_metrics['confusion_matrix']
        student_metrics['confusion_matrix_train']['TP'].append(train_cm['TP'])
        student_metrics['confusion_matrix_train']['TN'].append(train_cm['TN'])
        student_metrics['confusion_matrix_train']['FP'].append(train_cm['FP'])
        student_metrics['confusion_matrix_train']['FN'].append(train_cm['FN'])

        if ((epoch+1) % 10 == 0 or epoch==EPOCHS-1):
            teacher_metrics['train_model_weak_outputs_per10']['train_preds'].append(all_train_weak_preds)    
            teacher_metrics['train_model_weak_outputs_per10']['train_probs'].append(all_train_weak_probs)       
        
        app_logger.info("=== HYPERPARAMETERS ===")
        app_logger.info(f"Threshol for Allmatch weak part: {threshold}")
        app_logger.info(f"Threshol for supervised part: {thr_pred}")
        app_logger.info(f"Lambda_u: {lambda_u}")
        app_logger.info(f"EMA Decay: {ema_decay}")
        app_logger.info(f"Learning Rate: {optimizer.param_groups[0]['lr']}")
        app_logger.info(f"Batch Size: {labeled_dataloader.batch_size}")
        app_logger.info(f"Lambda_bc: {lambda_bc}, BC_Temp: {bc_temp}, BC_Masked: {use_mask_for_bc}")
        app_logger.info("=" * 30)

        # ===== VALIDATION PHASE =====
        val_results = validate_allmatch(
            backbone, head_mlp, val_labeled_dataloader, 
            val_unlabeled_dataloader,
            device, threshold, thr_pred, lambda_u, app_logger, epoch, ema_teacher, lambda_bc, bc_temp, use_mask_for_bc
        )
        
        student_val_metrics = val_results['student_metrics']
        
        if ((epoch+1) % 10 == 0 or epoch==EPOCHS-1) or all_val_flag :
            student_metrics['val_model_supervised_outputs_per10']['val_probs'].append(val_results['probabilities'])
            student_metrics['val_model_supervised_outputs_per10']['val_preds'].append(val_results['predictions'])
            student_metrics['val_model_supervised_outputs_per10']['val_labels'].append(val_results['labels'])
            student_metrics['val_model_strong_outputs_per10']['val_probs'].append(val_results['val_model_strong_outputs']['val_probs'])
            student_metrics['val_model_strong_outputs_per10']['val_preds'].append(val_results['val_model_strong_outputs']['val_preds'])
        
        student_metrics['roc_val'].append(student_val_metrics['roc_rates'])
        student_metrics['accuracies_val'].append(student_val_metrics['accuracy'])
        student_metrics['precision_val'].append(student_val_metrics['precision'])
        student_metrics['recall_val'].append(student_val_metrics['recall'])
        student_metrics['f1_val_list'].append(student_val_metrics['f1'])
        student_metrics['auc_val_list'].append(student_val_metrics['auc'])
        student_metrics['specificitys_val'].append(student_val_metrics['specificity'])
        student_metrics['mcc_val'].append(student_val_metrics['mcc'])
        student_metrics['brier_val'].append(student_val_metrics['brier'])
        student_metrics['npv_val'].append(student_val_metrics['npv'])
        student_metrics['balanced_accuracy_val'].append(student_val_metrics['balanced_accuracy'])
        
        # Save confusion matrix values
        cm = student_val_metrics['confusion_matrix']
        student_metrics['confusion_matrix_val']['TP'].append(cm['TP'])
        student_metrics['confusion_matrix_val']['TN'].append(cm['TN'])
        student_metrics['confusion_matrix_val']['FP'].append(cm['FP'])
        student_metrics['confusion_matrix_val']['FN'].append(cm['FN'])
        
        # Save teacher validation metrics if available
        if ((epoch+1) % 10 == 0 or epoch==EPOCHS-1) or all_val_flag :
            teacher_metrics['val_model_weak_outputs_per10']['val_preds'].append(val_results['val_model_weak_outputs']['val_preds'])
            teacher_metrics['val_model_weak_outputs_per10']['val_probs'].append(val_results['val_model_weak_outputs']['val_probs'])
            teacher_metrics['val_model_supervised_outputs_per10']['val_probs'].append(val_results['teacher_probabilities'])
            teacher_metrics['val_model_supervised_outputs_per10']['val_preds'].append(val_results['teacher_predictions'])
            teacher_metrics['val_model_supervised_outputs_per10']['val_labels'].append(val_results['labels'])                
            
        teacher_val_metrics = val_results['teacher_metrics']
        teacher_metrics['roc_val'].append(teacher_val_metrics['roc_rates'])
        teacher_metrics['accuracies_val'].append(teacher_val_metrics['accuracy'])
        teacher_metrics['precision_val'].append(teacher_val_metrics['precision'])
        teacher_metrics['recall_val'].append(teacher_val_metrics['recall'])
        teacher_metrics['f1_val_list'].append(teacher_val_metrics['f1'])
        teacher_metrics['auc_val_list'].append(teacher_val_metrics['auc'])
        teacher_metrics['specificitys_val'].append(teacher_val_metrics['specificity'])
        teacher_metrics['mcc_val'].append(teacher_val_metrics['mcc'])
        teacher_metrics['brier_val'].append(teacher_val_metrics['brier'])
        teacher_metrics['npv_val'].append(teacher_val_metrics['npv'])
        teacher_metrics['balanced_accuracy_val'].append(teacher_val_metrics['balanced_accuracy'])
        
        teacher_cm = teacher_val_metrics['confusion_matrix']
        teacher_metrics['confusion_matrix_val']['TP'].append(teacher_cm['TP'])
        teacher_metrics['confusion_matrix_val']['TN'].append(teacher_cm['TN'])
        teacher_metrics['confusion_matrix_val']['FP'].append(teacher_cm['FP'])
        teacher_metrics['confusion_matrix_val']['FN'].append(teacher_cm['FN'])
        
        current_f1 = student_val_metrics['f1']
        current_auc = student_val_metrics['auc']
        
        is_best_model = (current_f1 > best_f1)
    
        if is_best_model:
            best_auc = current_auc
            best_f1 = current_f1
            
            torch.save({
                'epoch': epoch,
                'backbone': backbone.state_dict(),
                'head': head_mlp.state_dict(),
                'teacher_backbone': ema_teacher.teacher_backbone.state_dict(),
                'teacher_head': ema_teacher.teacher_head.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_metrics': val_results['student_metrics'],
                'student_metrics_history': student_metrics,
                'teacher_metrics_history': teacher_metrics ,
                'hyperparameters': {
                    'threshold': threshold,
                    'lambda_u': lambda_u,
                    'ema_decay': ema_decay,
                    'lambda_bc': lambda_bc
                }
            }, 'best_Allmatch_model.pth')
            
            app_logger.info(f"New best model saved! AUC: {current_auc:.4f}, F1: {current_f1:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1
            
        train_losses.append(avg_loss)
        val_losses.append(val_results['total_loss'])
        
        # Log resource stats
        if track_resources and resource_tracker:
            resource_tracker.log_epoch_stats(epoch, epoch_start_time, app_logger)
        
        scheduler.step()
    
        if patience_counter >= patience:
            app_logger.info(f"Early stopping triggered. Best AUC: {best_auc:.4f}, Best F1: {best_f1:.4f}")
            patience_counter = 0
        
        # Draw plots with updated data
        draw_acc_loss_plots(
            train_losses, val_losses, 
            student_metrics['accuracies_val'], student_metrics['accuracies_train']
        )
            
    app_logger.info("Allmatch training completed!")
    
    # Initialize resource variables
    resource_summary = {}
    detailed_logs = {}
    
    # Process resource tracking results
    if track_resources and resource_tracker:
        resource_tracker.stop_tracking()
        
        # Get summary statistics
        resource_summary = resource_tracker.get_summary_stats()
        detailed_logs = resource_tracker.get_detailed_logs()
        
        # Final summary log
        final_summary = (
            f"\n🎯 Training Completed - Resource Summary:\n"
            f"  ⏱️  Total Time: {resource_summary.get('total_training_time_hours', 0):.2f} hours\n"
            f"  📊 Avg Epoch Time: {resource_summary.get('average_epoch_time_seconds', 0):.1f}s\n"
            f"  🧠 Peak RAM: {resource_summary.get('peak_ram_usage_mb', 0):.1f}MB\n"
            f"  🎮 Peak GPU Memory: {resource_summary.get('peak_gpu_memory_mb', 0):.1f}MB\n"
            f"  💻 Avg CPU Usage: {resource_summary.get('average_cpu_usage_percent', 0):.1f}%\n"
            f"  🎮 Avg GPU Usage: {resource_summary.get('average_gpu_utilization_percent', 0):.1f}%"
        )
        print(final_summary)
        app_logger.info(final_summary)
    
    # Save comprehensive final metrics to file
    final_results = {
        'student_metrics': student_metrics,
        'teacher_metrics': teacher_metrics ,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_auc': best_auc,
        'best_f1': best_f1,
        'training_info': {
            'total_epochs': epoch + 1,
            'early_stopped': patience_counter >= patience,
            'best_epoch': epoch if is_best_model else None,
            'final_lr': optimizer.param_groups[0]['lr']
        },
        'hyperparameters': {
            'threshold': threshold,
            'lambda_bc': lambda_bc,
            'lambda_u_final': lambda_u,
            'ema_decay': ema_decay,
            'patience': patience,
            'initial_lr': scheduler.base_lrs[0],
            'batch_size_labeled': labeled_dataloader.batch_size,
            'batch_size_unlabeled': unlabeled_dataloader.batch_size if unlabeled_dataloader else None,
            'track_resources': track_resources,
            'log_interval': log_interval
        },
        'data_info': {
            'labeled_samples': len(labeled_dataloader.dataset),
            'unlabeled_samples': len(unlabeled_dataloader.dataset) if unlabeled_dataloader else 0,
            'val_labeled_samples': len(val_labeled_dataloader.dataset),
            'val_unlabeled_samples': len(val_unlabeled_dataloader.dataset) if val_unlabeled_dataloader else 0
        },
        'final_predictions': {
            'train_predictions': all_pred_train,
            'train_labels': all_labels_train, 
            'train_probabilities': all_probs_train
        }
    }
    
    # Add resource data only if tracking was enabled
    if track_resources and resource_tracker:
        final_results.update({
            'resource_summary': resource_summary,
            'detailed_resource_logs': detailed_logs,
            'system_info': {
                'total_ram_gb': psutil.virtual_memory().total / (1024**3),
                'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU",
                'gpu_memory_gb': torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0,
                'cpu_count': psutil.cpu_count(),
                'tracking_interval': log_interval
            }
        })
    
    with open('Allmatch_comprehensive_results.pkl', 'wb') as f:
        pickle.dump(final_results, f)
    
    json_results = final_results.copy()
    json_results.pop('final_predictions', None)
    json_results.pop('detailed_resource_logs', None)  
    
    with open('Allmatch_summary.json', 'w') as f:
        json.dump(json_results, f, indent=2, default=str)
    
    if resource_summary:
        with open('resource_summary.json', 'w') as f:
            json.dump(resource_summary, f, indent=2)
    
    app_logger.info("All training data and metrics saved to files:")
    app_logger.info("- Allmatch_comprehensive_results.pkl (complete data)")
    app_logger.info("- Allmatch_summary.json (readable summary)")
    if resource_summary:
        app_logger.info("- resource_summary.json (resource usage)")
    app_logger.info("- best_Allmatch_model.pth (best model weights)")
    
    return {
        'best_f1': best_f1,
        'best_auc': best_auc,
        'total_epochs': epoch + 1,
        'early_stopped': patience_counter >= patience,
        'final_results_path': 'allmatch_comprehensive_results.pkl'
    }