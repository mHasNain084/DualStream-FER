# evaluate_model.py - Comprehensive Model Evaluation
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import MacroDataset, MicroClipDataset
from model import MacroModel, MicroModel
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             mean_squared_error, mean_absolute_error)
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import argparse
import json
import os


def calculate_rmse(predictions, targets, num_classes):
    """
    Calculate RMSE for classification task.
    Treats class indices as ordinal values.
    """
    rmse = np.sqrt(mean_squared_error(targets, predictions))
    return rmse


def calculate_metrics(y_true, y_pred, y_pred_probs, class_names):
    """
    Calculate comprehensive metrics for classification.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_pred_probs: Prediction probabilities
        class_names: List of class names
        
    Returns:
        Dictionary of metrics
    """
    num_classes = len(class_names)
    
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    
    # Precision, Recall, F1 (macro, micro, weighted)
    precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    precision_micro = precision_score(y_true, y_pred, average='micro', zero_division=0)
    precision_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    
    recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    recall_micro = recall_score(y_true, y_pred, average='micro', zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    f1_micro = f1_score(y_true, y_pred, average='micro', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # Per-class metrics
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    # RMSE (treating classes as ordinal)
    rmse = calculate_rmse(y_pred, y_true, num_classes)
    
    # MAE (Mean Absolute Error)
    mae = mean_absolute_error(y_true, y_pred)
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Per-class accuracy (diagonal of normalized confusion matrix)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    per_class_accuracy = cm_normalized.diagonal()
    
    metrics = {
        'overall': {
            'accuracy': accuracy,
            'precision_macro': precision_macro,
            'precision_micro': precision_micro,
            'precision_weighted': precision_weighted,
            'recall_macro': recall_macro,
            'recall_micro': recall_micro,
            'recall_weighted': recall_weighted,
            'f1_macro': f1_macro,
            'f1_micro': f1_micro,
            'f1_weighted': f1_weighted,
            'rmse': rmse,
            'mae': mae
        },
        'per_class': {
            class_names[i]: {
                'precision': float(precision_per_class[i]),
                'recall': float(recall_per_class[i]),
                'f1_score': float(f1_per_class[i]),
                'accuracy': float(per_class_accuracy[i])
            }
            for i in range(len(class_names))
        },
        'confusion_matrix': cm.tolist()
    }
    
    return metrics


def evaluate_macro_model(model, dataloader, device, class_names):
    """
    Evaluate macro expression model.
    
    Args:
        model: MacroModel instance
        dataloader: Test data loader
        device: Device to run evaluation on
        class_names: List of class names
        
    Returns:
        Dictionary of evaluation results
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    print("Evaluating Macro Model...")
    with torch.no_grad():
        for imgs, labels in tqdm(dataloader, desc="Testing"):
            imgs = imgs.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(imgs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # Calculate metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    metrics = calculate_metrics(all_labels, all_preds, all_probs, class_names)
    
    return metrics, all_labels, all_preds, all_probs


def evaluate_micro_model(model, dataloader, device, class_names):
    """
    Evaluate micro expression model.
    
    Args:
        model: MicroModel instance
        dataloader: Test data loader
        device: Device to run evaluation on
        class_names: List of class names
        
    Returns:
        Dictionary of evaluation results
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    print("Evaluating Micro Model...")
    with torch.no_grad():
        for clips, labels in tqdm(dataloader, desc="Testing"):
            clips = clips.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(clips)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # Calculate metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    metrics = calculate_metrics(all_labels, all_preds, all_probs, class_names)
    
    return metrics, all_labels, all_preds, all_probs


def plot_confusion_matrix(cm, class_names, save_path, title='Confusion Matrix'):
    """Plot and save confusion matrix"""
    plt.figure(figsize=(10, 8))
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Plot
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Normalized Count'})
    
    plt.title(title, fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved confusion matrix: {save_path}")
    plt.close()


def plot_metrics_comparison(metrics, class_names, save_path, title='Per-Class Metrics'):
    """Plot per-class metrics comparison"""
    per_class = metrics['per_class']
    
    # Extract metrics
    classes = class_names
    precision = [per_class[c]['precision'] for c in classes]
    recall = [per_class[c]['recall'] for c in classes]
    f1 = [per_class[c]['f1_score'] for c in classes]
    accuracy = [per_class[c]['accuracy'] for c in classes]
    
    # Plot
    x = np.arange(len(classes))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    bars1 = ax.bar(x - 1.5*width, precision, width, label='Precision', color='skyblue')
    bars2 = ax.bar(x - 0.5*width, recall, width, label='Recall', color='lightcoral')
    bars3 = ax.bar(x + 0.5*width, f1, width, label='F1-Score', color='lightgreen')
    bars4 = ax.bar(x + 1.5*width, accuracy, width, label='Accuracy', color='orange')
    
    ax.set_xlabel('Emotion Class', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2, bars3, bars4]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved metrics comparison: {save_path}")
    plt.close()


def plot_roc_curve(y_true, y_probs, class_names, save_path):
    """Plot ROC curves for multi-class classification"""
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize
    
    # Binarize labels for multi-class ROC
    y_true_bin = label_binarize(y_true, classes=range(len(class_names)))
    
    plt.figure(figsize=(12, 10))
    
    # Compute ROC curve for each class
    for i, class_name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, lw=2, 
                label=f'{class_name} (AUC = {roc_auc:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Multi-Class', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved ROC curves: {save_path}")
    plt.close()


def print_evaluation_report(metrics, model_type):
    """Print detailed evaluation report"""
    print("\n" + "=" * 80)
    print(f"{model_type.upper()} MODEL EVALUATION REPORT")
    print("=" * 80)
    
    # Overall metrics
    overall = metrics['overall']
    print("\nOVERALL METRICS:")
    print("-" * 80)
    print(f"  Accuracy:           {overall['accuracy']:.4f} ({overall['accuracy']*100:.2f}%)")
    print(f"\n  Precision:")
    print(f"    - Macro:          {overall['precision_macro']:.4f}")
    print(f"    - Micro:          {overall['precision_micro']:.4f}")
    print(f"    - Weighted:       {overall['precision_weighted']:.4f}")
    print(f"\n  Recall:")
    print(f"    - Macro:          {overall['recall_macro']:.4f}")
    print(f"    - Micro:          {overall['recall_micro']:.4f}")
    print(f"    - Weighted:       {overall['recall_weighted']:.4f}")
    print(f"\n  F1-Score:")
    print(f"    - Macro:          {overall['f1_macro']:.4f}")
    print(f"    - Micro:          {overall['f1_micro']:.4f}")
    print(f"    - Weighted:       {overall['f1_weighted']:.4f}")
    print(f"\n  Error Metrics:")
    print(f"    - RMSE:           {overall['rmse']:.4f}")
    print(f"    - MAE:            {overall['mae']:.4f}")
    
    # Per-class metrics
    print("\n" + "-" * 80)
    print("PER-CLASS METRICS:")
    print("-" * 80)
    print(f"{'Class':<20} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Accuracy':<12}")
    print("-" * 80)
    
    per_class = metrics['per_class']
    for class_name, class_metrics in per_class.items():
        print(f"{class_name:<20} "
              f"{class_metrics['precision']:<12.4f} "
              f"{class_metrics['recall']:<12.4f} "
              f"{class_metrics['f1_score']:<12.4f} "
              f"{class_metrics['accuracy']:<12.4f}")
    
    print("=" * 80 + "\n")


def save_results_to_json(metrics, save_path):
    """Save evaluation results to JSON"""
    with open(save_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"✓ Saved results to: {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate Facial Expression Recognition Models',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model selection
    parser.add_argument('--model_type', type=str, required=True,
                       choices=['macro', 'micro', 'both'],
                       help='Which model to evaluate')
    
    # Macro model arguments
    parser.add_argument('--macro_ckpt', type=str,
                       help='Path to macro model checkpoint')
    parser.add_argument('--macro_data', type=str,
                       help='Path to macro test dataset')
    
    # Micro model arguments
    parser.add_argument('--micro_ckpt', type=str,
                       help='Path to micro model checkpoint')
    parser.add_argument('--micro_data', type=str,
                       help='Path to micro test dataset')
    parser.add_argument('--T', type=int, default=16,
                       help='Number of frames for micro model')
    
    # General arguments
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for evaluation')
    parser.add_argument('--output_dir', type=str, default='evaluation_results',
                       help='Directory to save evaluation results')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Evaluate Macro Model
    if args.model_type in ['macro', 'both']:
        if not args.macro_ckpt or not args.macro_data:
            raise ValueError("--macro_ckpt and --macro_data required for macro evaluation")
        
        print("=" * 80)
        print("LOADING MACRO MODEL")
        print("=" * 80)
        
        # Load checkpoint
        checkpoint = torch.load(args.macro_ckpt, map_location=device)
        num_classes = checkpoint['state_dict']['head.1.weight'].shape[0]
        
        # Load class labels
        label_file = args.macro_ckpt.replace('.pth.tar', '_labels.json')
        if os.path.exists(label_file):
            with open(label_file, 'r') as f:
                class_names = json.load(f)
        else:
            class_names = [f'class_{i}' for i in range(num_classes)]
        
        print(f"Classes: {class_names}")
        
        # Create model
        model = MacroModel(num_classes=num_classes, cnn_backbone='resnet50',
                          embed_dim=768, transformer_depth=6)
        model.load_state_dict(checkpoint['state_dict'])
        model = model.to(device)
        
        # Load test dataset
        test_dataset = MacroDataset(root=args.macro_data, augment=False)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                                 shuffle=False, num_workers=0)
        
        print(f"Test samples: {len(test_dataset)}\n")
        
        # Evaluate
        metrics, y_true, y_pred, y_probs = evaluate_macro_model(
            model, test_loader, device, class_names
        )
        
        # Print report
        print_evaluation_report(metrics, 'MACRO')
        
        # Save results
        save_results_to_json(metrics, 
                            os.path.join(args.output_dir, 'macro_metrics.json'))
        
        # Plot confusion matrix
        cm = np.array(metrics['confusion_matrix'])
        plot_confusion_matrix(cm, class_names,
                            os.path.join(args.output_dir, 'macro_confusion_matrix.png'),
                            'Macro Expression Confusion Matrix')
        
        # Plot metrics comparison
        plot_metrics_comparison(metrics, class_names,
                              os.path.join(args.output_dir, 'macro_metrics_comparison.png'),
                              'Macro Expression Per-Class Metrics')
        
        # Plot ROC curves
        plot_roc_curve(y_true, y_probs, class_names,
                      os.path.join(args.output_dir, 'macro_roc_curves.png'))
    
    # Evaluate Micro Model
    if args.model_type in ['micro', 'both']:
        if not args.micro_ckpt or not args.micro_data:
            raise ValueError("--micro_ckpt and --micro_data required for micro evaluation")
        
        print("\n" + "=" * 80)
        print("LOADING MICRO MODEL")
        print("=" * 80)
        
        # Load checkpoint
        checkpoint = torch.load(args.micro_ckpt, map_location=device)
        num_classes = checkpoint['state_dict']['head.1.weight'].shape[0]
        
        # Load class labels
        label_file = args.micro_ckpt.replace('.pth.tar', '_labels.json')
        if os.path.exists(label_file):
            with open(label_file, 'r') as f:
                class_names = json.load(f)
        else:
            class_names = [f'class_{i}' for i in range(num_classes)]
        
        print(f"Classes: {class_names}")
        
        # Create model
        model = MicroModel(num_classes=num_classes, cnn_backbone='resnet18',
                          embed_dim=512, transformer_depth=4, T=args.T)
        model.load_state_dict(checkpoint['state_dict'])
        model = model.to(device)
        
        # Load test dataset
        test_dataset = MicroClipDataset(root=args.micro_data, T=args.T, augment=False)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                                 shuffle=False, num_workers=0)
        
        print(f"Test samples: {len(test_dataset)}\n")
        
        # Evaluate
        metrics, y_true, y_pred, y_probs = evaluate_micro_model(
            model, test_loader, device, class_names
        )
        
        # Print report
        print_evaluation_report(metrics, 'MICRO')
        
        # Save results
        save_results_to_json(metrics,
                            os.path.join(args.output_dir, 'micro_metrics.json'))
        
        # Plot confusion matrix
        cm = np.array(metrics['confusion_matrix'])
        plot_confusion_matrix(cm, class_names,
                            os.path.join(args.output_dir, 'micro_confusion_matrix.png'),
                            'Micro Expression Confusion Matrix')
        
        # Plot metrics comparison
        plot_metrics_comparison(metrics, class_names,
                              os.path.join(args.output_dir, 'micro_metrics_comparison.png'),
                              'Micro Expression Per-Class Metrics')
        
        # Plot ROC curves
        plot_roc_curve(y_true, y_probs, class_names,
                      os.path.join(args.output_dir, 'micro_roc_curves.png'))
    
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE!")
    print("=" * 80)
    print(f"\nResults saved to: {args.output_dir}/")
    print("\nGenerated files:")
    if args.model_type in ['macro', 'both']:
        print("  - macro_metrics.json")
        print("  - macro_confusion_matrix.png")
        print("  - macro_metrics_comparison.png")
        print("  - macro_roc_curves.png")
    if args.model_type in ['micro', 'both']:
        print("  - micro_metrics.json")
        print("  - micro_confusion_matrix.png")
        print("  - micro_metrics_comparison.png")
        print("  - micro_roc_curves.png")
    print()


if __name__ == "__main__":
    main()