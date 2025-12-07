# train_micro.py - FINAL CORRECTED VERSION
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import MicroClipDataset
from model import MicroModel
from utils import (save_checkpoint, accuracy, adjust_learning_rate,
                   AverageMeter, count_parameters, EarlyStopping)
import argparse
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
import os
import json
import time

def train_epoch(model, loader, criterion, optimizer, device, scaler, epoch):
    """
    Train the model for one epoch.
    
    Args:
        model: MicroModel instance
        loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        scaler: GradScaler for mixed precision training
        epoch: Current epoch number
        
    Returns:
        Tuple of (average_loss, average_accuracy)
    """
    model.train()
    
    # Meters to track metrics
    loss_meter = AverageMeter('Loss')
    acc_meter = AverageMeter('Acc')
    batch_time = AverageMeter('Time')
    
    end = time.time()
    
    # Progress bar
    pbar = tqdm(loader, desc=f"Epoch {epoch+1} [TRAIN]")
    
    for batch_idx, (clips, labels) in enumerate(pbar):
        clips = clips.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        batch_size = clips.size(0)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass with mixed precision
        with autocast():
            outputs = model(clips)
            loss = criterion(outputs, labels)
        
        # Backward pass
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # Calculate accuracy
        acc1 = accuracy(outputs, labels, topk=(1,))[0]
        
        # Update meters
        loss_meter.update(loss.item(), batch_size)
        acc_meter.update(acc1.item(), batch_size)
        batch_time.update(time.time() - end)
        end = time.time()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'acc': f'{acc_meter.avg:.2f}%',
            'time': f'{batch_time.avg:.2f}s'
        })
    
    return loss_meter.avg, acc_meter.avg

def validate(model, loader, criterion, device, epoch):
    """
    Validate the model.
    
    Args:
        model: MicroModel instance
        loader: Validation data loader
        criterion: Loss function
        device: Device to validate on
        epoch: Current epoch number
        
    Returns:
        Tuple of (average_loss, average_accuracy)
    """
    model.eval()
    
    # Meters to track metrics
    loss_meter = AverageMeter('Loss')
    acc_meter = AverageMeter('Acc')
    
    # Progress bar
    pbar = tqdm(loader, desc=f"Epoch {epoch+1} [VAL]")
    
    with torch.no_grad():
        for clips, labels in pbar:
            clips = clips.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch_size = clips.size(0)
            
            # Forward pass
            outputs = model(clips)
            loss = criterion(outputs, labels)
            
            # Calculate accuracy
            acc1 = accuracy(outputs, labels, topk=(1,))[0]
            
            # Update meters
            loss_meter.update(loss.item(), batch_size)
            acc_meter.update(acc1.item(), batch_size)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss_meter.avg:.4f}',
                'acc': f'{acc_meter.avg:.2f}%'
            })
    
    return loss_meter.avg, acc_meter.avg

def main():
    parser = argparse.ArgumentParser(
        description='Train Micro Facial Expression Recognition Model',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Dataset parameters
    parser.add_argument('--data', type=str, required=True,
                       help='Path to dataset directory (must contain train/ and val/ subdirs)')
    parser.add_argument('--num_classes', type=int, default=None,
                       help='Number of classes (auto-detected if not specified)')
    parser.add_argument('--T', type=int, default=16,
                       help='Number of frames per clip')
    parser.add_argument('--image_size', type=int, default=224,
                       help='Input image size')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=60,
                       help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=8,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=5e-5,
                       help='Initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay for optimizer')
    parser.add_argument('--lr_decay_epoch', type=int, default=25,
                       help='Decay learning rate every N epochs')
    parser.add_argument('--lr_decay_factor', type=float, default=0.1,
                       help='Learning rate decay factor')
    
    # Model parameters
    parser.add_argument('--backbone', type=str, default='resnet18',
                       choices=['resnet18', 'resnet34', 'resnet50'],
                       help='CNN backbone architecture')
    parser.add_argument('--embed_dim', type=int, default=512,
                       help='Transformer embedding dimension')
    parser.add_argument('--transformer_depth', type=int, default=4,
                       help='Number of transformer layers')
    
    # Checkpoint parameters
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints/micro',
                       help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume training from')
    parser.add_argument('--save_freq', type=int, default=10,
                       help='Save checkpoint every N epochs')
    
    # Other parameters
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--early_stopping', type=int, default=None,
                       help='Enable early stopping with patience (epochs)')
    parser.add_argument('--print_freq', type=int, default=10,
                       help='Print frequency during training')
    
    args = parser.parse_args()
    
    # Set random seed for reproducibility
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 70)
    print(f"Training Micro Expression Model")
    print("=" * 70)
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    print(f"Clip Length (T): {args.T} frames")
    print("=" * 70)
    
    # Create datasets
    print("\nLoading datasets...")
    train_ds = MicroClipDataset(
        root=os.path.join(args.data, 'train'),
        T=args.T,
        augment=True,
        image_size=args.image_size
    )
    val_ds = MicroClipDataset(
        root=os.path.join(args.data, 'val'),
        T=args.T,
        augment=False,
        image_size=args.image_size
    )
    
    # Auto-detect number of classes
    if args.num_classes is None:
        args.num_classes = len(train_ds.classes)
        print(f"Auto-detected {args.num_classes} classes: {train_ds.classes}")
    
    # Validate that train and val have same classes
    if train_ds.classes != val_ds.classes:
        raise ValueError(
            f"Train and val datasets have different classes!\n"
            f"Train: {train_ds.classes}\n"
            f"Val: {val_ds.classes}"
        )
    
    print(f"Training clips: {len(train_ds)}")
    print(f"Validation clips: {len(val_ds)}")
    
    # Create data loaders (num_workers=0 to avoid MTCNN issues)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True  # Drop last incomplete batch
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    
    # Create model
    print("\nBuilding model...")
    model = MicroModel(
        num_classes=args.num_classes,
        cnn_backbone=args.backbone,
        embed_dim=args.embed_dim,
        transformer_depth=args.transformer_depth,
        pretrained=True,
        T=args.T
    )
    model = model.to(device)
    
    total_params = count_parameters(model, trainable_only=False)
    trainable_params = count_parameters(model, trainable_only=True)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Mixed precision scaler
    scaler = GradScaler()
    
    # Early stopping
    early_stopping = None
    if args.early_stopping:
        early_stopping = EarlyStopping(patience=args.early_stopping, mode='max')
        print(f"Early stopping enabled with patience={args.early_stopping}")
    
    # Resume from checkpoint if specified
    start_epoch = 0
    best_val_acc = 0.0
    
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"\nLoading checkpoint from {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            start_epoch = checkpoint['epoch']
            best_val_acc = checkpoint.get('best_val_acc', 0.0)
            
            # Verify T parameter matches
            saved_T = checkpoint.get('T', args.T)
            if saved_T != args.T:
                print(f"⚠ WARNING: Checkpoint was trained with T={saved_T}, but current T={args.T}")
            
            print(f"✓ Resumed from epoch {start_epoch}")
            print(f"✓ Best validation accuracy: {best_val_acc:.2f}%")
        else:
            print(f"⚠ No checkpoint found at {args.resume}")
    
    # Training loop
    print("\n" + "=" * 70)
    print(f"Starting training for {args.epochs} epochs")
    print("=" * 70)
    
    training_start_time = time.time()
    
    for epoch in range(start_epoch, args.epochs):
        # Adjust learning rate
        current_lr = adjust_learning_rate(
            optimizer,
            epoch,
            args.lr,
            lr_decay_epoch=args.lr_decay_epoch,
            decay_factor=args.lr_decay_factor
        )
        
        print(f"\nEpoch [{epoch+1}/{args.epochs}] - Learning Rate: {current_lr:.6f}")
        
        # Train for one epoch
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, scaler, epoch
        )
        
        # Validate
        val_loss, val_acc = validate(
            model, val_loader, criterion, device, epoch
        )
        
        # Print epoch summary
        print(f"\n{'='*70}")
        print(f"Epoch {epoch+1} Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        
        # Check if best model
        is_best = val_acc > best_val_acc
        if is_best:
            improvement = val_acc - best_val_acc
            best_val_acc = val_acc
            print(f"  ✓ New best model! Improvement: +{improvement:.2f}%")
        
        print(f"{'='*70}")
        
        # Save checkpoint
        if (epoch + 1) % args.save_freq == 0 or is_best:
            save_checkpoint(
                state={
                    'epoch': epoch + 1,
                    'state_dict': model.state_dict(),
                    'best_val_acc': best_val_acc,
                    'optimizer': optimizer.state_dict(),
                    'num_classes': args.num_classes,
                    'T': args.T,
                    'args': vars(args)
                },
                is_best=is_best,
                checkpoint_dir=args.checkpoint_dir,
                filename=f'checkpoint_epoch_{epoch+1}.pth.tar'
            )
        
        # Save class labels with best model
        if is_best:
            labels_file = os.path.join(args.checkpoint_dir, 'model_best_labels.json')
            with open(labels_file, 'w') as f:
                json.dump(train_ds.classes, f, indent=2)
        
        # Check early stopping
        if early_stopping is not None:
            if early_stopping(val_acc):
                print(f"\n⚠ Early stopping triggered after {epoch+1} epochs")
                print(f"Best validation accuracy: {best_val_acc:.2f}%")
                break
    
    # Training complete
    training_time = time.time() - training_start_time
    hours = int(training_time // 3600)
    minutes = int((training_time % 3600) // 60)
    
    print("\n" + "=" * 70)
    print("Training Complete!")
    print("=" * 70)
    print(f"Total training time: {hours}h {minutes}m")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Checkpoints saved to: {args.checkpoint_dir}")
    print("=" * 70)

if __name__ == "__main__":
    main()