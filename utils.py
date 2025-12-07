# utils.py - FINAL CORRECTED VERSION
import torch
import os
import math
import shutil

def save_checkpoint(state, is_best, checkpoint_dir, filename='checkpoint.pth.tar'):
    """
    Save training checkpoint to disk.
    
    Args:
        state: Dictionary containing model state, optimizer state, epoch, etc.
        is_best: Boolean indicating if this is the best model so far
        checkpoint_dir: Directory where checkpoints will be saved
        filename: Name of the checkpoint file
        
    Example:
        save_checkpoint({
            'epoch': 10,
            'state_dict': model.state_dict(),
            'best_val_acc': 85.5,
            'optimizer': optimizer.state_dict(),
            'num_classes': 7
        }, is_best=True, checkpoint_dir='checkpoints/macro')
    """
    # Create directory if it doesn't exist
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Save regular checkpoint
    checkpoint_path = os.path.join(checkpoint_dir, filename)
    torch.save(state, checkpoint_path)
    
    # If this is the best model, also save as model_best.pth.tar
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'model_best.pth.tar')
        shutil.copyfile(checkpoint_path, best_path)
        print(f"✓ Saved best model to {best_path}")

def load_checkpoint(checkpoint_path, model, optimizer=None, device='cpu'):
    """
    Load a checkpoint from disk.
    
    Args:
        checkpoint_path: Path to the checkpoint file
        model: PyTorch model to load weights into
        optimizer: Optional PyTorch optimizer to load state into
        device: Device to map the checkpoint to ('cpu' or 'cuda')
        
    Returns:
        Tuple of (start_epoch, best_val_acc)
        
    Example:
        start_epoch, best_acc = load_checkpoint(
            'checkpoints/macro/model_best.pth.tar',
            model, optimizer, device='cuda'
        )
    """
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"No checkpoint found at '{checkpoint_path}'")
    
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Load model state
    model.load_state_dict(checkpoint['state_dict'])
    
    # Extract metadata
    start_epoch = checkpoint.get('epoch', 0)
    best_val_acc = checkpoint.get('best_val_acc', 0.0)
    
    # Load optimizer state if provided
    if optimizer is not None and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
    
    print(f"✓ Loaded checkpoint: Epoch {start_epoch}, Best Val Acc: {best_val_acc:.2f}%")
    
    return start_epoch, best_val_acc

def accuracy(output, target, topk=(1,)):
    """
    Compute the accuracy over the k top predictions for the specified values of k.
    
    Args:
        output: Model predictions (B, num_classes) - logits or probabilities
        target: Ground truth labels (B,)
        topk: Tuple of k values to compute top-k accuracy
        
    Returns:
        List of accuracy values for each k in topk
        
    Example:
        # Top-1 accuracy
        acc1 = accuracy(outputs, labels, topk=(1,))[0]
        
        # Top-1 and Top-5 accuracy
        acc1, acc5 = accuracy(outputs, labels, topk=(1, 5))
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        
        # Get top-k predictions
        _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()  # Transpose to (maxk, B)
        
        # Check if predictions match targets
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        
        # Calculate accuracy for each k
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        
        return res

def adjust_learning_rate(optimizer, epoch, initial_lr, lr_decay_epoch=30, decay_factor=0.1):
    """
    Adjust learning rate using step decay schedule.
    
    Args:
        optimizer: PyTorch optimizer
        epoch: Current epoch number (0-indexed)
        initial_lr: Initial learning rate
        lr_decay_epoch: Number of epochs between each decay
        decay_factor: Factor to multiply learning rate by at each decay
        
    Returns:
        Current learning rate
        
    Example:
        # Decay by 0.1 every 30 epochs
        current_lr = adjust_learning_rate(optimizer, epoch=45, initial_lr=1e-4, lr_decay_epoch=30)
        # After epoch 30: lr = 1e-5
        # After epoch 60: lr = 1e-6
    """
    lr = initial_lr * (decay_factor ** (epoch // lr_decay_epoch))
    
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    
    return lr

def cosine_learning_rate(optimizer, epoch, initial_lr, total_epochs, min_lr=1e-6):
    """
    Adjust learning rate using cosine annealing schedule.
    
    Args:
        optimizer: PyTorch optimizer
        epoch: Current epoch number (0-indexed)
        initial_lr: Initial learning rate
        total_epochs: Total number of training epochs
        min_lr: Minimum learning rate (floor)
        
    Returns:
        Current learning rate
        
    Example:
        # Smoothly decay from 1e-4 to 1e-6 over 100 epochs
        current_lr = cosine_learning_rate(
            optimizer, epoch=50, 
            initial_lr=1e-4, total_epochs=100, min_lr=1e-6
        )
    """
    lr = min_lr + (initial_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * epoch / total_epochs))
    
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    
    return lr

def warmup_learning_rate(optimizer, epoch, warmup_epochs, initial_lr, target_lr):
    """
    Linearly warm up learning rate over specified epochs.
    
    Args:
        optimizer: PyTorch optimizer
        epoch: Current epoch number (0-indexed)
        warmup_epochs: Number of epochs for warmup
        initial_lr: Starting learning rate (usually very small)
        target_lr: Target learning rate after warmup
        
    Returns:
        Current learning rate
        
    Example:
        # Warm up from 1e-6 to 1e-4 over first 5 epochs
        if epoch < 5:
            lr = warmup_learning_rate(optimizer, epoch, 5, 1e-6, 1e-4)
    """
    if epoch >= warmup_epochs:
        lr = target_lr
    else:
        lr = initial_lr + (target_lr - initial_lr) * (epoch / warmup_epochs)
    
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    
    return lr

def count_parameters(model, trainable_only=True):
    """
    Count the number of parameters in a model.
    
    Args:
        model: PyTorch model
        trainable_only: If True, count only trainable parameters
        
    Returns:
        Number of parameters
        
    Example:
        total_params = count_parameters(model, trainable_only=False)
        trainable_params = count_parameters(model, trainable_only=True)
        print(f"Total: {total_params:,}, Trainable: {trainable_params:,}")
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    else:
        return sum(p.numel() for p in model.parameters())

def get_parameter_groups(model, weight_decay=1e-4, no_decay_bias=True):
    """
    Create parameter groups with different weight decay settings.
    Typically, bias terms and normalization layers should not have weight decay.
    
    Args:
        model: PyTorch model
        weight_decay: Weight decay value for parameters that should have it
        no_decay_bias: If True, exclude bias and normalization parameters from decay
        
    Returns:
        List of parameter groups for optimizer
        
    Example:
        param_groups = get_parameter_groups(model, weight_decay=1e-4)
        optimizer = torch.optim.AdamW(param_groups, lr=1e-4)
    """
    if not no_decay_bias:
        return [{'params': model.parameters(), 'weight_decay': weight_decay}]
    
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        # No weight decay for bias and normalization layers
        if 'bias' in name or 'norm' in name or 'bn' in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    
    return [
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': no_decay_params, 'weight_decay': 0.0}
    ]

class AverageMeter:
    """
    Computes and stores the average and current value.
    Useful for tracking metrics during training.
    
    Example:
        loss_meter = AverageMeter('Loss')
        acc_meter = AverageMeter('Acc')
        
        for data, target in loader:
            loss = ...
            acc = ...
            loss_meter.update(loss.item(), data.size(0))
            acc_meter.update(acc.item(), data.size(0))
        
        print(f"Avg Loss: {loss_meter.avg:.4f}, Avg Acc: {acc_meter.avg:.2f}%")
    """
    def __init__(self, name='Metric'):
        self.name = name
        self.reset()
    
    def reset(self):
        """Reset all statistics"""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        """
        Update statistics with new value
        
        Args:
            val: New value to add
            n: Number of samples this value represents (for weighted average)
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count != 0 else 0
    
    def __str__(self):
        return f"{self.name}: {self.avg:.4f} (current: {self.val:.4f})"

class EarlyStopping:
    """
    Early stopping to stop training when validation metric stops improving.
    
    Example:
        early_stopping = EarlyStopping(patience=10, mode='max')
        
        for epoch in range(epochs):
            val_acc = validate(...)
            
            if early_stopping(val_acc):
                print("Early stopping triggered!")
                break
    """
    def __init__(self, patience=10, mode='max', min_delta=0.0):
        """
        Args:
            patience: Number of epochs to wait before stopping
            mode: 'max' if higher is better, 'min' if lower is better
            min_delta: Minimum change to qualify as an improvement
        """
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score):
        """
        Check if training should stop
        
        Args:
            score: Current validation metric
            
        Returns:
            True if should stop, False otherwise
        """
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
            return False

def freeze_model(model, freeze=True):
    """
    Freeze or unfreeze all parameters in a model.
    
    Args:
        model: PyTorch model
        freeze: If True, freeze parameters; if False, unfreeze them
        
    Example:
        # Freeze backbone for fine-tuning
        freeze_model(model.backbone, freeze=True)
    """
    for param in model.parameters():
        param.requires_grad = not freeze

def freeze_until(model, layer_name):
    """
    Freeze all layers up to (but not including) the specified layer.
    
    Args:
        model: PyTorch model
        layer_name: Name of the layer to start unfreezing from
        
    Example:
        # Freeze all layers before 'layer4'
        freeze_until(model, 'layer4')
    """
    freeze = True
    for name, param in model.named_parameters():
        if layer_name in name:
            freeze = False
        param.requires_grad = not freeze

def print_model_summary(model, input_size=None):
    """
    Print a summary of the model architecture.
    
    Args:
        model: PyTorch model
        input_size: Optional tuple of input dimensions (B, C, H, W) or (B, T, C, H, W)
    """
    print("=" * 70)
    print("Model Architecture Summary")
    print("=" * 70)
    
    total_params = count_parameters(model, trainable_only=False)
    trainable_params = count_parameters(model, trainable_only=True)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {total_params - trainable_params:,}")
    print("=" * 70)
    
    if input_size:
        print(f"Input size: {input_size}")
        print("=" * 70)