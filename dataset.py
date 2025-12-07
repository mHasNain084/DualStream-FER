# dataset.py - FINAL CORRECTED VERSION
import os
import torch
from torch.utils.data import Dataset
import cv2
import random
import numpy as np
from torchvision import transforms
from facenet_pytorch import MTCNN
import json

# Global flag to control MTCNN usage
# Set to True only when using num_workers=0 in DataLoader
USE_MTCNN = False

def init_mtcnn():
    """
    Initialize MTCNN only when safe to do so.
    MTCNN can cause issues with multiprocessing (num_workers > 0).
    """
    global USE_MTCNN
    if USE_MTCNN:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return MTCNN(keep_all=False, device=device)
    return None

def default_image_transforms(image_size=224, augment=True):
    """
    Create standard image transforms for preprocessing.
    
    Args:
        image_size: Target image size (height and width)
        augment: Whether to apply data augmentation
        
    Returns:
        Composed transforms
    """
    if augment:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

def extract_face_simple(img):
    """
    Simple center crop face extraction (no MTCNN).
    This is a fallback when face detection fails or is disabled.
    
    Args:
        img: RGB image as numpy array
        
    Returns:
        Center-cropped square region
    """
    h, w = img.shape[:2]
    s = min(h, w)
    y = (h - s) // 2
    x = (w - s) // 2
    return img[y:y+s, x:x+s, :]

def save_class_mapping(root, classes, class_to_idx, model_type='macro'):
    """
    Save class mapping to JSON file for later use in inference.
    
    Args:
        root: Dataset root directory
        classes: List of class names
        class_to_idx: Dictionary mapping class names to indices
        model_type: 'macro' or 'micro'
    """
    mapping = {
        'classes': classes,
        'class_to_idx': class_to_idx,
        'model_type': model_type
    }
    # Save to parent directory of root
    output_file = os.path.join(os.path.dirname(root), f'{model_type}_classes.json')
    with open(output_file, 'w') as f:
        json.dump(mapping, f, indent=2)
    print(f"Saved class mapping to {output_file}")

class MacroDataset(Dataset):
    """
    Dataset for macro (sustained) facial expressions.
    
    Expected structure:
        root/
        ├── class_name_1/
        │   ├── image1.jpg
        │   ├── image2.jpg
        │   └── ...
        ├── class_name_2/
        │   └── ...
        └── ...
    
    Args:
        root: Path to dataset root directory
        transform: Optional transform to apply to images
        image_size: Target image size
        augment: Whether to apply data augmentation
    """
    def __init__(self, root=None, transform=None, image_size=224, augment=True):
        self.samples = []
        self.mtcnn = init_mtcnn()
        
        if root and os.path.exists(root):
            # Read class names from folder names (sorted for consistency)
            self.classes = sorted([d for d in os.listdir(root) 
                                  if os.path.isdir(os.path.join(root, d))])
            self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
            
            print(f"Macro Classes found in {os.path.basename(root)}: {self.class_to_idx}")
            
            # Save class mapping (only for training set)
            if 'train' in root.lower():
                save_class_mapping(root, self.classes, self.class_to_idx, 'macro')
            
            # Collect all image samples
            for c in self.classes:
                class_dir = os.path.join(root, c)
                for fname in os.listdir(class_dir):
                    if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                        self.samples.append((os.path.join(class_dir, fname), self.class_to_idx[c]))
            
            print(f"Loaded {len(self.samples)} macro samples from {len(self.classes)} classes")
            
            if len(self.samples) == 0:
                print(f"WARNING: No images found in {root}!")
        else:
            print(f"ERROR: Root path '{root}' not found.")
            self.classes = []
            self.class_to_idx = {}
                        
        self.transform = transform or default_image_transforms(image_size, augment)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Get item with robust error handling.
        If an image fails to load, try up to 10 random other images.
        """
        for attempt in range(10):
            path, label = self.samples[idx]
            
            # Try to read the image
            img = cv2.imread(path)
            
            if img is not None:
                # Convert BGR to RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Face detection (only if MTCNN is initialized)
                face = None
                if self.mtcnn is not None:
                    try:
                        face = self.mtcnn.extract(img, None)
                        if face is not None and not isinstance(face, np.ndarray):
                            face = np.array(face)
                    except Exception as e:
                        face = None
                
                # Fallback to center crop if face detection fails
                if face is None:
                    face = extract_face_simple(img)

                # Apply transforms
                img_tensor = self.transform(face)
                return img_tensor, label
            
            # Log warning for first few failures
            if attempt < 3:
                print(f"Warning: MacroDataset failed to load image at: {path}")
            
            # Try a different random sample
            idx = random.randint(0, len(self.samples) - 1)

        # If all 10 attempts fail, raise an error
        raise RuntimeError(
            f"CRITICAL: Failed to load 10 valid images in a row. "
            f"Check your dataset path and image files! Last attempted: {path}"
        )


class MicroClipDataset(Dataset):
    """
    Dataset for micro (fleeting) facial expressions from video clips.
    
    Expected structures:
    
    Structure A (Preferred):
        root/
        ├── class_name_1/
        │   ├── clip_1/
        │   │   ├── frame_001.jpg
        │   │   ├── frame_002.jpg
        │   │   └── ...
        │   ├── clip_2/
        │   └── ...
        └── ...
    
    Structure B (Fallback):
        root/
        ├── class_name_1/
        │   ├── frame_001.jpg
        │   ├── frame_002.jpg
        │   └── ...
        └── ...
    
    Args:
        root: Path to dataset root directory
        T: Number of frames per clip
        transform: Optional transform to apply to frames
        image_size: Target image size
        augment: Whether to apply data augmentation
    """
    def __init__(self, root=None, T=16, transform=None, image_size=224, augment=True):
        self.samples = []
        self.T = T
        self.mtcnn = init_mtcnn()
        
        if root and os.path.exists(root):
            # Identify classes from parent folders
            self.classes = sorted([d for d in os.listdir(root) 
                                  if os.path.isdir(os.path.join(root, d))])
            self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
            
            print(f"Micro Classes found in {os.path.basename(root)}: {self.class_to_idx}")
            
            # Save class mapping (only for training set)
            if 'train' in root.lower():
                save_class_mapping(root, self.classes, self.class_to_idx, 'micro')

            # Iterate through classes
            for class_name in self.classes:
                class_path = os.path.join(root, class_name)
                
                # Check for clip subfolders (Structure A)
                clip_folders = sorted([d for d in os.listdir(class_path) 
                                      if os.path.isdir(os.path.join(class_path, d))])
                
                if len(clip_folders) > 0:
                    # Structure A: Multiple clips as subfolders
                    for clip_name in clip_folders:
                        clip_path = os.path.join(class_path, clip_name)
                        frames = sorted([
                            os.path.join(clip_path, f) for f in os.listdir(clip_path) 
                            if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))
                        ])
                        if len(frames) > 0:
                            self.samples.append((frames, self.class_to_idx[class_name]))
                else:
                    # Structure B: All frames in class folder (treat as one clip)
                    frames = sorted([
                        os.path.join(class_path, f) for f in os.listdir(class_path)
                        if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))
                    ])
                    if len(frames) > 0:
                        self.samples.append((frames, self.class_to_idx[class_name]))
            
            print(f"Loaded {len(self.samples)} micro clips from {len(self.classes)} classes")
            
            if len(self.samples) == 0:
                print(f"CRITICAL WARNING: No valid clips found in {root}!")
        else:
            print(f"ERROR: Root path '{root}' not found.")
            self.classes = []
            self.class_to_idx = {}

        self.transform = transform or default_image_transforms(image_size, augment)

    def __len__(self):
        return len(self.samples)

    def _sample_frames(self, frames):
        """
        Sample T frames from the clip.
        
        Args:
            frames: List of frame paths
            
        Returns:
            List of T frame paths (padded or cropped as needed)
        """
        n = len(frames)
        
        if n == 0:
            # Return dummy frames if no frames available
            return [np.zeros((224, 224, 3), dtype=np.uint8)] * self.T
            
        if n <= self.T:
            # Pad by repeating the last frame
            idxs = list(range(n)) + [n-1] * (self.T - n)
        else:
            # Random contiguous crop of T frames
            start = random.randint(0, n - self.T)
            idxs = list(range(start, start + self.T))
        
        return [frames[i] for i in idxs]

    def __getitem__(self, idx):
        """
        Get item with robust error handling.
        If a clip fails to load, try up to 10 random other clips.
        """
        for attempt in range(10):
            frames_paths, label = self.samples[idx]
            chosen_frames = self._sample_frames(frames_paths)
            
            processed_frames = []
            clip_is_valid = True
            
            # Process each frame in the clip
            for p in chosen_frames:
                # Handle dummy frames (numpy arrays)
                if isinstance(p, np.ndarray):
                    img = p
                else:
                    img = cv2.imread(p)
                
                # If any frame fails to load, invalidate the entire clip
                if img is None:
                    clip_is_valid = False
                    break
                
                # Convert BGR to RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Face detection
                face = None
                if self.mtcnn is not None:
                    try:
                        face = self.mtcnn.extract(img, None)
                        if face is not None and not isinstance(face, np.ndarray):
                            face = np.array(face)
                    except Exception as e:
                        face = None
                
                # Fallback to center crop
                if face is None:
                    face = extract_face_simple(img)
                    
                # Apply transforms
                timg = self.transform(face)
                processed_frames.append(timg)
            
            if clip_is_valid:
                # Success! Stack frames and return
                clip = torch.stack(processed_frames, dim=0)  # (T, C, H, W)
                return clip, label
            
            # Log warning for first few failures
            if attempt < 3:
                ref_path = frames_paths[0] if len(frames_paths) > 0 else "Unknown"
                print(f"Warning: MicroClipDataset failed to load clip at: {ref_path}")
            
            # Try a different random sample
            idx = random.randint(0, len(self.samples) - 1)

        # If all 10 attempts fail, raise an error
        raise RuntimeError(
            f"CRITICAL: Failed to load 10 valid clips in a row. "
            f"Check your dataset path and video frames!"
        )