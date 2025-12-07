# inference_with_statistics.py - ENHANCED VERSION WITH DETAILED STATISTICS
import cv2
import torch
import numpy as np
from model import MacroModel, MicroModel
from facenet_pytorch import MTCNN
from collections import deque, defaultdict
import argparse
import json
import os
import time
from datetime import timedelta
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Initialize MTCNN
try:
    mtcnn = MTCNN(keep_all=False, device=device, post_process=False)
    print("✓ MTCNN initialized")
except Exception as e:
    print(f"⚠ MTCNN initialization failed: {e}")
    mtcnn = None


class EmotionStatistics:
    """Track emotion statistics over time"""
    
    def __init__(self, fps=30):
        self.fps = fps
        self.macro_stats = defaultdict(lambda: {'frames': 0, 'duration': 0.0, 'sequences': []})
        self.micro_stats = defaultdict(lambda: {'frames': 0, 'duration': 0.0, 'sequences': []})
        self.final_stats = defaultdict(lambda: {'frames': 0, 'duration': 0.0, 'sequences': []})
        
        # Track sequences (continuous appearances)
        self.current_macro = None
        self.current_micro = None
        self.current_final = None
        self.current_macro_start = 0
        self.current_micro_start = 0
        self.current_final_start = 0
        
        self.total_frames = 0
        self.start_time = time.time()
    
    def update(self, frame_num, macro_label, micro_label, final_label):
        """Update statistics for current frame"""
        self.total_frames = frame_num
        
        # Update macro stats
        self.macro_stats[macro_label]['frames'] += 1
        self.macro_stats[macro_label]['duration'] = self.macro_stats[macro_label]['frames'] / self.fps
        
        # Track macro sequences
        if self.current_macro != macro_label:
            if self.current_macro is not None:
                duration = (frame_num - self.current_macro_start) / self.fps
                self.macro_stats[self.current_macro]['sequences'].append({
                    'start_frame': self.current_macro_start,
                    'end_frame': frame_num - 1,
                    'duration': duration
                })
            self.current_macro = macro_label
            self.current_macro_start = frame_num
        
        # Update micro stats (only when available)
        if micro_label:
            self.micro_stats[micro_label]['frames'] += 1
            self.micro_stats[micro_label]['duration'] = self.micro_stats[micro_label]['frames'] / self.fps
            
            # Track micro sequences
            if self.current_micro != micro_label:
                if self.current_micro is not None:
                    duration = (frame_num - self.current_micro_start) / self.fps
                    self.micro_stats[self.current_micro]['sequences'].append({
                        'start_frame': self.current_micro_start,
                        'end_frame': frame_num - 1,
                        'duration': duration
                    })
                self.current_micro = micro_label
                self.current_micro_start = frame_num
        
        # Update final stats
        self.final_stats[final_label]['frames'] += 1
        self.final_stats[final_label]['duration'] = self.final_stats[final_label]['frames'] / self.fps
        
        # Track final sequences
        if self.current_final != final_label:
            if self.current_final is not None:
                duration = (frame_num - self.current_final_start) / self.fps
                self.final_stats[self.current_final]['sequences'].append({
                    'start_frame': self.current_final_start,
                    'end_frame': frame_num - 1,
                    'duration': duration
                })
            self.current_final = final_label
            self.current_final_start = frame_num
    
    def finalize(self):
        """Finalize statistics at end of video"""
        # Close any open sequences
        if self.current_macro is not None:
            duration = (self.total_frames - self.current_macro_start) / self.fps
            self.macro_stats[self.current_macro]['sequences'].append({
                'start_frame': self.current_macro_start,
                'end_frame': self.total_frames,
                'duration': duration
            })
        
        if self.current_micro is not None:
            duration = (self.total_frames - self.current_micro_start) / self.fps
            self.micro_stats[self.current_micro]['sequences'].append({
                'start_frame': self.current_micro_start,
                'end_frame': self.total_frames,
                'duration': duration
            })
        
        if self.current_final is not None:
            duration = (self.total_frames - self.current_final_start) / self.fps
            self.final_stats[self.current_final]['sequences'].append({
                'start_frame': self.current_final_start,
                'end_frame': self.total_frames,
                'duration': duration
            })
    
    def get_total_duration(self):
        """Get total video duration"""
        return self.total_frames / self.fps if self.total_frames > 0 else 0
    
    def print_report(self):
        """Print detailed statistics report"""
        total_duration = self.get_total_duration()
        processing_time = time.time() - self.start_time
        
        print("\n" + "=" * 80)
        print("EMOTION STATISTICS REPORT")
        print("=" * 80)
        
        print(f"\nVideo Information:")
        print(f"  Total Frames: {self.total_frames}")
        print(f"  Total Duration: {timedelta(seconds=int(total_duration))}")
        print(f"  FPS: {self.fps}")
        print(f"  Processing Time: {timedelta(seconds=int(processing_time))}")
        print(f"  Processing FPS: {self.total_frames / processing_time:.2f}")
        
        # Macro Expression Statistics
        print("\n" + "-" * 80)
        print("MACRO EXPRESSION STATISTICS")
        print("-" * 80)
        self._print_emotion_stats(self.macro_stats, total_duration)
        
        # Micro Expression Statistics
        if self.micro_stats:
            print("\n" + "-" * 80)
            print("MICRO EXPRESSION STATISTICS (Fleeting Expressions)")
            print("-" * 80)
            self._print_emotion_stats(self.micro_stats, total_duration)
        
        # Final (Fused) Statistics
        print("\n" + "-" * 80)
        print("FINAL PREDICTION STATISTICS (Macro + Micro Fusion)")
        print("-" * 80)
        self._print_emotion_stats(self.final_stats, total_duration)
        
        # Micro Expression Detailed Analysis
        if self.micro_stats:
            print("\n" + "-" * 80)
            print("MICRO EXPRESSION DETAILED ANALYSIS")
            print("-" * 80)
            self._print_micro_analysis()
        
        print("\n" + "=" * 80)
    
    def _print_emotion_stats(self, stats_dict, total_duration):
        """Print statistics for a specific category"""
        if not stats_dict:
            print("  No data available")
            return
        
        # Sort by duration (descending)
        sorted_emotions = sorted(stats_dict.items(), 
                                key=lambda x: x[1]['duration'], 
                                reverse=True)
        
        print(f"\n{'Emotion':<20} {'Frames':<10} {'Duration':<15} {'Percentage':<12} {'Occurrences':<12}")
        print("-" * 80)
        
        for emotion, data in sorted_emotions:
            frames = data['frames']
            duration = data['duration']
            percentage = (duration / total_duration * 100) if total_duration > 0 else 0
            occurrences = len(data['sequences'])
            
            duration_str = str(timedelta(seconds=int(duration)))
            
            print(f"{emotion:<20} {frames:<10} {duration_str:<15} {percentage:>6.2f}% {occurrences:>10}")
        
        # Print longest sequences
        print(f"\n  Longest Continuous Sequences:")
        all_sequences = []
        for emotion, data in stats_dict.items():
            for seq in data['sequences']:
                all_sequences.append((emotion, seq))
        
        all_sequences.sort(key=lambda x: x[1]['duration'], reverse=True)
        
        for i, (emotion, seq) in enumerate(all_sequences[:5], 1):
            start_time = str(timedelta(seconds=int(seq['start_frame'] / self.fps)))
            end_time = str(timedelta(seconds=int(seq['end_frame'] / self.fps)))
            duration = str(timedelta(seconds=int(seq['duration'])))
            print(f"    {i}. {emotion}: {duration} (frames {seq['start_frame']}-{seq['end_frame']}, {start_time}-{end_time})")
    
    def _print_micro_analysis(self):
        """Print detailed micro expression analysis"""
        print("\n  Micro Expression Characteristics:")
        
        # Average duration
        all_durations = []
        for data in self.micro_stats.values():
            for seq in data['sequences']:
                all_durations.append(seq['duration'])
        
        if all_durations:
            avg_duration = np.mean(all_durations)
            median_duration = np.median(all_durations)
            min_duration = np.min(all_durations)
            max_duration = np.max(all_durations)
            
            print(f"    Total micro expressions detected: {len(all_durations)}")
            print(f"    Average duration: {avg_duration:.3f}s")
            print(f"    Median duration: {median_duration:.3f}s")
            print(f"    Shortest: {min_duration:.3f}s")
            print(f"    Longest: {max_duration:.3f}s")
            
            # Duration distribution
            very_brief = sum(1 for d in all_durations if d < 0.2)
            brief = sum(1 for d in all_durations if 0.2 <= d < 0.5)
            moderate = sum(1 for d in all_durations if 0.5 <= d < 1.0)
            long = sum(1 for d in all_durations if d >= 1.0)
            
            print(f"\n  Duration Distribution:")
            print(f"    Very Brief (<0.2s): {very_brief} ({very_brief/len(all_durations)*100:.1f}%)")
            print(f"    Brief (0.2-0.5s): {brief} ({brief/len(all_durations)*100:.1f}%)")
            print(f"    Moderate (0.5-1.0s): {moderate} ({moderate/len(all_durations)*100:.1f}%)")
            print(f"    Long (≥1.0s): {long} ({long/len(all_durations)*100:.1f}%)")
    
    def save_to_json(self, filename):
        """Save statistics to JSON file"""
        data = {
            'video_info': {
                'total_frames': self.total_frames,
                'total_duration_seconds': self.get_total_duration(),
                'fps': self.fps,
                'processing_time': time.time() - self.start_time
            },
            'macro_expressions': self._stats_to_dict(self.macro_stats),
            'micro_expressions': self._stats_to_dict(self.micro_stats),
            'final_predictions': self._stats_to_dict(self.final_stats)
        }
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"\n✓ Statistics saved to {filename}")
    
    def _stats_to_dict(self, stats_dict):
        """Convert statistics to JSON-serializable dictionary"""
        result = {}
        for emotion, data in stats_dict.items():
            result[emotion] = {
                'frames': data['frames'],
                'duration_seconds': data['duration'],
                'occurrences': len(data['sequences']),
                'sequences': data['sequences']
            }
        return result
    
    def save_to_csv(self, filename):
        """Save statistics to CSV file"""
        import csv
        
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Write macro stats
            writer.writerow(['MACRO EXPRESSIONS'])
            writer.writerow(['Emotion', 'Frames', 'Duration (s)', 'Percentage (%)', 'Occurrences'])
            
            total_duration = self.get_total_duration()
            for emotion, data in sorted(self.macro_stats.items()):
                percentage = (data['duration'] / total_duration * 100) if total_duration > 0 else 0
                writer.writerow([emotion, data['frames'], f"{data['duration']:.2f}", 
                               f"{percentage:.2f}", len(data['sequences'])])
            
            writer.writerow([])
            
            # Write micro stats
            if self.micro_stats:
                writer.writerow(['MICRO EXPRESSIONS'])
                writer.writerow(['Emotion', 'Frames', 'Duration (s)', 'Percentage (%)', 'Occurrences'])
                
                for emotion, data in sorted(self.micro_stats.items()):
                    percentage = (data['duration'] / total_duration * 100) if total_duration > 0 else 0
                    writer.writerow([emotion, data['frames'], f"{data['duration']:.2f}", 
                                   f"{percentage:.2f}", len(data['sequences'])])
        
        print(f"✓ Statistics saved to {filename}")


def preprocess_frame(frame, image_size=224):
    """Preprocess a single frame"""
    import torchvision.transforms as transforms
    from PIL import Image
    
    if isinstance(frame, np.ndarray):
        frame_pil = Image.fromarray(frame)
    else:
        frame_pil = frame
    
    tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return tf(frame_pil).unsqueeze(0)


def preprocess_clip(frames, image_size=224):
    """Preprocess a clip of frames"""
    import torchvision.transforms as transforms
    from PIL import Image
    
    tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    tensors = []
    for frame in frames:
        if isinstance(frame, np.ndarray):
            frame_pil = Image.fromarray(frame)
        else:
            frame_pil = frame
        tensors.append(tf(frame_pil))
    
    clip = torch.stack(tensors, dim=0)
    return clip.unsqueeze(0)


def extract_face(rgb_frame, margin=0.2):
    """Extract face from frame"""
    h, w, _ = rgb_frame.shape
    
    if mtcnn is not None:
        try:
            boxes, probs = mtcnn.detect(rgb_frame)
            
            if boxes is not None and len(boxes) > 0:
                box = boxes[0]
                x1, y1, x2, y2 = map(int, box)
                
                margin_x = int((x2 - x1) * margin)
                margin_y = int((y2 - y1) * margin)
                
                x1 = max(0, x1 - margin_x)
                y1 = max(0, y1 - margin_y)
                x2 = min(w, x2 + margin_x)
                y2 = min(h, y2 + margin_y)
                
                face = rgb_frame[y1:y2, x1:x2, :]
                
                if face.shape[0] > 0 and face.shape[1] > 0:
                    return face
        except Exception:
            pass
    
    # Fallback: center crop
    s = min(h, w)
    y = (h - s) // 2
    x = (w - s) // 2
    return rgb_frame[y:y+s, x:x+s, :]


def load_models(macro_ckpt, micro_ckpt, T=16):
    """Load models"""
    print("\nLoading models...")
    
    macro_checkpoint = torch.load(macro_ckpt, map_location='cpu')
    micro_checkpoint = torch.load(micro_ckpt, map_location='cpu')
    
    macro_state = macro_checkpoint['state_dict']
    micro_state = micro_checkpoint['state_dict']
    
    macro_num_classes = macro_state['head.1.weight'].shape[0]
    micro_num_classes = micro_state['head.1.weight'].shape[0]
    
    print(f"  Macro: {macro_num_classes} classes, {macro_checkpoint.get('best_val_acc', 0):.2f}% acc")
    print(f"  Micro: {micro_num_classes} classes, {micro_checkpoint.get('best_val_acc', 0):.2f}% acc")
    
    macro_labels = load_class_labels(macro_ckpt, macro_num_classes, 'macro')
    micro_labels = load_class_labels(micro_ckpt, micro_num_classes, 'micro')
    
    macro = MacroModel(num_classes=macro_num_classes, cnn_backbone='resnet50',
                      embed_dim=768, transformer_depth=6)
    micro = MicroModel(num_classes=micro_num_classes, cnn_backbone='resnet18',
                      embed_dim=512, transformer_depth=4, T=T)
    
    macro.load_state_dict(macro_state)
    micro.load_state_dict(micro_state)
    
    macro.to(device).eval()
    micro.to(device).eval()
    
    return macro, micro, macro_labels, micro_labels


def load_class_labels(ckpt_path, num_classes, prefix=''):
    """Load class labels"""
    label_file = ckpt_path.replace('.pth.tar', '_labels.json')
    
    if os.path.exists(label_file):
        with open(label_file, 'r') as f:
            return json.load(f)
    else:
        if prefix == 'macro':
            default = ['happy', 'sad', 'angry', 'fear', 'disgust', 'surprise', 'neutral', 'contempt']
        else:
            default = ['micro_happy', 'micro_sad', 'micro_angry', 'micro_fear', 
                      'micro_disgust', 'micro_other', 'micro_surprise', 'micro_contempt']
        return default[:num_classes]


def main():
    parser = argparse.ArgumentParser(description='Facial Expression Recognition with Statistics')
    parser.add_argument('--macro_ckpt', required=True)
    parser.add_argument('--micro_ckpt', required=True)
    parser.add_argument('--video', default='0')
    parser.add_argument('--T', type=int, default=16)
    parser.add_argument('--fusion_thresh', type=float, default=0.7)
    parser.add_argument('--show_all', action='store_true')
    parser.add_argument('--save_stats', type=str, default='emotion_stats',
                       help='Prefix for statistics files (will create .json and .csv)')
    parser.add_argument('--no_display', action='store_true',
                       help='Run without video display (faster processing)')
    args = parser.parse_args()

    # Load models
    macro, micro, macro_labels, micro_labels = load_models(
        args.macro_ckpt, args.micro_ckpt, T=args.T
    )
    
    # Open video
    video_source = 0 if args.video == '0' else args.video
    cap = cv2.VideoCapture(video_source)
    
    if not cap.isOpened():
        print(f"Error: Could not open video source: {video_source}")
        return
    
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"\nVideo: {width}x{height} @ {fps} FPS")
    print(f"\n{'='*70}")
    print("Starting inference... Press 'q' to quit")
    print(f"{'='*70}\n")
    
    # Initialize statistics tracker
    stats = EmotionStatistics(fps=fps)
    frame_buffer = deque(maxlen=args.T)
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_rgb = extract_face(rgb)
        
        if face_rgb.shape[0] == 0 or face_rgb.shape[1] == 0:
            if not args.no_display:
                cv2.putText(frame, "No face detected", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                cv2.imshow('Emotion Recognition', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            continue
        
        # Macro prediction
        macro_input = preprocess_frame(face_rgb).to(device)
        with torch.no_grad():
            macro_logits = macro(macro_input)
            macro_probs = torch.softmax(macro_logits, dim=1)
            macro_conf, macro_pred = torch.max(macro_probs, dim=1)
            macro_label = macro_labels[macro_pred.item()]
            macro_conf = macro_conf.item()

        # Buffer for micro
        frame_buffer.append(face_rgb)

        # Micro prediction
        micro_label = None
        micro_confidence = 0.0
        
        if len(frame_buffer) == args.T:
            clip = list(frame_buffer)
            micro_input = preprocess_clip(clip).to(device)
            
            with torch.no_grad():
                micro_logits = micro(micro_input)
                micro_probs = torch.softmax(micro_logits, dim=1)
                micro_conf, micro_pred = torch.max(micro_probs, dim=1)
                micro_confidence = micro_conf.item()
                micro_label = micro_labels[micro_pred.item()]

            # Fusion
            if micro_confidence >= args.fusion_thresh:
                final_label = micro_label
                final_conf = micro_confidence
            else:
                final_label = macro_label
                final_conf = macro_conf
        else:
            final_label = macro_label
            final_conf = macro_conf
        
        # Update statistics
        stats.update(frame_count, macro_label, micro_label, final_label)
        
        # Display
        if not args.no_display:
            y_offset = 30
            cv2.putText(frame, f"Emotion: {final_label} ({final_conf:.2f})", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            
            if args.show_all:
                y_offset += 40
                cv2.putText(frame, f"Macro: {macro_label} ({macro_conf:.2f})", 
                           (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                
                if micro_label:
                    y_offset += 35
                    cv2.putText(frame, f"Micro: {micro_label} ({micro_confidence:.2f})", 
                               (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            cv2.putText(frame, f"Frame: {frame_count}", 
                       (width - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.imshow('Emotion Recognition', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    # Cleanup
    cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()
    
    # Finalize and print statistics
    stats.finalize()
    stats.print_report()
    
    # Save statistics
    stats.save_to_json(f"{args.save_stats}.json")
    stats.save_to_csv(f"{args.save_stats}.csv")
    
    print(f"\n✓ Processing complete!")

if __name__ == "__main__":
    main()