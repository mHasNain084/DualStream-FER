Dual-Stream Spatiotemporal Transformer Network for FERThis repository contains the official implementation of the paper: "Dual-Stream Spatiotemporal Transformer Network for Comprehensive Facial Micro- and Macro-Expression Recognition" by Mohammad Hasnain and Mohid Arshad (SEECS, NUST).📄 AbstractFacial Expression Recognition (FER) systems often struggle to handle the dichotomy between sustained Macro-expressions (0.5s - 4s) and fleeting Micro-expressions (<0.5s).This project introduces a Dual-Stream Spatiotemporal Transformer architecture that bridges this gap:Macro-Stream: Uses ResNet50 + Vision Transformer (ViT) to capture global semantic features from static frames.Micro-Stream: Uses ResNet18 + Temporal Transformer to capture subtle inter-frame dynamics over a sliding window ($T=16$).Statistical Fusion: An inference-time engine that fuses streams using confidence-based logic to track emotion duration, frequency, and intensity.Getty Images> Note: Please upload an architecture diagram from your paper here as architecture.png.🛠️ Architecture OverviewComponentBackboneHead / EncoderInput ShapeFunctionMacro StreamResNet506-Layer ViT Encoder$(B, 3, 224, 224)$Classifies static, high-intensity emotions.Micro StreamResNet184-Layer Temporal Transformer$(B, 16, 3, 224, 224)$Detects rapid, low-intensity changes.Fusion ModuleN/ALogic Gate ($\tau=0.7$)Softmax OutputsPrioritizes Micro-stream if confidence > 0.7.📦 InstallationPrerequisitesLinux or WindowsPython 3.8+NVIDIA GPU + CUDA 11.xSetupClone the repo and install dependencies:Bashgit clone https://github.com/your-username/dual-stream-fer.git
cd dual-stream-fer

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install requirements
pip install -r requirements.txt
requirements.txt:Plaintexttorch>=1.10.0
torchvision>=0.11.0
timm>=0.4.12
opencv-python
facenet-pytorch
numpy
pandas
scikit-learn
📂 Dataset PreparationWe utilize RAF-DB (Macro), CK+ (Macro/Posed), and SAMM (Micro).Download the datasets from their respective sources.Organize them into the data/ directory structure below:data/
├── raf-db/
│   ├── train/
│   │   ├── happy/
│   │   └── sad/
│   └── test/
├── samm/
│   ├── videos/
│   └── annotations.csv
└── ck+/
Note: The system uses MTCNN for automatic face alignment and cropping during the data loading phase.🚀 Usage1. TrainingYou can train the streams individually or jointly.Train Macro Stream:Bashpython train_macro.py --backbone resnet50 --batch_size 32 --epochs 50 --lr 1e-4
Train Micro Stream:Bashpython train_micro.py --backbone resnet18 --seq_len 16 --batch_size 8 --epochs 30 --lr 5e-5
2. Inference (Demo)Run the full dual-stream pipeline on a video file. This will generate the "Emotion Statistics" report.Bashpython inference.py --video_path ./assets/test_video.mp4 --output_path ./results/ --threshold 0.7
Output:The script produces a CSV log of emotion statistics:Code snippetTimestamp_Start, Timestamp_End, Emotion, Type, Confidence
00:01.50, 00:03.20, Happy, Macro, 0.92
00:04.10, 00:04.45, Surprise, Micro, 0.78
📊 ResultsDatasetStreamAccuracyRAF-DBMacro (ResNet50+ViT)xx.xx%SAMMMicro (ResNet18+Trans)xx.xx%CombinedDual-Streamxx.xx%Note: See the paper for detailed confusion matrices and ablation studies regarding identity bias.📜 CitationIf you use this code or architecture in your research, please cite our paper:Code snippet@inproceedings{hasnain2024dualstream,
  title={Dual-Stream Spatiotemporal Transformer Network for Comprehensive Facial Micro- and Macro-Expression Recognition},
  author={Hasnain, Mohammad and Arshad, Mohid},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
  year={2024},
  organization={National University of Sciences and Technology (NUST)}
}
👥 AuthorsMohammad Hasnain - mhasnain.bsds23seecs@seecs.edu.pk Mohid Arshad - marshad.bsds23seecs@seecs.edu.pkSchool of Electrical Engineering and Computer Sciences (SEECS) National University of Sciences and Technology (NUST), Islamabad, Pakistan.📄 LicenseThis project is licensed under the MIT License - see the LICENSE file for details.
