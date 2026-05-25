import os

os.system(
    "python ./yolov5/train.py "
    "--img 640 "
    "--batch 16 "
    "--epochs 50 "
    "--data ./processed_dataset/dataset.yaml "
    "--weights yolov5s.pt"
)