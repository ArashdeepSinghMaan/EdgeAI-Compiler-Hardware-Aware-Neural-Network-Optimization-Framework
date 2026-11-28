#!/usr/bin/env python3
"""Export a YOLO model to ONNX (requires `pip install -e .[yolo]`)."""
import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="yolov8n.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args()

    from ultralytics import YOLO

    YOLO(args.weights).export(format="onnx", imgsz=args.imgsz, opset=args.opset, simplify=True)


if __name__ == "__main__":
    main()
