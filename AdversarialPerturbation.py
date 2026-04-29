import cv2
import numpy as np
import torch
import onnx
from onnx.shape_inference import infer_shapes
from onnx2torch import convert

def generate_noise(frame_tensor, model, epsilon=0.03):
    frame_tensor.requires_grad = True
    output = model(frame_tensor)
    
    confidence_score = output[3].sum() + output[4].sum() + output[5].sum()
    
    model.zero_grad()
    confidence_score.backward()
    
    noise = -epsilon * frame_tensor.grad.data.sign()
    
    return noise

def adversarialPerturbation(input_path: str, output_path: str):
    MODEL_PATH = "data/face_detection_yunet_2023mar.onnx"
    raw_model = onnx.load(MODEL_PATH)
    inferred_model = infer_shapes(raw_model)
    model = convert(inferred_model)
    model.eval()

    capture = cv2.VideoCapture(input_path)
    if not capture.isOpened():
        print("Error: Could not open video file.")
        exit(1)
    
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))

    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    while True:
        ret, frame = capture.read()
        if not ret: break

        resized_frame = cv2.resize(frame, (255, 255), interpolation=cv2.INTER_AREA)
        frame_tensor = torch.from_numpy(resized_frame).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        
        noise = generate_noise(frame_tensor, model)
        noise = noise.squeeze().permute(1, 2, 0).detach().numpy()
        noise = cv2.resize(noise, (width, height), interpolation=cv2.INTER_LINEAR)

        frame_tensor = frame.astype(np.float32) + noise * 255
        frame = np.clip(frame_tensor, 0, 255).astype(np.uint8)

        out.write(frame)

    capture.release()
    out.release()

if __name__ == "__main__":
    adversarialPerturbation("../input.mp4", "../output.mp4")