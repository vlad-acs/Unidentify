import cv2
import numpy as np
import onnxruntime as ort
import insightface
from insightface.app import FaceAnalysis

def generateSubstitute(detector):
    GENERATOR_MODEL_PATH = "data/stylegan2.onnx"
    session = ort.InferenceSession(GENERATOR_MODEL_PATH)
    input_name = session.get_inputs()[0].name

    latent_vector = np.random.randn(1, 512).astype(np.float32)
    outputs = session.run(None, {input_name: latent_vector})
    out_tensor = outputs[0][0]
    
    face_img = (out_tensor.transpose(1, 2, 0) + 1) * 127.5
    face_img = np.clip(face_img, 0, 255).astype(np.uint8)
    
    faces = detector.get(face_img)
    return faces[0] if faces else None

def deepfakeAnonymization(input_path: str, output_path: str):
    capture = cv2.VideoCapture(input_path)

    if not capture.isOpened():
        print("Error: Could not open video file.")
        exit(1)
    
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))

    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    detector = FaceAnalysis(name='buffalo_l')
    detector.prepare(ctx_id=0, det_size=(640, 640))

    substitute = None
    while not substitute:
        substitute = generateSubstitute(detector)

    SWAPPER_MODEL_PATH = "data/inswapper_128.onnx"
    swapper = insightface.model_zoo.get_model(SWAPPER_MODEL_PATH, download=False)

    while True:
        ret, frame = capture.read()
        if not ret: break

        faces = detector.get(frame)
        
        for face in faces:
            frame = swapper.get(frame, face, substitute, paste_back=True)

        out.write(frame)

if __name__ == "__main__":
    deepfakeAnonymization("../input.mp4", "../output.mp4")