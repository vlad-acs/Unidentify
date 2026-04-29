import cv2

def expungeFaces(input_path: str, output_path: str):
    capture = cv2.VideoCapture(input_path)

    if not capture.isOpened():
        print("Error: Could not open video file.")
        exit(1)
    
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))

    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    MODEL_PATH = "data/face_detection_yunet_2023mar.onnx"
    detector = cv2.FaceDetectorYN.create(MODEL_PATH, "", (width, height))

    persistance_buffer = []

    while True:
        ret, frame = capture.read()
        if not ret: break

        _, faces = detector.detect(frame)

        persistance_buffer.append(faces)
        if len(persistance_buffer) > 4:
            persistance_buffer.pop(0)

        for faceset in persistance_buffer:
            if faceset is not None:
                for face in faceset:
                    box = list(map(int, face[:4]))
                    cv2.rectangle(frame, box, (0, 0, 0), -1)
        
        out.write(frame)

    capture.release()
    out.release()

if __name__ == "__main__":
    expungeFaces("../output.mp4", "../output.mp4")