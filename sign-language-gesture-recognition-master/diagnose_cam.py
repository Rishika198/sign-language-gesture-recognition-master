import cv2
import time

print("Testing OpenCV camera capture modes:")

# Test Media Foundation (MSMF) with specific FourCC or indices
print("\n--- Testing MSMF backend ---")
for idx in range(2):
    cap = cv2.VideoCapture(idx, cv2.CAP_MSMF)
    if cap.isOpened():
        print(f"MSMF Index {idx} is opened!")
        t0 = time.time()
        count = 0
        for _ in range(15):
            ret, frame = cap.read()
            if ret:
                count += 1
            else:
                break
        elapsed = time.time() - t0
        print(f"MSMF Index {idx}: Read {count} frames in {elapsed:.2f}s ({count/max(elapsed, 0.001):.1f} FPS)")
        cap.release()
    else:
        print(f"MSMF Index {idx} could not be opened.")

# Test DSHOW with different fourcc
print("\n--- Testing DSHOW backend formats ---")
for fourcc_str in ['YUY2', 'MJPG', 'NV12', 'RGB3']:
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
    cap.set(cv2.CAP_PROP_FOURCC, fourcc)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Read 10 frames
    t0 = time.time()
    count = 0
    for _ in range(10):
        ret, frame = cap.read()
        if ret:
            count += 1
        else:
            break
    elapsed = time.time() - t0
    actual_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_bytes = "".join([chr((actual_fourcc >> 8 * i) & 0xFF) for i in range(4)])
    print(f"Format {fourcc_str} (actual: {fourcc_bytes}) -> {count} frames in {elapsed:.2f}s ({count/max(elapsed, 0.001):.1f} FPS)")
    cap.release()
