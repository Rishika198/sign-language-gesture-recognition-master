import numpy as np
import cv2

boundaries = [
    ([0, 120, 0], [140, 255, 100]),
    ([25, 0, 75], [180, 38, 255])
]


def handsegment(frame, mode='glove'):
    """
    Isolate hands in frame.
    Modes:
      'glove': LSA64 color glove boundary isolation (green + orange/red gloves)
      'skin': Natural skin color isolation in HSV space (for webcam without gloves)
    """
    if mode == 'skin':
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array([0, 30, 60], dtype="uint8")
        upper = np.array([25, 200, 255], dtype="uint8")
        mask = cv2.inRange(hsv, lower, upper)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.dilate(mask, kernel, iterations=2)
        output = cv2.bitwise_and(frame, frame, mask=mask)
        return output
    else:
        lower, upper = boundaries[0]
        lower = np.array(lower, dtype="uint8")
        upper = np.array(upper, dtype="uint8")
        mask1 = cv2.inRange(frame, lower, upper)

        lower, upper = boundaries[1]
        lower = np.array(lower, dtype="uint8")
        upper = np.array(upper, dtype="uint8")
        mask2 = cv2.inRange(frame, lower, upper)

        mask = cv2.bitwise_or(mask1, mask2)
        output = cv2.bitwise_and(frame, frame, mask=mask)
        return output


if __name__ == '__main__':
    frame = cv2.imread("test.jpeg")
    if frame is not None:
        handsegment(frame)
