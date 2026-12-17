"""Privacy helpers: pixelate people before a frame is shown or saved."""
import cv2


def blur_regions(frame, boxes, block=8, pad=0.1):
    """Pixelate each (x1, y1, x2, y2) box in place. Boxes are padded a little and
    clipped to the frame. Pixelation destroys the detail, so it cannot be undone."""
    h, w = frame.shape[:2]
    for x1, y1, x2, y2 in boxes:
        pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
        x1, y1 = max(0, int(x1 - pw)), max(0, int(y1 - ph))
        x2, y2 = min(w, int(x2 + pw)), min(h, int(y2 + ph))
        if x2 <= x1 or y2 <= y1:
            continue
        roi = frame[y1:y2, x1:x2]
        small = cv2.resize(roi, (max(1, (x2 - x1) // block), max(1, (y2 - y1) // block)),
                           interpolation=cv2.INTER_AREA)
        frame[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    return frame
