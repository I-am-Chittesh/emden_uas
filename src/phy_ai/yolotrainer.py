'''
pytorch yolo trainer for the automatic fallback for emden
'''
import os
import time
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

import worldconfig as cfg

try:
    import onnxruntime as ort
except ImportError:
    ort = None


@dataclass
class YOLODetection:
    bbox: Tuple[int, int, int, int]   # x, y, w, h in original BGR frame pixels
    center_uv: Tuple[float, float]
    conf: float
    cls_id: int = 0


class YOLOUASDetector:
    """Fast ONNXRuntime wrapper for custom-trained YOLO26n UAS optical perception."""

    def __init__(
        self,
        model_path: str = cfg.YOLO_ONNX_PATH,
        conf_thresh: float = cfg.YOLO_CONF_THRESH,
        imgsz: int = cfg.YOLO_IMGSZ,
    ):
        self.model_path = model_path
        self.conf_thresh = float(conf_thresh)
        self.imgsz = int(imgsz)
        self.available = False
        self.session = None
        self.input_name = None
        self.last_ms = 0.0

        if ort is None or not os.path.exists(model_path):
            return

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        providers = ort.get_available_providers()
        use_providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in providers
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(model_path, sess_options=sess_opts, providers=use_providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        if len(inp.shape) == 4 and isinstance(inp.shape[2], int):
            self.imgsz = int(inp.shape[2])
        self.available = True

    def _letterbox(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        h, w = img_bgr.shape[:2]
        s = self.imgsz
        r = min(s / h, s / w)
        new_w, new_h = int(round(w * r)), int(round(h * r))
        dw = (s - new_w) * 0.5
        dh = (s - new_h) * 0.5

        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) * (1.0 / 255.0)
        return blob[None, ...], r, (dw, dh)

    def detect(self, frame_bgr: np.ndarray) -> List[YOLODetection]:
        if not self.available or self.session is None:
            return []

        t0 = time.perf_counter()
        orig_h, orig_w = frame_bgr.shape[:2]
        blob, ratio, (dw, dh) = self._letterbox(frame_bgr)
        outputs = self.session.run(None, {self.input_name: blob})
        out = outputs[0]
        self.last_ms = (time.perf_counter() - t0) * 1000.0

        dets: List[YOLODetection] = []

        # Case 1: YOLO26 native NMS-free one-to-one head -> (1, N, 6): [x1, y1, x2, y2, score, cls]
        if out.ndim == 3 and out.shape[-1] == 6:
            rows = out[0]
            mask = rows[:, 4] >= self.conf_thresh
            for row in rows[mask]:
                x1, y1, x2, y2, score, cls_id = row
                x1 = float(np.clip((x1 - dw) / ratio, 0.0, orig_w - 1.0))
                y1 = float(np.clip((y1 - dh) / ratio, 0.0, orig_h - 1.0))
                x2 = float(np.clip((x2 - dw) / ratio, 0.0, orig_w - 1.0))
                y2 = float(np.clip((y2 - dh) / ratio, 0.0, orig_h - 1.0))
                bw = int(round(x2 - x1))
                bh = int(round(y2 - y1))
                if bw < 2 or bh < 2:
                    continue
                dets.append(
                    YOLODetection(
                        bbox=(int(round(x1)), int(round(y1)), bw, bh),
                        center_uv=(0.5 * (x1 + x2), 0.5 * (y1 + y2)),
                        conf=float(score),
                        cls_id=int(round(cls_id)),
                    )
                )
            dets.sort(key=lambda d: d.conf, reverse=True)
            return dets

        # Case 2: Raw dense head fallback -> (1, 4+nc, M)
        if out.ndim == 3:
            preds = out[0].T
            boxes_xywh = preds[:, :4]
            scores = preds[:, 4:].max(axis=1)
            cls_ids = preds[:, 4:].argmax(axis=1)
            keep = scores >= self.conf_thresh
            if not np.any(keep):
                return []

            boxes_xywh = boxes_xywh[keep]
            scores = scores[keep]
            cls_ids = cls_ids[keep]

            xywh_orig = []
            for (cx, cy, bw, bh) in boxes_xywh:
                x1 = float(np.clip(((cx - 0.5 * bw) - dw) / ratio, 0.0, orig_w - 1.0))
                y1 = float(np.clip(((cy - 0.5 * bh) - dh) / ratio, 0.0, orig_h - 1.0))
                x2 = float(np.clip(((cx + 0.5 * bw) - dw) / ratio, 0.0, orig_w - 1.0))
                y2 = float(np.clip(((cy + 0.5 * bh) - dh) / ratio, 0.0, orig_h - 1.0))
                xywh_orig.append([int(round(x1)), int(round(y1)), max(2, int(round(x2 - x1))), max(2, int(round(y2 - y1)))])

            idxs = cv2.dnn.NMSBoxes(xywh_orig, scores.tolist(), self.conf_thresh, 0.45)
            if len(idxs) > 0:
                for i in np.array(idxs).reshape(-1):
                    bx, by, bw, bh = xywh_orig[i]
                    dets.append(
                        YOLODetection(
                            bbox=(bx, by, bw, bh),
                            center_uv=(bx + 0.5 * bw, by + 0.5 * bh),
                            conf=float(scores[i]),
                            cls_id=int(cls_ids[i]),
                        )
                    )
            dets.sort(key=lambda d: d.conf, reverse=True)
        return dets