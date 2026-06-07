"""Two-stage probe tip localization: RF-DETR bounding box → EfficientNet-B0 heatmap tip."""

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _preprocess(image_bgr: np.ndarray, w: int, h: int) -> np.ndarray:
    """Resize, BGR→RGB, ImageNet-normalize. Returns (1, 3, h, w) float32."""
    resized = cv2.resize(image_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(norm.transpose(2, 0, 1)[np.newaxis])


def _heatmap_to_coords(heatmap: np.ndarray) -> tuple[float, float]:
    """DarkPose sub-pixel decoding. heatmap: (1, 1, H, W). Returns (x, y) in heatmap space."""
    t = torch.from_numpy(heatmap).float()  # (1, 1, H, W)
    B, K, H, W = t.shape

    flat = t.reshape(B, K, -1)
    idx = flat.argmax(dim=-1)
    peak_y = (idx // W).float()
    peak_x = (idx % W).float()

    if H <= 2 or W <= 2:
        return float(peak_x[0, 0]), float(peak_y[0, 0])

    # Smooth → log-space → Hessian Newton step
    kernel = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=t.dtype).reshape(1, 1, 3, 3) / 16.0
    log_hm = F.conv2d(t.reshape(1, 1, H, W), kernel, padding=1).clamp(min=1e-10).log().reshape(H, W)

    xi, yi = int(peak_x[0, 0]), int(peak_y[0, 0])
    if 0 < xi < W - 1 and 0 < yi < H - 1:
        dx = 0.5 * (log_hm[yi, xi + 1] - log_hm[yi, xi - 1])
        dy = 0.5 * (log_hm[yi + 1, xi] - log_hm[yi - 1, xi])
        dxx = log_hm[yi, xi + 1] - 2 * log_hm[yi, xi] + log_hm[yi, xi - 1]
        dyy = log_hm[yi + 1, xi] - 2 * log_hm[yi, xi] + log_hm[yi - 1, xi]
        dxy = 0.25 * (log_hm[yi + 1, xi + 1] - log_hm[yi + 1, xi - 1] - log_hm[yi - 1, xi + 1] + log_hm[yi - 1, xi - 1])
        det = dxx * dyy - dxy * dxy
        if det.abs() > 1e-6:
            peak_x[0, 0] += (-(dyy * dx - dxy * dy) / det).clamp(-0.5, 0.5)
            peak_y[0, 0] += (-(dxx * dy - dxy * dx) / det).clamp(-0.5, 0.5)

    return float(peak_x[0, 0]), float(peak_y[0, 0])


class ProbeTracker:
    """RF-DETR detector + EfficientNet-B0 heatmap keypoint in a single class.

    TRT engines are used in production. If engine_path is None, falls back to
    ONNX via onnxruntime (dev mode). Both models support this fallback.

    Args:
        det_engine_path:  Path to RF-DETR TRT engine, or None for ONNX fallback.
        det_onnx_path:    Path to RF-DETR ONNX model.
        kp_engine_path:   Path to EfficientNet TRT engine, or None for ONNX fallback.
        kp_onnx_path:     Path to EfficientNet ONNX model.
        crop_padding:     Fractional padding applied to the detected box.
    """

    def __init__(
        self,
        det_engine_path: str | None,
        det_onnx_path: str | None,
        kp_engine_path: str | None,
        kp_onnx_path: str | None,
        crop_padding: float,
    ) -> None:
        self._crop_padding = crop_padding

        if det_engine_path is not None and not Path(det_engine_path).is_file():
            print(f"[ProbeTracker] detector engine not found: '{det_engine_path}', falling back to ONNX")
            det_engine_path = None
        if kp_engine_path is not None and not Path(kp_engine_path).is_file():
            print(f"[ProbeTracker] keypoint engine not found: '{kp_engine_path}', falling back to ONNX")
            kp_engine_path = None

        # --- detector ---
        if det_engine_path is not None:
            import tensorrt as trt

            self._det_trt = self._load_trt_engine(det_engine_path, trt)
            self._det_ort = None
            inp = next(iter(self._det_trt[1].values()))
            self._det_input_size = (inp.shape[3], inp.shape[2])  # (W, H)
        else:
            import onnxruntime as ort

            self._det_ort = ort.InferenceSession(
                det_onnx_path,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            self._det_trt = None
            s = self._det_ort.get_inputs()[0].shape
            self._det_input_size = (s[3], s[2])  # (W, H)

        # --- keypoint ---
        if kp_engine_path is not None:
            import tensorrt as trt

            self._kp_trt = self._load_trt_engine(kp_engine_path, trt)
            self._kp_ort = None
            inp = next(iter(self._kp_trt[1].values()))
            self._kp_input_w, self._kp_input_h = inp.shape[3], inp.shape[2]
            out = next(iter(self._kp_trt[2].values()))
            self._kp_heatmap_w, self._kp_heatmap_h = out.shape[3], out.shape[2]
        else:
            import onnxruntime as ort

            self._kp_ort = ort.InferenceSession(
                kp_onnx_path,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            self._kp_trt = None
            s_in = self._kp_ort.get_inputs()[0].shape
            self._kp_input_w, self._kp_input_h = s_in[3], s_in[2]
            s_out = self._kp_ort.get_outputs()[0].shape
            self._kp_heatmap_w, self._kp_heatmap_h = s_out[3], s_out[2]

    # ------------------------------------------------------------------ #

    @staticmethod
    def _load_trt_engine(path: str, trt):
        """Deserialize a TRT engine and return (context, input_tensors, output_tensors, stream)."""
        _trt_to_torch = {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
            trt.DataType.INT8: torch.int8,
            trt.DataType.INT32: torch.int32,
            trt.DataType.BOOL: torch.bool,
        }
        logger = trt.Logger(trt.Logger.WARNING)
        with open(path, "rb") as f, trt.Runtime(logger) as runtime:
            engine = runtime.deserialize_cuda_engine(f.read())
        context = engine.create_execution_context()
        input_tensors, output_tensors = {}, {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            shape = tuple(engine.get_tensor_shape(name))
            dtype = _trt_to_torch.get(engine.get_tensor_dtype(name), torch.float32)
            buf = torch.empty(shape, dtype=dtype, device="cuda")
            context.set_tensor_address(name, buf.data_ptr())
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                input_tensors[name] = buf
            else:
                output_tensors[name] = buf
        stream = torch.cuda.Stream()
        return context, input_tensors, output_tensors, stream

    def _run_trt(self, trt_handle, inp: np.ndarray) -> list[np.ndarray]:
        """Copy input → GPU, execute, copy outputs → CPU."""
        context, input_tensors, output_tensors, stream = trt_handle
        inp_tensor = next(iter(input_tensors.values()))
        inp_tensor.copy_(torch.from_numpy(inp))
        with torch.cuda.stream(stream):
            context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return [t.cpu().numpy().copy() for t in output_tensors.values()]

    # ------------------------------------------------------------------ #

    def _detect(self, frame_bgr: np.ndarray, threshold: float) -> tuple[list, list]:
        """Run RF-DETR. Returns (boxes_px, scores) where boxes are [x1,y1,x2,y2]."""
        H, W = frame_bgr.shape[:2]
        inp = _preprocess(frame_bgr, *self._det_input_size)

        if self._det_trt is not None:
            boxes_raw, scores_raw = self._run_trt(self._det_trt, inp)
        else:
            out = self._det_ort.run(None, {self._det_ort.get_inputs()[0].name: inp})
            boxes_raw, scores_raw = out[0], out[1]

        # Normalize batch/class dims from either backend
        if boxes_raw.ndim == 3:
            boxes_raw = boxes_raw[0]
        if scores_raw.ndim == 3:
            scores_raw = scores_raw[0].max(axis=-1)
        elif scores_raw.ndim == 2:
            scores_raw = scores_raw.max(axis=-1)

        scores_raw = 1.0 / (1.0 + np.exp(-scores_raw))  # sigmoid: logits → probs
        mask = scores_raw >= threshold
        # boxes are (cx, cy, w, h) normalized → convert to (x1, y1, x2, y2) pixels
        xyxy = np.stack(
            [
                boxes_raw[:, 0] - boxes_raw[:, 2] / 2,
                boxes_raw[:, 1] - boxes_raw[:, 3] / 2,
                boxes_raw[:, 0] + boxes_raw[:, 2] / 2,
                boxes_raw[:, 1] + boxes_raw[:, 3] / 2,
            ],
            axis=-1,
        )
        scale = np.array([W, H, W, H], dtype=np.float32)
        boxes = (xyxy[mask] * scale).tolist()
        scores = scores_raw[mask].tolist()
        return boxes, scores

    def _localize(self, crop_bgr: np.ndarray) -> tuple[float, float]:
        """Run EfficientNet heatmap + DarkPose. Returns (x, y) in heatmap space."""
        inp = _preprocess(crop_bgr, self._kp_input_w, self._kp_input_h)
        if self._kp_trt is not None:
            (heatmap,) = self._run_trt(self._kp_trt, inp)
        else:
            heatmap = self._kp_ort.run(None, {self._kp_ort.get_inputs()[0].name: inp})[0]
        return _heatmap_to_coords(heatmap)

    # ------------------------------------------------------------------ #

    def warmup(self) -> None:
        """Run dummy frames to avoid cold-start latency on first real inference."""
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        self._detect(dummy, threshold=0.5)
        dummy_crop = np.zeros((self._kp_input_h, self._kp_input_w, 3), dtype=np.uint8)
        self._localize(dummy_crop)

    def predict(self, frame_bgr: np.ndarray, threshold: float) -> tuple[float, float] | tuple[None, None]:
        """Full pipeline. Returns (tip_x, tip_y) in full-frame pixels, or (None, None)."""
        H, W = frame_bgr.shape[:2]
        boxes, scores = self._detect(frame_bgr, threshold)
        if not boxes:
            return None, None

        x1, y1, x2, y2 = boxes[int(np.argmax(scores))]
        bw, bh = x2 - x1, y2 - y1
        p = self._crop_padding
        cx1 = int(max(0, x1 - bw * p))
        cy1 = int(max(0, y1 - bh * p))
        cx2 = int(min(W, x2 + bw * p))
        cy2 = int(min(H, y2 + bh * p))

        crop = frame_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return None, None

        kx, ky = self._localize(crop)

        # heatmap → resized crop → original crop → full frame
        tip_x = kx / self._kp_heatmap_w * (cx2 - cx1) + cx1
        tip_y = ky / self._kp_heatmap_h * (cy2 - cy1) + cy1

        return tip_x, tip_y
