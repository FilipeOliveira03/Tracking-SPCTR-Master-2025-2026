import os
import time

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import onnxruntime as ort

ort.set_default_logger_severity(4)

import cv2
import json
import torch
import numpy as np
from tqdm import tqdm
from PIL import Image
from torchvision import transforms
from pathlib import Path

from tapnet.tapnext.tapnext_torch import TAPNext
from segmentation.elements.load_model import create_unet_pt, load_model_pt
from segmentation.elements.predict import predict_segmentation_pt, logits_to_ids
from probe_tip.probe_tracker import ProbeTracker

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_RES = (256, 256)


def load_config():
    config_path = PROJECT_ROOT / "config.json"
    if not config_path.exists():
        raise FileNotFoundError("Configuration file (config.json) not found.")
    with open(config_path, "r") as f:
        return json.load(f)


def get_model_path(folder_name, pattern):
    target = PROJECT_ROOT / folder_name
    if not target.exists():
        target = PROJECT_ROOT.parent / folder_name
    return str(next(target.rglob(pattern)))


def benchmark_realtime_stream(tapnext_model, unet_model, unet_transform, probe_tracker, device, input_dir, files):
    # Listas para guardar as latências isoladas
    io_lats = []
    det_lats = []
    prep_lats = []
    unet_lats = []
    tapnext_lats = []

    sys_lats_search = []  # Tempos dos frames onde só correu a deteção
    sys_lats_track = []  # Tempos dos frames com a pipeline completa (UNet + TAPNext)

    state = None
    queries = None
    tracking_active = False

    start_event = torch.cuda.Event(enable_timing=True)
    mid_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    orig_w, orig_h = Image.open(os.path.join(input_dir, files[0])).size

    # --- WARMUP DA GPU ---
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
        dummy_unet = torch.zeros((1, 3, MODEL_RES[1], MODEL_RES[0]), device=device, dtype=torch.float32)
        dummy_tapnext = torch.zeros((1, 1, MODEL_RES[1], MODEL_RES[0], 3), device=device, dtype=torch.float32)
        dummy_queries = torch.zeros((1, 1, 3), device=device, dtype=torch.float32)
        for _ in range(10):
            _ = predict_segmentation_pt(unet_model, dummy_unet)
            _ = tapnext_model(video=dummy_tapnext, query_points=dummy_queries, state=None)

    # --- SIMULAÇÃO DE STREAM REAL-TIME ---
    for f in tqdm(files, desc="Benchmarking Live Stream", ncols=100):
        t_sys_start = time.perf_counter()

        # 1. I/O (Simula o atraso de captura da câmara ou leitura do disco)
        t_io_start = time.perf_counter()
        img_path = os.path.join(input_dir, f)
        img_bgr = cv2.imread(img_path)
        img_raw = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        t_io_end = time.perf_counter()
        io_lats.append((t_io_end - t_io_start) * 1000)

        # 2. Modo Procura (Object Detection)
        if not tracking_active:
            t_det_start = time.perf_counter()
            init_x, init_y = probe_tracker.predict(img_raw, threshold=0.85)
            t_det_end = time.perf_counter()
            det_lats.append((t_det_end - t_det_start) * 1000)

            if init_x is not None and init_y is not None:
                # Encontrou a ponta! Configura o estado para o TAPNext arrancar no próximo frame
                tracking_active = True
                queries = torch.tensor([[[0.0, init_y * (MODEL_RES[0] / orig_h), init_x * (MODEL_RES[1] / orig_w)]]],
                                       dtype=torch.float32).to(device)

            t_sys_end = time.perf_counter()
            sys_lats_search.append((t_sys_end - t_sys_start) * 1000)
            continue

        # 3. Modo Pipeline Completa (Tracking Ativo)

        # 3a. CPU Prep
        t_prep_start = time.perf_counter()
        img_resized = cv2.resize(img_raw, MODEL_RES, interpolation=cv2.INTER_LINEAR)
        video_tensor_1_frame = torch.tensor((np.array([img_resized], dtype=np.float32) / 127.5) - 1.0).unsqueeze(0).to(
            device)
        unet_tensor = unet_transform(img_resized).unsqueeze(0).to(device)
        t_prep_end = time.perf_counter()
        prep_lats.append((t_prep_end - t_prep_start) * 1000)

        # 3b. Modelos na GPU
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
            start_event.record()

            # UNet Segmentation
            out_unet = predict_segmentation_pt(unet_model, unet_tensor)
            mask = logits_to_ids(out_unet[0])
            m_numpy = mask.cpu().numpy()  # Força sincronização parcial

            mid_event.record()

            # TAPNext Tracking (Passando o state frame a frame)
            tracks, _, vis, state = tapnext_model(video=video_tensor_1_frame, query_points=queries, state=state)

            end_event.record()
            torch.cuda.synchronize()  # Espera que o GPU termine todo o trabalho deste frame

        unet_lats.append(start_event.elapsed_time(mid_event))
        tapnext_lats.append(mid_event.elapsed_time(end_event))

        t_sys_end = time.perf_counter()
        sys_lats_track.append((t_sys_end - t_sys_start) * 1000)

    return io_lats, det_lats, prep_lats, unet_lats, tapnext_lats, sys_lats_search, sys_lats_track


if __name__ == "__main__":
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device != "cpu":
        gpu_name = torch.cuda.get_device_name(device)

    config = load_config()
    input_dir = config["input_dir"]
    all_files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

    # --- CARREGAR MODELOS ---
    DET_ONNX = get_model_path("probe_tip", "*rfdetr*.onnx")
    KP_ONNX = get_model_path("probe_tip", "*efficientnet*.onnx")

    probe_tracker = ProbeTracker(
        det_engine_path=None, det_onnx_path=DET_ONNX,
        kp_engine_path=None, kp_onnx_path=KP_ONNX, crop_padding=0.2,
    )
    probe_tracker.warmup()

    UNET_WEIGHTS = get_model_path("segmentation", "*.pth")
    unet_model = create_unet_pt(num_channels=3, num_classes=3)
    load_model_pt(unet_model, UNET_WEIGHTS)
    unet_model.to(device).eval()

    unet_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    TAPNEXT_WEIGHTS = get_model_path("tapnext_model", "tapnextpp_finetuned_ckpt.pth")
    tapnext_model = TAPNext(image_size=MODEL_RES)
    ckpt = torch.load(TAPNEXT_WEIGHTS, map_location='cpu')
    state_dict = ckpt.get('state_dict', ckpt)
    tapnext_model.load_state_dict({k.replace('tapnext.', ''): v for k, v in state_dict.items()}, strict=True)
    tapnext_model.to(device).eval()

    # --- EXECUTAR PIPELINE ---
    io_lats, det_lats, prep_lats, unet_lats, tapnext_lats, sys_search, sys_track = benchmark_realtime_stream(
        tapnext_model=tapnext_model,
        unet_model=unet_model,
        unet_transform=unet_transform,
        probe_tracker=probe_tracker,
        device=device,
        input_dir=input_dir,
        files=all_files
    )

    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if torch.cuda.is_available() else 0

    print("\n" + "=" * 50)
    print(" PERFORMANCE REPORT")
    print("=" * 50)

    if device != "cpu":
        print(f" GPU Name             : {gpu_name}")
    else:
        print(f" GPU Name             : CPU")

    if sys_track:
        mean_latency = np.mean(sys_track)
        mean_fps = 1000.0 / mean_latency
        print(f" Mean Latency         : {mean_latency:>7.2f} ms")
        print(f" Mean FPS             : {mean_fps:>7.2f}")
    else:
        print(" Mean Latency         : N/A (No tracking frames)")
        print(" Mean FPS             : N/A (No tracking frames)")

    print(f" Peak VRAM Allocation : {peak_vram_gb:>7.2f} GB")
    print("=" * 50)