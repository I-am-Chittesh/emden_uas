'''
bboxgen randomized generator for mujoco
''' 
import sys
import math
import time
import shutil
import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import mujoco

SRC_DIR = str(Path(__file__).resolve().parents[1])
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import worldconfig as cfg

DATASET_ROOT = cfg.DATASETS_DIR / "emden_uas"

# Tight local-body 3D hull around Skydio X2 rotor tips & fuselage
X2_LOCAL_CORNERS = np.array(
    [
        [-0.24, -0.25, -0.01],
        [-0.24, -0.25,  0.12],
        [-0.24,  0.25, -0.01],
        [-0.24,  0.25,  0.12],
        [ 0.24, -0.25, -0.01],
        [ 0.24, -0.25,  0.12],
        [ 0.24,  0.25, -0.01],
        [ 0.24,  0.25,  0.12],
    ],
    dtype=np.float64,
)


def _euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def _project_drone_bbox(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    body_id: int,
    w: int,
    h: int,
) -> Tuple[bool, Tuple[float, float, float, float]]:
    """Projects a drone's 8 local-frame 3D hull corners into exact pixel bbox (x1, y1, x2, y2)."""
    cam_pos = data.cam_xpos[cam_id]
    cam_R = data.cam_xmat[cam_id].reshape(3, 3)
    focal = (h * 0.5) / math.tan(math.radians(float(model.cam_fovy[cam_id]) * 0.5))

    b_pos = data.xpos[body_id]
    b_R = data.xmat[body_id].reshape(3, 3)
    world_pts = (X2_LOCAL_CORNERS @ b_R.T) + b_pos

    cam_pts = (world_pts - cam_pos) @ cam_R
    depths = -cam_pts[:, 2]
    if float(depths.min()) <= 0.8:
        return False, (0.0, 0.0, 0.0, 0.0)

    us = (w * 0.5) + focal * (cam_pts[:, 0] / depths)
    vs = (h * 0.5) - focal * (cam_pts[:, 1] / depths)

    x1_raw, x2_raw = float(us.min()), float(us.max())
    y1_raw, y2_raw = float(vs.min()), float(vs.max())

    # Reject drones outside frame
    if x2_raw <= 2.0 or x1_raw >= (w - 2.0) or y2_raw <= 2.0 or y1_raw >= (h - 2.0):
        return False, (0.0, 0.0, 0.0, 0.0)

    # Small margin for prop tips, clipped cleanly to image borders
    x1 = float(np.clip(x1_raw - 1.5, 0.0, w - 1.0))
    y1 = float(np.clip(y1_raw - 1.5, 0.0, h - 1.0))
    x2 = float(np.clip(x2_raw + 1.5, 0.0, w - 1.0))
    y2 = float(np.clip(y2_raw + 1.5, 0.0, h - 1.0))

    bw = x2 - x1
    bh = y2 - y1
    if bw < 4.0 or bh < 4.0:
        return False, (0.0, 0.0, 0.0, 0.0)

    # Reject heavily truncated edge slivers (< 35% of box inside view)
    raw_area = max((x2_raw - x1_raw) * (y2_raw - y1_raw), 1.0)
    if (bw * bh) / raw_area < 0.35:
        return False, (0.0, 0.0, 0.0, 0.0)

    return True, (x1, y1, x2, y2)


def _apply_photometric_jitter(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Subtle camera exposure, sensor noise, and slight motion blur for sim-to-real robustness."""
    out = img.astype(np.float32)
    alpha = float(rng.uniform(0.82, 1.20))
    beta = float(rng.uniform(-16.0, 16.0))
    out = np.clip(out * alpha + beta, 0.0, 255.0)
    if rng.random() < 0.40:
        noise = rng.normal(0.0, float(rng.uniform(1.5, 5.5)), size=out.shape)
        out = np.clip(out + noise, 0.0, 255.0)
    out_u8 = out.astype(np.uint8)
    if rng.random() < 0.22:
        k = int(rng.choice([3, 5]))
        out_u8 = cv2.GaussianBlur(out_u8, (k, k), 0)
    return out_u8


def generate_dataset(
    n_train_pos: int = 2000,
    n_train_neg: int = 240,
    n_val_pos: int = 500,
    n_val_neg: int = 60,
    seed: int = 2026,
) -> Path:
    """Generates a 2,800-image domain-randomized synthetic MuJoCo UAS dataset with exact YOLO labels."""
    print(f"=== STAGE 4A: GENERATING SYNTHETIC MUJOCO DATASET ({n_train_pos+n_train_neg+n_val_pos+n_val_neg} frames) ===")
    t0 = time.perf_counter()

    for sub in ("images/train", "images/val", "labels/train", "labels/val", "preview_check"):
        d = DATASET_ROOT / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_path(cfg.WORLD_XML)
    data = mujoco.MjData(model)
    w, h = cfg.RENDER_W, cfg.RENDER_H
    renderer = mujoco.Renderer(model, height=h, width=w)
    rng = np.random.default_rng(seed)

    j_yaw = model.joint(cfg.YAW_JOINT).id
    j_p1 = model.joint(cfg.PITCH1_JOINT).id
    j_p2 = model.joint(cfg.PITCH2_JOINT).id
    q_yaw = int(model.jnt_qposadr[j_yaw])
    q_p1 = int(model.jnt_qposadr[j_p1])
    q_p2 = int(model.jnt_qposadr[j_p2])
    p1_min, p1_max = float(model.jnt_range[j_p1, 0]) + 0.03, float(model.jnt_range[j_p1, 1]) - 0.03
    p2_min, p2_max = float(model.jnt_range[j_p2, 0]) + 0.03, float(model.jnt_range[j_p2, 1]) - 0.03

    cam_ids = {1: model.camera(cfg.CAM_WING1).id, 2: model.camera(cfg.CAM_WING2).id}
    cam_names = {1: cfg.CAM_WING1, 2: cfg.CAM_WING2}

    drone_meta = []
    for i in range(cfg.MAX_DRONES):
        bid = model.body(f"{cfg.DRONE_BODY_PREFIX}{i}").id
        jid = model.joint(f"{cfg.DRONE_BODY_PREFIX}{i}_joint").id
        drone_meta.append((bid, int(model.jnt_qposadr[jid])))

    proj_meta = []
    for i in range(cfg.MAX_PROJECTILES):
        jid = model.joint(f"{cfg.PROJ_BODY_PREFIX}{i}_joint").id
        proj_meta.append(int(model.jnt_qposadr[jid]))

    base_light_diff = model.light_diffuse.copy()
    base_light_pos = model.light_pos.copy()

    def park_all():
        for idx, (_, qa) in enumerate(drone_meta):
            data.qpos[qa : qa + 3] = [80.0 + 2.0 * idx, 80.0, 0.08]
            data.qpos[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
        for idx, qa in enumerate(proj_meta):
            data.qpos[qa : qa + 3] = [90.0 + idx, -90.0, 0.18]
            data.qpos[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]

    def randomize_lighting():
        scale = float(rng.uniform(0.75, 1.25))
        model.light_diffuse[:] = np.clip(base_light_diff * scale, 0.15, 1.0)
        model.light_pos[0] = base_light_pos[0] + rng.uniform(-8.0, 8.0, size=3)

    splits = [
        ("train", n_train_pos, n_train_neg),
        ("val", n_val_pos, n_val_neg),
    ]

    preview_saved = 0
    total_boxes = 0

    for split_name, n_pos, n_neg in splits:
        img_dir = DATASET_ROOT / "images" / split_name
        lbl_dir = DATASET_ROOT / "labels" / split_name
        idx = 0

        # 1. Positive multi-drone frames (1 to 4 drones in FOV across 2.8m-25m)
        while idx < n_pos:
            park_all()
            randomize_lighting()

            pod = 1 if (idx % 2 == 0) else 2
            yaw = float(rng.uniform(-math.pi, math.pi))
            elev_deg = float(rng.uniform(-8.0, 31.0))
            if pod == 1:
                p1 = float(np.clip(math.radians(elev_deg) - cfg.WING1_ZERO_ELEV_RAD, p1_min, p1_max))
                p2 = float(rng.uniform(p2_min, p2_max))
            else:
                p2 = float(np.clip(math.radians(elev_deg) - cfg.WING2_ZERO_ELEV_RAD, p2_min, p2_max))
                p1 = float(rng.uniform(p1_min, p1_max))

            data.qpos[q_yaw] = yaw
            data.qpos[q_p1] = p1
            data.qpos[q_p2] = p2
            mujoco.mj_forward(model, data)

            cid = cam_ids[pod]
            cam_pos = data.cam_xpos[cid].copy()
            cam_R = data.cam_xmat[cid].reshape(3, 3).copy()
            cam_right = cam_R[:, 0]
            cam_up = cam_R[:, 1]
            cam_fwd = -cam_R[:, 2]

            # Spawn 1-4 drones inside the camera's viewing frustum (spread across entire image!)
            n_drones = int(rng.choice([1, 1, 2, 2, 3, 4]))
            placed_positions = []
            for d_i in range(n_drones):
                for _ in range(10):
                    depth = float(rng.uniform(2.8, 24.5))
                    # Spread drones across the full +/-14 deg vertical, +/-19 deg horizontal frustum
                    u_ang = float(rng.uniform(-0.32, 0.32))
                    v_ang = float(rng.uniform(-0.24, 0.24))
                    pos = (
                        cam_pos
                        + cam_fwd * depth
                        + cam_right * (depth * math.tan(u_ang))
                        + cam_up * (depth * math.tan(v_ang))
                    )
                    if pos[2] < 0.45:
                        continue
                    if any(np.linalg.norm(pos - p) < 1.1 for p in placed_positions):
                        continue
                    placed_positions.append(pos)
                    _, qa = drone_meta[d_i]
                    data.qpos[qa : qa + 3] = pos
                    roll = float(rng.uniform(-0.55, 0.55))
                    pitch = float(rng.uniform(-0.55, 0.55))
                    dyaw = float(rng.uniform(-math.pi, math.pi))
                    data.qpos[qa + 3 : qa + 7] = _euler_to_quat(roll, pitch, dyaw)
                    break

            # Randomly inject 0-3 airborne tracers as hard distractors (unlabeled!)
            if rng.random() < 0.35:
                n_tr = int(rng.integers(1, 4))
                for t_i in range(n_tr):
                    depth = float(rng.uniform(2.0, 18.0))
                    tpos = (
                        cam_pos
                        + cam_fwd * depth
                        + cam_right * float(rng.uniform(-0.28, 0.28)) * depth
                        + cam_up * float(rng.uniform(-0.22, 0.22)) * depth
                    )
                    if tpos[2] > 0.25:
                        qa = proj_meta[t_i]
                        data.qpos[qa : qa + 3] = tpos
                        data.qpos[qa + 3 : qa + 7] = _euler_to_quat(
                            float(rng.uniform(-1.5, 1.5)),
                            float(rng.uniform(-1.5, 1.5)),
                            float(rng.uniform(-math.pi, math.pi)),
                        )

            mujoco.mj_forward(model, data)

            # Compute exact projected YOLO labels for all visible drones
            yolo_lines: List[str] = []
            vis_boxes = []
            for d_i in range(n_drones):
                bid, _ = drone_meta[d_i]
                ok, (x1, y1, x2, y2) = _project_drone_bbox(model, data, cid, bid, w, h)
                if ok:
                    xc = ((x1 + x2) * 0.5) / w
                    yc = ((y1 + y2) * 0.5) / h
                    bw = (x2 - x1) / w
                    bh = (y2 - y1) / h
                    yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                    vis_boxes.append((int(x1), int(y1), int(x2), int(y2)))

            if not yolo_lines:
                continue

            renderer.update_scene(data, camera=cam_names[pod])
            img_bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            if rng.random() < 0.45:
                img_bgr = _apply_photometric_jitter(img_bgr, rng)

            stem = f"{split_name}_pos_{idx:05d}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
            (lbl_dir / f"{stem}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

            total_boxes += len(yolo_lines)
            if split_name == "val" and preview_saved < 12:
                prev = img_bgr.copy()
                for (bx1, by1, bx2, by2) in vis_boxes:
                    cv2.rectangle(prev, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
                cv2.imwrite(str(DATASET_ROOT / "preview_check" / f"preview_{preview_saved:02d}.jpg"), prev)
                preview_saved += 1

            idx += 1
            if idx % 400 == 0:
                print(f"  [{split_name}] positives: {idx}/{n_pos}")

        # 2. Hard-negative frames (empty sky, bollards, red beacons, tracers — ZERO drones)
        for n_i in range(n_neg):
            park_all()
            randomize_lighting()
            pod = 1 if (n_i % 2 == 0) else 2
            data.qpos[q_yaw] = float(rng.uniform(-math.pi, math.pi))
            data.qpos[q_p1] = float(rng.uniform(p1_min, p1_max))
            data.qpos[q_p2] = float(rng.uniform(p2_min, p2_max))
            mujoco.mj_forward(model, data)

            cid = cam_ids[pod]
            cam_pos = data.cam_xpos[cid].copy()
            cam_R = data.cam_xmat[cid].reshape(3, 3).copy()
            cam_right, cam_up, cam_fwd = cam_R[:, 0], cam_R[:, 1], -cam_R[:, 2]

            # Add random flying tracers to half of negatives so YOLO ignores tracers
            if rng.random() < 0.55:
                for t_i in range(int(rng.integers(1, 5))):
                    depth = float(rng.uniform(1.8, 16.0))
                    tpos = (
                        cam_pos
                        + cam_fwd * depth
                        + cam_right * float(rng.uniform(-0.3, 0.3)) * depth
                        + cam_up * float(rng.uniform(-0.22, 0.22)) * depth
                    )
                    if tpos[2] > 0.25:
                        qa = proj_meta[t_i]
                        data.qpos[qa : qa + 3] = tpos
                mujoco.mj_forward(model, data)

            renderer.update_scene(data, camera=cam_names[pod])
            img_bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            if rng.random() < 0.45:
                img_bgr = _apply_photometric_jitter(img_bgr, rng)

            stem = f"{split_name}_neg_{n_i:05d}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
            (lbl_dir / f"{stem}.txt").write_text("", encoding="utf-8")

        print(f"  [{split_name}] complete: {n_pos} pos + {n_neg} hard-neg")

    renderer.close()

    yaml_path = DATASET_ROOT / "data.yaml"
    yaml_text = (
        f"path: {DATASET_ROOT.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: UAS\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    elapsed = time.perf_counter() - t0
    print(f"Dataset ready in {elapsed:.1f}s | Total UAS bboxes: {total_boxes}")
    print(f"YAML saved  : {yaml_path}")
    print(f"Check boxes : {DATASET_ROOT / 'preview_check'}")
    return yaml_path


def train_and_export_yolo(epochs: int = 90, batch: int = 24, imgsz: int = cfg.YOLO_IMGSZ) -> None:
    """Fine-tunes Ultralytics YOLO26n on CUDA and exports NMS-free ONNX to trainingmodels/."""
    from ultralytics import YOLO
    from percept.yolodetector import YOLOUASDetector

    yaml_path = DATASET_ROOT / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset not found at {yaml_path}. Run with --gen first.")

    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n=== STAGE 4A: FINE-TUNING YOLO26n ({epochs} epochs, imgsz={imgsz}, batch={batch}) ===")

    model = YOLO("yolo26n.pt")
    model.train(
        data=str(yaml_path),
        epochs=epochs,
        patience=20,
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=4,
        project=str(cfg.DATASETS_DIR / "runs"),
        name="yolo26n_uas",
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        cos_lr=True,
        hsv_h=0.015,
        hsv_s=0.45,
        hsv_v=0.35,
        scale=0.5,
        mosaic=0.75,
        close_mosaic=15,
        fliplr=0.5,
        flipud=0.0,
    )

    best_pt = cfg.DATASETS_DIR / "runs" / "yolo26n_uas" / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Expected trained weights missing: {best_pt}")

    print("\n=== VALIDATING & EXPORTING NMS-FREE ONNX ===")
    best_model = YOLO(str(best_pt))
    metrics = best_model.val(data=str(yaml_path), imgsz=imgsz, device=0)
    print(
        f"Validation | mAP50={metrics.box.map50:.4f} | mAP50-95={metrics.box.map:.4f} "
        f"| P={metrics.box.mp:.4f} | R={metrics.box.mr:.4f}"
    )

    # nms=False selects YOLO26's native end-to-end NMS-free one-to-one head -> (1, N, 6)
    exported = best_model.export(
        format="onnx",
        imgsz=imgsz,
        nms=False,
        simplify=True,
        opset=13,
    )
    exported_path = Path(str(exported))
    dest_path = Path(cfg.YOLO_ONNX_PATH)
    shutil.copy2(exported_path, dest_path)
    print(f"Exported ONNX copied -> {dest_path} ({dest_path.stat().st_size / 1e6:.2f} MB)")

    # Quick ONNXRuntime benchmark on a validation image
    det = YOLOUASDetector(str(dest_path))
    val_imgs = sorted((DATASET_ROOT / "images" / "val").glob("val_pos_*.jpg"))
    if det.available and val_imgs:
        sample = cv2.imread(str(val_imgs[0]))
        for _ in range(5):
            res = det.detect(sample)
        print(
            f"ONNXRuntime check OK | latency={det.last_ms:.2f} ms | "
            f"sample detections={len(res)} (top conf={res[0].conf:.3f if res else 0.0})"
        )


def main():
    parser = argparse.ArgumentParser(description="Emden Stage 4A: Synthetic Dataset & YOLO26n Trainer")
    parser.add_argument("--gen", action="store_true", help="Generate 2,800-frame synthetic MuJoCo dataset")
    parser.add_argument("--train", action="store_true", help="Fine-tune YOLO26n on GPU & export ONNX")
    parser.add_argument("--all", action="store_true", help="Run dataset generation + training + ONNX export")
    parser.add_argument("--epochs", type=int, default=90, help="Training epochs (default: 90)")
    parser.add_argument("--batch", type=int, default=24, help="Batch size (default: 24)")
    args = parser.parse_args()

    if not (args.gen or args.train or args.all):
        args.all = True

    if args.gen or args.all:
        generate_dataset()
    if args.train or args.all:
        train_and_export_yolo(epochs=args.epochs, batch=args.batch)


if __name__ == "__main__":
    main()
