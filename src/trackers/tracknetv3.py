"""Thin wrapper around third_party/TrackNetV3 for a uniform predict() interface.

Does NOT modify any third-party code. All TrackNetV3 internals are imported
from third_party/TrackNetV3/ at runtime via sys.path manipulation.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

THIRD_PARTY_DIR = Path(__file__).resolve().parents[2] / "third_party" / "TrackNetV3"


def _ensure_tracknet_importable() -> None:
    """Add the TrackNetV3 directory to sys.path so we can import its modules."""
    tp = str(THIRD_PARTY_DIR)
    if tp not in sys.path:
        sys.path.insert(0, tp)


@dataclass
class FramePrediction:
    """Single-frame prediction from a shuttlecock tracker."""

    frame_idx: int
    x: int
    y: int
    visibility: int  # 1 = visible, 0 = not detected


@dataclass
class TrackNetV3Config:
    tracknet_weights: str
    inpaintnet_weights: Optional[str] = None
    batch_size: int = 16
    eval_mode: str = "weight"  # nonoverlap | average | weight
    large_video: bool = False
    max_sample_num: int = 1800
    video_range: Optional[tuple[int, int]] = None


class TrackNetV3Tracker:
    """Wraps TrackNetV3 inference: load once, call predict() per video."""

    def __init__(self, config: TrackNetV3Config) -> None:
        _ensure_tracknet_importable()

        from utils.general import get_model  # type: ignore[import-untyped]

        self.config = config

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        logger.info("Loading TrackNet checkpoint from %s", config.tracknet_weights)
        tracknet_ckpt = torch.load(config.tracknet_weights, map_location=self.device, weights_only=False)
        self._tracknet_seq_len: int = tracknet_ckpt["param_dict"]["seq_len"]
        self._bg_mode: str = tracknet_ckpt["param_dict"]["bg_mode"]
        self.tracknet = get_model("TrackNet", self._tracknet_seq_len, self._bg_mode).to(self.device)
        self.tracknet.load_state_dict(tracknet_ckpt["model"])
        self.tracknet.eval()

        self.inpaintnet = None
        self._inpaintnet_seq_len: int = 0
        if config.inpaintnet_weights:
            logger.info("Loading InpaintNet checkpoint from %s", config.inpaintnet_weights)
            inpaintnet_ckpt = torch.load(config.inpaintnet_weights, map_location=self.device, weights_only=False)
            self._inpaintnet_seq_len = inpaintnet_ckpt["param_dict"]["seq_len"]
            self.inpaintnet = get_model("InpaintNet").to(self.device)
            self.inpaintnet.load_state_dict(inpaintnet_ckpt["model"])
            self.inpaintnet.eval()

        logger.info("TrackNetV3 loaded (device=%s, bg_mode=%s, seq_len=%d)",
                     self.device, self._bg_mode, self._tracknet_seq_len)

    def predict(self, video_path: str | Path) -> list[FramePrediction]:
        """Run inference on a video file.

        Returns a list of FramePrediction, one per frame, in frame order.
        Coordinates are in original video resolution.
        """
        _ensure_tracknet_importable()

        from dataset import Shuttlecock_Trajectory_Dataset, Video_IterableDataset  # type: ignore[import-untyped]
        from test import generate_inpaint_mask, get_ensemble_weight  # type: ignore[import-untyped]
        from utils.general import HEIGHT, WIDTH, COOR_TH, generate_frames  # type: ignore[import-untyped]

        video_path = str(video_path)
        cfg = self.config

        cap = cv2.VideoCapture(video_path)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        w_scaler, h_scaler = w / WIDTH, h / HEIGHT
        img_scaler = (w_scaler, h_scaler)

        tracknet_pred_dict = self._run_tracknet(
            video_path, img_scaler, cfg, HEIGHT, WIDTH,
            generate_frames, Shuttlecock_Trajectory_Dataset,
            Video_IterableDataset, get_ensemble_weight,
        )

        if self.inpaintnet is not None:
            pred_dict = self._run_inpaintnet(
                tracknet_pred_dict, img_scaler, h, cfg,
                Shuttlecock_Trajectory_Dataset, get_ensemble_weight,
                generate_inpaint_mask, COOR_TH,
            )
        else:
            pred_dict = tracknet_pred_dict

        results: list[FramePrediction] = []
        for i in range(len(pred_dict["Frame"])):
            results.append(FramePrediction(
                frame_idx=pred_dict["Frame"][i],
                x=pred_dict["X"][i],
                y=pred_dict["Y"][i],
                visibility=pred_dict["Visibility"][i],
            ))
        return results

    # ------------------------------------------------------------------
    # Internal helpers — mirrors predict.py logic without modifying it
    # ------------------------------------------------------------------

    def _predict_from_heatmap(self, indices, y_pred, img_scaler):
        """Extract (x, y, vis) from heatmap predictions — reimplements predict.predict()."""
        _ensure_tracknet_importable()
        from test import predict_location  # type: ignore[import-untyped]
        from utils.general import to_img, to_img_format  # type: ignore[import-untyped]

        pred_dict: dict[str, list] = {"Frame": [], "X": [], "Y": [], "Visibility": []}
        batch_size, seq_len = indices.shape[0], indices.shape[1]
        indices_np = indices.detach().cpu().numpy() if torch.is_tensor(indices) else indices.numpy()

        y_pred_np = (y_pred > 0.5).detach().cpu().numpy() if torch.is_tensor(y_pred) else y_pred
        y_pred_np = to_img_format(y_pred_np)

        prev_f_i = -1
        for n in range(batch_size):
            for f in range(seq_len):
                f_i = indices_np[n][f][1]
                if f_i != prev_f_i:
                    y_p = y_pred_np[n][f]
                    bbox = predict_location(to_img(y_p))
                    cx = int(bbox[0] + bbox[2] / 2)
                    cy = int(bbox[1] + bbox[3] / 2)
                    cx = int(cx * img_scaler[0])
                    cy = int(cy * img_scaler[1])
                    vis = 0 if cx == 0 and cy == 0 else 1
                    pred_dict["Frame"].append(int(f_i))
                    pred_dict["X"].append(cx)
                    pred_dict["Y"].append(cy)
                    pred_dict["Visibility"].append(vis)
                    prev_f_i = f_i
                else:
                    break
        return pred_dict

    def _predict_from_coords(self, indices, c_pred, img_scaler):
        """Extract (x, y, vis) from inpainted coordinate predictions."""
        _ensure_tracknet_importable()
        from utils.general import HEIGHT, WIDTH  # type: ignore[import-untyped]

        pred_dict: dict[str, list] = {"Frame": [], "X": [], "Y": [], "Visibility": []}
        batch_size, seq_len = indices.shape[0], indices.shape[1]
        indices_np = indices.detach().cpu().numpy() if torch.is_tensor(indices) else indices.numpy()
        c_pred_np = c_pred.detach().cpu().numpy() if torch.is_tensor(c_pred) else c_pred

        prev_f_i = -1
        for n in range(batch_size):
            for f in range(seq_len):
                f_i = indices_np[n][f][1]
                if f_i != prev_f_i:
                    c_p = c_pred_np[n][f]
                    cx = int(c_p[0] * WIDTH * img_scaler[0])
                    cy = int(c_p[1] * HEIGHT * img_scaler[1])
                    vis = 0 if cx == 0 and cy == 0 else 1
                    pred_dict["Frame"].append(int(f_i))
                    pred_dict["X"].append(cx)
                    pred_dict["Y"].append(cy)
                    pred_dict["Visibility"].append(vis)
                    prev_f_i = f_i
                else:
                    break
        return pred_dict

    def _run_tracknet(self, video_path, img_scaler, cfg, HEIGHT, WIDTH,
                      generate_frames, Dataset, IterableDataset, get_ensemble_weight):
        """Run TrackNet tracking module — mirrors the first half of predict.py."""
        seq_len = self._tracknet_seq_len
        pred_dict: dict[str, list] = {
            "Frame": [], "X": [], "Y": [], "Visibility": [], "Inpaint_Mask": [],
        }

        num_workers = 0  # Windows multiprocessing causes MemoryError; safer on all platforms

        if cfg.large_video:
            dataset = IterableDataset(
                video_path, seq_len=seq_len,
                sliding_step=seq_len if cfg.eval_mode == "nonoverlap" else 1,
                bg_mode=self._bg_mode,
                max_sample_num=cfg.max_sample_num,
                video_range=cfg.video_range,
            )
            data_loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, drop_last=False)
            video_len = dataset.video_len
        else:
            frame_list = generate_frames(video_path)
            video_len = len(frame_list)
            dataset = Dataset(
                seq_len=seq_len,
                sliding_step=seq_len if cfg.eval_mode == "nonoverlap" else 1,
                data_mode="heatmap",
                bg_mode=self._bg_mode,
                frame_arr=np.array(frame_list)[:, :, :, ::-1],
                padding=cfg.eval_mode == "nonoverlap",
            )
            data_loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False,
                                     num_workers=num_workers, drop_last=False)

        if cfg.eval_mode == "nonoverlap":
            for _, (i, x) in enumerate(data_loader):
                x = x.float().to(self.device)
                with torch.no_grad():
                    y_pred = self.tracknet(x).detach().cpu()
                tmp = self._predict_from_heatmap(i, y_pred, img_scaler)
                for k in tmp:
                    pred_dict[k].extend(tmp[k])
        else:
            num_sample = video_len - seq_len + 1
            sample_count = 0
            buffer_size = seq_len - 1
            batch_i = torch.arange(seq_len)
            frame_i = torch.arange(seq_len - 1, -1, -1)
            y_pred_buffer = torch.zeros((buffer_size, seq_len, HEIGHT, WIDTH), dtype=torch.float32)
            weight = get_ensemble_weight(seq_len, cfg.eval_mode)

            for _, (i, x) in enumerate(data_loader):
                x = x.float().to(self.device)
                b_size = i.shape[0]
                with torch.no_grad():
                    y_pred = self.tracknet(x).detach().cpu()

                y_pred_buffer = torch.cat((y_pred_buffer, y_pred), dim=0)
                ensemble_i = torch.empty((0, 1, 2), dtype=torch.float32)
                ensemble_y_pred = torch.empty((0, 1, HEIGHT, WIDTH), dtype=torch.float32)

                for b in range(b_size):
                    if sample_count < buffer_size:
                        yp = y_pred_buffer[batch_i + b, frame_i].sum(0) / (sample_count + 1)
                    else:
                        yp = (y_pred_buffer[batch_i + b, frame_i] * weight[:, None, None]).sum(0)

                    ensemble_i = torch.cat((ensemble_i, i[b][0].reshape(1, 1, 2)), dim=0)
                    ensemble_y_pred = torch.cat((ensemble_y_pred, yp.reshape(1, 1, HEIGHT, WIDTH)), dim=0)
                    sample_count += 1

                    if sample_count == num_sample:
                        y_zero_pad = torch.zeros((buffer_size, seq_len, HEIGHT, WIDTH), dtype=torch.float32)
                        y_pred_buffer = torch.cat((y_pred_buffer, y_zero_pad), dim=0)
                        for f in range(1, seq_len):
                            yp = y_pred_buffer[batch_i + b + f, frame_i].sum(0) / (seq_len - f)
                            ensemble_i = torch.cat((ensemble_i, i[-1][f].reshape(1, 1, 2)), dim=0)
                            ensemble_y_pred = torch.cat((ensemble_y_pred, yp.reshape(1, 1, HEIGHT, WIDTH)), dim=0)

                tmp = self._predict_from_heatmap(ensemble_i, ensemble_y_pred, img_scaler)
                for k in tmp:
                    pred_dict[k].extend(tmp[k])
                y_pred_buffer = y_pred_buffer[-buffer_size:]

        return pred_dict

    def _run_inpaintnet(self, tracknet_pred_dict, img_scaler, video_h, cfg,
                        Dataset, get_ensemble_weight, generate_inpaint_mask, COOR_TH):
        """Run InpaintNet rectification module — mirrors the second half of predict.py."""
        assert self.inpaintnet is not None
        seq_len = self._inpaintnet_seq_len
        num_workers = 0

        tracknet_pred_dict["Inpaint_Mask"] = generate_inpaint_mask(
            tracknet_pred_dict, th_h=video_h * 0.05
        )
        inpaint_pred_dict: dict[str, list] = {"Frame": [], "X": [], "Y": [], "Visibility": []}

        tracknet_pred_dict_with_meta = dict(tracknet_pred_dict)
        tracknet_pred_dict_with_meta["Img_scaler"] = img_scaler
        cap_w = int(img_scaler[0] * 512)
        cap_h = int(img_scaler[1] * 288)
        tracknet_pred_dict_with_meta["Img_shape"] = (cap_w, cap_h)

        dataset = Dataset(
            seq_len=seq_len,
            sliding_step=seq_len if cfg.eval_mode == "nonoverlap" else 1,
            data_mode="coordinate",
            pred_dict=tracknet_pred_dict_with_meta,
            padding=cfg.eval_mode == "nonoverlap",
        )
        data_loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False,
                                 num_workers=num_workers, drop_last=False)

        if cfg.eval_mode == "nonoverlap":
            for _, (i, coor_pred, inpaint_mask) in enumerate(data_loader):
                coor_pred, inpaint_mask = coor_pred.float(), inpaint_mask.float()
                with torch.no_grad():
                    coor_inpaint = self.inpaintnet(
                        coor_pred.to(self.device), inpaint_mask.to(self.device)
                    ).detach().cpu()
                    coor_inpaint = coor_inpaint * inpaint_mask + coor_pred * (1 - inpaint_mask)
                th_mask = (coor_inpaint[:, :, 0] < COOR_TH) & (coor_inpaint[:, :, 1] < COOR_TH)
                coor_inpaint[th_mask] = 0.0
                tmp = self._predict_from_coords(i, coor_inpaint, img_scaler)
                for k in tmp:
                    inpaint_pred_dict[k].extend(tmp[k])
        else:
            weight = get_ensemble_weight(seq_len, cfg.eval_mode)
            num_sample = len(dataset)
            sample_count = 0
            buffer_size = seq_len - 1
            batch_i = torch.arange(seq_len)
            frame_i = torch.arange(seq_len - 1, -1, -1)
            coor_buffer = torch.zeros((buffer_size, seq_len, 2), dtype=torch.float32)

            for _, (i, coor_pred, inpaint_mask) in enumerate(data_loader):
                coor_pred, inpaint_mask = coor_pred.float(), inpaint_mask.float()
                b_size = i.shape[0]
                with torch.no_grad():
                    coor_inpaint = self.inpaintnet(
                        coor_pred.to(self.device), inpaint_mask.to(self.device)
                    ).detach().cpu()
                    coor_inpaint = coor_inpaint * inpaint_mask + coor_pred * (1 - inpaint_mask)
                th_mask = (coor_inpaint[:, :, 0] < COOR_TH) & (coor_inpaint[:, :, 1] < COOR_TH)
                coor_inpaint[th_mask] = 0.0

                coor_buffer = torch.cat((coor_buffer, coor_inpaint), dim=0)
                ensemble_i = torch.empty((0, 1, 2), dtype=torch.float32)
                ensemble_coor = torch.empty((0, 1, 2), dtype=torch.float32)

                for b in range(b_size):
                    if sample_count < buffer_size:
                        ci = coor_buffer[batch_i + b, frame_i].sum(0) / (sample_count + 1)
                    else:
                        ci = (coor_buffer[batch_i + b, frame_i] * weight[:, None]).sum(0)
                    ensemble_i = torch.cat((ensemble_i, i[b][0].view(1, 1, 2)), dim=0)
                    ensemble_coor = torch.cat((ensemble_coor, ci.view(1, 1, 2)), dim=0)
                    sample_count += 1

                    if sample_count == num_sample:
                        coor_zero_pad = torch.zeros((buffer_size, seq_len, 2), dtype=torch.float32)
                        coor_buffer = torch.cat((coor_buffer, coor_zero_pad), dim=0)
                        for f in range(1, seq_len):
                            ci = coor_buffer[batch_i + b + f, frame_i].sum(0) / (seq_len - f)
                            ensemble_i = torch.cat((ensemble_i, i[-1][f].view(1, 1, 2)), dim=0)
                            ensemble_coor = torch.cat((ensemble_coor, ci.view(1, 1, 2)), dim=0)

                th_mask = (ensemble_coor[:, :, 0] < COOR_TH) & (ensemble_coor[:, :, 1] < COOR_TH)
                ensemble_coor[th_mask] = 0.0
                tmp = self._predict_from_coords(ensemble_i, ensemble_coor, img_scaler)
                for k in tmp:
                    inpaint_pred_dict[k].extend(tmp[k])
                coor_buffer = coor_buffer[-buffer_size:]

        return inpaint_pred_dict
