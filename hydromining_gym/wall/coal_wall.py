"""复杂煤壁状态、射线求交与破坏更新。"""

from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import map_coordinates

from .detach import BlockDetachment
from .field import WallField
from .frame import WallFrame
from .kernel import Kernel
from .volume import VolumeSampler, make_synthetic_volume

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "wall_lab.yaml"


class CoalWall:
    def __init__(self, cfg: dict, seed: int | None = None):
        self.cfg = dict(cfg)
        frame_cfg = self.cfg["frame"]
        self.frame = WallFrame(
            frame_cfg["origin"], frame_cfg["dip_deg"], frame_cfg.get("azimuth_deg", 0.0)
        )
        self.kernel = Kernel(self.cfg["kernel"])
        self.detach_accounting = self.cfg.get("detach_accounting", "mined")
        if self.detach_accounting not in ("mined", "overcut"):
            raise ValueError("detach_accounting 须为 mined 或 overcut。")
        self.seed = int(self.cfg.get("seed", 0))
        self.reset(seed)

    @classmethod
    def from_yaml(cls, path=DEFAULT_CONFIG):
        with open(path, encoding="utf-8") as config:
            return cls(yaml.safe_load(config)["wall"])

    def reset(self, seed: int | None = None) -> WallField:
        """按指定种子重建表面和内部材料场。省略种子时复用当前值。"""
        from .lab import make_lab_field

        if seed is not None:
            self.seed = int(seed)

        self.field = make_lab_field(self.cfg, self.seed)
        rng = np.random.default_rng(self.seed + 1)
        scatter_std = self.cfg["kernel"].get("scatter_std", 0.0)
        self._scatter = np.exp(scatter_std * rng.standard_normal(self.field.h.shape))
        self.sim_time_s = 0.0
        self.detach_log = []
        self.stats = dict(
            eroded_m3=0.0, detached_m3=0.0, overcut_m3=0.0,
            water_m3=0.0, energy_j=0.0, removed_m3=0.0, spray_s=0.0,
            cells=0, invalid_cells=0, clamped_cells=0,
        )

        self.volume = None
        self.sampler = None
        lab_cfg = self.cfg["lab"]
        volume_cfg = lab_cfg.get("volume", {})
        if volume_cfg.get("enabled", False):
            self.volume = make_synthetic_volume(
                self.field.u,
                self.field.v,
                self.field.spacing,
                lab_cfg,
                nw=int(volume_cfg.get("nw", 50)),
                layer_dip_deg=float(volume_cfg.get("layer_dip_deg", 15.0)),
                seed=self.seed + 2,
            )
            self.sampler = VolumeSampler(self.volume)
            self.sampler.update(self)

        detach_cfg = self.cfg.get("detach")
        block_ids = self.field.block_id if self.volume is None else self.volume.block_id
        self.detach = (BlockDetachment.from_blocks(detach_cfg, block_ids, self.seed)
                       if detach_cfg and block_ids is not None else None)
        return self.field

    def apply_jet(self, jet, dt, *, localize_volume_update=False):
        """用射流足迹计算连续冲蚀，再检查块体脱落。

        传入的正 dt 推进煤壁时钟，jet=None 可记录停喷间隔。
        max_dh 仅统计连续冲蚀，removed_m3 按 detach_accounting 计量。
        若已有表面字段与当前深度一致，localize_volume_update 可仅更新喷射足迹。
        """
        f = self.field
        info = dict(removed_m3=0.0, eroded_m3=0.0, detached_m3=0.0, overcut_m3=0.0,
                    max_dh=0.0, hit=False, detached=[])
        if dt <= 0.0:
            return info
        self.sim_time_s += float(dt)
        if jet is None or not bool(getattr(jet, "hit", False)):
            return info
        mask = np.asarray(jet.mask, bool) & ~f.through
        if f.active is not None:
            mask &= f.active
        if not mask.any():
            return info

        q = float(getattr(jet, "Q", 0.0))
        power = float(getattr(jet, "power", 0.0))
        self.stats["water_m3"] += q * dt
        self.stats["energy_j"] += power * dt
        self.stats["spray_s"] += dt

        dry_rate, valid = self.kernel.dry_rate(
            float(jet.d_m), float(jet.p_mpa), np.asarray(jet.standoff)[mask], f.fc[mask])
        cos_inc = max(float(getattr(jet, "cos_inc", 1.0)), 0.0)
        weight = np.asarray(jet.weight)[mask]
        rate = (dry_rate * weight
                * cos_inc ** self.cfg["kernel"].get("obliquity_exponent", 1.0)
                * self._scatter[mask])
        new_h = self.kernel.advance(f.h[mask], rate, dt)
        clamped = valid & (new_h >= f.depth_to_back[mask])
        new_h = np.minimum(new_h, f.depth_to_back[mask])
        dh = new_h - f.h[mask]
        f.h[mask] = new_h

        if self.sampler is not None:
            self.sampler.update(self, mask=mask if localize_volume_update else None)

        eroded = float(dh.sum() * f.cell_area)
        log_start = len(self.detach_log)
        detached = self.detach.update(self) if self.detach is not None else []
        detached_volume = sum((event["removed_m3"] for event in self.detach_log[log_start:]), 0.0)
        overcut = detached_volume if self.detach_accounting == "overcut" else 0.0
        mined = eroded + (detached_volume if self.detach_accounting == "mined" else 0.0)
        for name, volume in (("removed_m3", mined), ("eroded_m3", eroded),
                             ("detached_m3", detached_volume), ("overcut_m3", overcut)):
            self.stats[name] += volume
            info[name] = volume

        self.stats["cells"] += int(mask.sum())
        self.stats["invalid_cells"] += int((~valid).sum())
        self.stats["clamped_cells"] += int(clamped.sum())
        if self.sampler is None:
            intact = ~f.through
            f.active = intact if f.active is None else f.active & intact
        info.update(max_dh=float(dh.max()), hit=True, invalid_fraction=float((~valid).mean()),
                    detached=detached)
        return info

    def true_moisture(self):
        return None if self.field.moisture is None else self.field.moisture.copy()

    def true_fresh_surface(self):
        return (None if self.field.fresh_surface is None
                else self.field.fresh_surface.copy())

    # ---------- 煤壁几何查询 ----------
    def surface_points_world(self) -> np.ndarray:
        """当前表面的三维点，形状 (nu, nv, 3)。"""
        return self.frame.to_world(self.field.points_local())

    def ray_cast(self, origins, dirs, max_range=5.0, step=None):
        """对高度场表面做射线求交。返回距离 (N,)，未命中为 inf。"""
        f = self.field
        step = step or f.spacing / 2
        o = self.frame.to_local(np.atleast_2d(origins))
        d = self.frame.dir_to_local(np.atleast_2d(dirs))
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        ts = np.arange(0.0, max_range, step)
        # 显式保留原点和方向两个维度，避免单原点多方向时维度塌缩。
        pts = (o[:, None, None, :]
               + ts[None, None, :, None] * d[None, :, None, :])
        iu = (pts[..., 0] - f.u[0]) / f.spacing
        iv = (pts[..., 1] - f.v[0]) / f.spacing
        inside = (iu >= 0) & (iu <= len(f.u) - 1) & (iv >= 0) & (iv <= len(f.v) - 1)
        if f.active is not None:
            act = map_coordinates(
                f.active.astype(float), [iu.ravel(), iv.ravel()], order=0, mode="nearest"
            ).reshape(iu.shape) > 0.5
            inside &= act
        surf = map_coordinates(f.surface, [iu.ravel(), iv.ravel()], order=1, mode="nearest").reshape(iu.shape)
        diff = pts[..., 2] - surf
        hit = inside & (diff <= 0) & (pts[..., 2] >= -f.thickness)
        # 最后一层残煤可能比射线步长还薄；相邻采样点跨过前后两面也算命中。
        hit[..., 1:] |= (inside[..., :-1] & inside[..., 1:]
                         & (diff[..., :-1] > 0) & (diff[..., 1:] <= 0)
                         & (pts[..., 2][..., :-1] >= -f.thickness))
        first = hit.argmax(axis=2)          # (No, Nd)
        any_hit = hit.any(axis=2)           # (No, Nd)
        k1 = first
        k0 = np.maximum(first - 1, 0)
        d0 = np.take_along_axis(diff, k0[..., None], axis=2)[..., 0]
        d1 = np.take_along_axis(diff, k1[..., None], axis=2)[..., 0]
        frac = np.where(d0 != d1, d0 / np.where(d0 != d1, d0 - d1, 1.0), 0.0)
        frac = np.clip(np.where(first == 0, 0.0, frac), 0.0, 1.0)
        dist = ts[k0] + frac * (ts[k1] - ts[k0])
        out = np.where(any_hit, dist, np.inf)
        return out[0] if out.shape[0] == 1 else out

    # ---------- 真值：只给评价和奖励 ----------
    def true_retreat(self) -> np.ndarray:
        return self.field.h.copy()

    def true_strength(self) -> np.ndarray:
        return self.field.fc.copy()

    def true_layer_id(self):
        return None if self.field.layer_id is None else self.field.layer_id.copy()

    def true_cleat_density(self):
        return None if self.field.cleat_density is None else self.field.cleat_density.copy()

    def true_block_id(self):
        return None if self.field.block_id is None else self.field.block_id.copy()

    def true_block_state(self):
        return None if self.field.block_state is None else self.field.block_state.copy()

    def true_material_id(self):
        return None if self.field.material_id is None else self.field.material_id.copy()

    def true_reflectance(self):
        return None if self.field.reflectance is None else self.field.reflectance.copy()

    def true_breakthrough(self) -> bool:
        return self.field.breakthrough()

    def true_done_fraction(self, center_uv, radius, required_depth) -> float:
        """圆形区域内退缩量不小于 required_depth 的面积比例。"""
        uv = self.field.grid_uv()
        inside = np.linalg.norm(uv - np.asarray(center_uv), axis=-1) <= radius
        return float((self.field.h[inside] >= required_depth).mean()) if inside.any() else 0.0
