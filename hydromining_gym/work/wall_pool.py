"""Lossless, project-local snapshots for resetting the fast training environment."""

from copy import deepcopy
from dataclasses import fields
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import scipy

from wall.coal_wall import CoalWall
from wall.detach import BlockDetachment
from wall.field import WallField
from wall.frame import WallFrame
from wall.kernel import Kernel
from wall.volume import SeamVolume, VolumeSampler

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1
GENERATOR_FILES = ("coal_wall.py", "detach.py", "field.py", "frame.py", "kernel.py",
                   "lab.py", "roughness.py", "structure.py", "volume.py")


def pool_version(config):
    identity = json.dumps([SCHEMA_VERSION, config, np.__version__, scipy.__version__],
                          sort_keys=True, ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(identity)
    for name in GENERATOR_FILES:
        source = (ROOT / "wall" / name).read_bytes().replace(b"\r\n", b"\n")
        digest.update(source)
    return digest.hexdigest()[:20]


def _pack_fields(instance, prefix, arrays):
    values = {}
    for item in fields(instance):
        value = getattr(instance, item.name)
        if isinstance(value, np.ndarray):
            arrays[f"{prefix}_{item.name}"] = value
        else:
            values[item.name] = value
    return values


def _pack(wall, version):
    arrays = {"scatter": wall._scatter}
    metadata = {"version": version, "seed": wall.seed, "stats": wall.stats,
                "field": _pack_fields(wall.field, "field", arrays), "volume": None,
                "thickness": None if wall.detach is None else list(wall.detach.thickness_by_block_m.items())}
    if wall.volume is not None:
        metadata["volume"] = _pack_fields(wall.volume, "volume", arrays)
    return arrays, metadata


def _restore_fields(cls, prefix, attributes, arrays):
    values = {item.name: arrays[f"{prefix}_{item.name}"] for item in fields(cls)
              if item.name not in attributes}
    return cls(**attributes, **values)


def _restore_fractures(fractures):
    for fracture in fractures:
        fracture["center"] = tuple(fracture["center"])
        fracture["normal"] = tuple(fracture["normal"])
        fracture["vertices"] = tuple(tuple(point) for point in fracture["vertices"])


class WallPool:
    """Read only numeric arrays and JSON metadata, then clone the pristine wall state."""

    def __init__(self, directory, wall_config):
        self.cfg = deepcopy(wall_config)
        self.version = pool_version(self.cfg)
        self.directory = Path(directory) / self.version

    def path(self, seed):
        return self.directory / f"wall_{int(seed)}.npz"

    def _read(self, seed):
        with np.load(self.path(seed), allow_pickle=False) as arrays:
            metadata = json.loads(arrays["metadata"].tobytes())
            if metadata["version"] != self.version or metadata["seed"] != int(seed):
                raise ValueError(f"煤壁快照的版本或种子不匹配：{self.path(seed)}")
            # 从初始化快照恢复，不触发生成器。
            wall = CoalWall.__new__(CoalWall)
            wall.cfg = self.cfg
            frame = self.cfg["frame"]
            wall.frame = WallFrame(frame["origin"], frame["dip_deg"], frame.get("azimuth_deg", 0.0))
            wall.kernel = Kernel(self.cfg["kernel"])
            wall.detach_accounting = self.cfg.get("detach_accounting", "mined")
            wall.seed = int(seed)
            wall.field = _restore_fields(WallField, "field", metadata["field"], arrays)
            wall._scatter = arrays["scatter"]
            wall.stats = metadata["stats"]
            wall.sim_time_s = 0.0
            wall.detach_log = []
            wall.volume = wall.sampler = wall.detach = None
            if metadata["volume"] is not None:
                _restore_fractures(metadata["volume"]["fractures"])
                wall.volume = _restore_fields(SeamVolume, "volume", metadata["volume"], arrays)
                wall.volume.u, wall.volume.v = wall.field.u, wall.field.v
                wall.sampler = VolumeSampler(wall.volume)
            if metadata["thickness"] is not None:
                wall.detach = BlockDetachment(self.cfg["detach"], dict(metadata["thickness"]))
        return wall

    def load(self, seed):
        return deepcopy(self._read(seed))

    def build(self, seed, *, verify=False):
        """Write an initial wall atomically. A verified existing seed can be reused."""
        path = self.path(seed)
        if path.is_file() and not verify:
            return path.stat().st_size, None
        wall = CoalWall(self.cfg, seed=int(seed))
        expected, metadata = _pack(wall, self.version)
        if not path.is_file():
            self.directory.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=self.directory, prefix=path.stem + "-",
                                    suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                try:
                    data = np.frombuffer(json.dumps(metadata).encode("utf-8"), dtype=np.uint8)
                    np.savez(handle, metadata=data, **expected)
                except BaseException:
                    handle.close()
                    temporary.unlink(missing_ok=True)
                    raise
            try:
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        if verify:
            loaded, recovered = _pack(self.load(seed), self.version)
            if metadata != recovered or expected.keys() != loaded.keys():
                raise ValueError(f"煤壁 {seed} 的恢复元数据不一致")
            for name, array in expected.items():
                actual = loaded[name]
                if array.dtype != actual.dtype or not np.array_equal(array, actual, equal_nan=True):
                    raise ValueError(f"煤壁 {seed} 的 {name} 逐格校验失败")
        return path.stat().st_size, len(expected) if verify else None
