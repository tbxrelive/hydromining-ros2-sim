"""作业动作与快速环境，MuJoCo 组件按需载入。"""

__all__ = ["SprayAction", "build_coal_surface", "shell_geometry", "surface_colors"]


def __getattr__(name):
    if name in __all__:
        from . import actions

        value = getattr(actions, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
