"""Makes matplotlib's 3D plots work on the Jetson.

Ubuntu's old python3-matplotlib puts its own mpl_toolkits in /usr/lib/python3/dist-packages. That copy hides
the one that belongs to the newer pip matplotlib in ~/.local, and 3D plots then fail with
"Unknown projection '3d'". Call enable_3d() before making a 3D axis (same fix as in track3d.py)."""
import os
import sys


def enable_3d():
    import matplotlib
    try:
        import mpl_toolkits
        mine = os.path.join(os.path.dirname(os.path.dirname(matplotlib.__file__)), "mpl_toolkits")
        paths = list(getattr(mpl_toolkits, "__path__", []))
        if os.path.isdir(mine) and (not paths or os.path.realpath(paths[0]) != os.path.realpath(mine)):
            mpl_toolkits.__path__ = [mine] + [p for p in paths if os.path.realpath(p) != os.path.realpath(mine)]
            for k in [k for k in sys.modules if k.startswith("mpl_toolkits.")]:
                del sys.modules[k]
    except ImportError:
        pass
    from matplotlib import projections
    if "3d" not in projections.get_projection_names():
        from mpl_toolkits.mplot3d import Axes3D
        projections.register_projection(Axes3D)
