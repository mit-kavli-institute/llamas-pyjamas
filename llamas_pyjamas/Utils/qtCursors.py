"""Keep matplotlib's embedded Qt canvases off the cursor shapes that crash Qt on macOS.

On macOS 26.7 with Qt 6.11, setting either of two cursor shapes segfaults inside Qt, on a widget
or as an application override cursor:

* ``WaitCursor``: matplotlib's "wait" cursor, shown while a slow redraw runs;
* ``SizeAllCursor``: matplotlib's "move" cursor, shown while panning.

Every other shape works. Our own code uses ``BusyCursor``. :func:`avoid_broken_cursors` maps
matplotlib's two shapes onto safe ones. Call it in any module that embeds a matplotlib Qt canvas.
"""

SAFE_WAIT = 'BusyCursor'
SAFE_MOVE = 'ClosedHandCursor'


def avoid_broken_cursors() -> None:
    """Point matplotlib's Qt "wait" and "move" cursors at shapes that do not crash. Idempotent."""
    from matplotlib.backend_tools import cursors
    from matplotlib.backends import backend_qt
    from matplotlib.backends.qt_compat import QtCore
    backend_qt.cursord[cursors.WAIT] = getattr(QtCore.Qt.CursorShape, SAFE_WAIT)
    backend_qt.cursord[cursors.MOVE] = getattr(QtCore.Qt.CursorShape, SAFE_MOVE)
