"""PySide6 voice HUD: soft, feathered waves."""

import math
import queue
import signal
import sys
import time
from collections.abc import Callable

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QRadialGradient
from PySide6.QtWidgets import QApplication, QWidget

PILL_W, PILL_H = 150, 60
PAD = 20              # room around the pill for the glow
BOTTOM_GAP = 72       # distance from the pill to the bottom of the screen
WAVELENGTH = 180


def _alpha(color: QColor, a: float) -> QColor:
    c = QColor(color)
    c.setAlphaF(max(0.0, min(1.0, a)))
    return c


def _mix(a: QColor, b: QColor, t: float) -> QColor:
    return QColor.fromRgbF(
        a.redF() + (b.redF() - a.redF()) * t,
        a.greenF() + (b.greenF() - a.greenF()) * t,
        a.blueF() + (b.blueF() - a.blueF()) * t,
    )


class SpotlightHUD(QWidget):
    """Borderless always-on-top pill with animated soft waves."""

    # mode: (primary, secondary, seconds per wave cycle, default text)
    MODES = {
        "ERROR": ("#fb923c", "#ef4444", 2.0, "Try again"),
        "REC": ("#38bdf8", "#2563eb", 1.6, "Listening"),
        "ASR": ("#a855f7", "#7c3aed", 0.8, "Transcribing"),
        "THINKING": ("#2dd4bf", "#38bdf8", 2.6, "Thinking"),
        "SPEAKING": ("#fb7185", "#facc15", 1.4, "Speaking"),
    }

    def __init__(
        self,
        ui_queue: "queue.Queue[tuple[str, str | None]]",
        on_interrupt: Callable[[], None] | None = None,
    ) -> None:
        self.app = QApplication.instance() or QApplication(sys.argv)
        self.app.setQuitOnLastWindowClosed(False)
        super().__init__()
        self.ui_queue = ui_queue
        self.on_interrupt = on_interrupt
        self._quitting = False

        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
            | Qt.WindowDoesNotAcceptFocus
            | Qt.WindowTransparentForInput
        )
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setFixedSize(PILL_W + PAD * 2, PILL_H + PAD * 2)

        self.error_until = 0.0
        self.show_clipboard = False
        self.mode: str | None = None
        self.text = ""
        self.primary = QColor(self.MODES["REC"][0])
        self.secondary = QColor(self.MODES["REC"][1])
        self.opacity = 0.0
        self.orb_mix = 0.0                 # 1.0 while thinking
        self.phase = [0.0, 0.0]            # wave scroll, in cycles
        self.beat = 0.0
        self.clock = 0.0
        self.last = time.monotonic()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(16)

    # ---------- state ----------
    def request_quit(self) -> None:
        if self._quitting:
            return
        self._quitting = True
        self.timer.stop()
        self.close()
        self.app.quit()

    def _set_mode(self, mode: str | None, text: str | None = None) -> None:
        if mode is None or mode == "IDLE":
            self.mode = None
            return
        self.show_clipboard = mode == "REC_CLIPBOARD"
        self.mode = mode = "REC" if self.show_clipboard else mode
        if mode == "ERROR":
            self.error_until = time.monotonic() + 2.0
        self.text = text or self.MODES.get(mode, self.MODES["REC"])[3]
        if not self.isVisible():
            self._place()
            self.setWindowOpacity(self.opacity)
            self.show()
            self.raise_()

    def _place(self) -> None:
        screen = self.app.primaryScreen().geometry()
        x = screen.x() + (screen.width() - self.width()) // 2
        y = screen.y() + screen.height() - PILL_H - BOTTOM_GAP - PAD
        self.move(x, y)

    def _tick(self) -> None:
        while True:
            try:
                cmd, payload = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            if cmd == "QUIT":
                self.request_quit()
                return
            if cmd == "MODE":
                self._set_mode(payload if isinstance(payload, str) else None)
            elif cmd == "STATUS":
                if self.mode is not None and payload:
                    self.text = payload

        now = time.monotonic()
        if self.mode == "ERROR" and now >= self.error_until:
            self._set_mode("IDLE")
        dt, self.last = min(now - self.last, 0.05), now
        if not self.isVisible():
            return

        # Fade in and out
        step = dt / 0.18
        active = self.mode is not None
        self.opacity = min(1.0, self.opacity + step) if active else max(0.0, self.opacity - step)
        self.setWindowOpacity(self.opacity)
        if self.opacity == 0.0:
            self.hide()
            return

        # Crossfade colors; keep the last ones while fading out
        ease = 1 - math.exp(-dt * 10)
        if active:
            c1, c2, speed, _ = self.MODES.get(self.mode, self.MODES["REC"])
            self.primary = _mix(self.primary, QColor(c1), ease)
            self.secondary = _mix(self.secondary, QColor(c2), ease)
            self.orb_mix += ((self.mode == "THINKING") - self.orb_mix) * ease
        else:
            speed = 2.0

        self.clock += dt
        self.phase[0] = (self.phase[0] + dt / speed) % 1.0
        self.phase[1] = (self.phase[1] + dt / (speed * 0.7)) % 1.0
        self.beat += dt * math.tau / speed
        self.update()

    # ---------- drawing ----------
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pill = QRectF(PAD, PAD, PILL_W, PILL_H)
        radius = PILL_H / 2
        shape = QPainterPath()
        shape.addRoundedRect(pill, radius, radius)

        # Outer glow: stacked translucent rings, only outside the pill
        outside = QPainterPath()
        outside.addRect(QRectF(self.rect()))
        p.save()
        p.setClipPath(outside.subtracted(shape))
        p.setPen(Qt.NoPen)
        for spread in range(PAD - 4, 0, -2):
            p.setBrush(_alpha(self.primary, 0.06 * (1 - spread / (PAD - 2)) ** 2))
            p.drawRoundedRect(
                pill.adjusted(-spread, -spread, spread, spread),
                radius + spread, radius + spread,
            )
        p.restore()

        p.fillPath(shape, QColor(9, 13, 24, 240))

        p.save()
        p.setClipPath(shape)
        p.setCompositionMode(QPainter.CompositionMode_Screen)
        if self.orb_mix > 0.01:
            self._draw_orbs(p, pill)
        self._draw_wave(p, pill, self.phase[0], 60, 11, self.primary, 0.50, 0.0)
        self._draw_wave(p, pill, self.phase[1], 65, 10, self.secondary, 0.45, math.pi)
        p.restore()

        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(_alpha(self.primary, 0.40), 1))
        p.drawRoundedRect(pill.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)

        self._draw_text(p, pill)
        p.end()

    def _draw_wave(self, p, pill, phase, base, amp, color, opacity, offset) -> None:
        scale = 0.825 - 0.325 * math.cos(self.beat + offset)
        floor = PILL_H + 8
        layers = 12
        layer_color = _alpha(color, 1 - (1 - opacity) ** (1 / layers))
        for i in range(layers):
            lift = (i - layers / 2) * 1.2
            path = QPainterPath(QPointF(pill.left(), pill.bottom() + 12))
            for x in range(0, PILL_W + 5, 4):
                y = base - amp * math.sin(math.tau * (x / WAVELENGTH + phase))
                y = floor - (floor - y) * scale
                path.lineTo(pill.left() + x, pill.top() + y + lift)
            path.lineTo(pill.right(), pill.bottom() + 12)
            path.closeSubpath()
            p.fillPath(path, layer_color)

    def _draw_orbs(self, p, pill) -> None:
        orbs = (
            (55, 0.0, self.primary),
            (155, 1.8, self.secondary),
            (115, 2.7, QColor("#34d399")),
        )
        for x, delay, color in orbs:
            travel = 0.5 - 0.5 * math.cos(math.pi * (self.clock + delay) / 3.6)
            p.save()
            p.translate(pill.left() + x + 150 * travel, pill.top() + 78)
            p.scale(1.0, 56 / 110)
            gradient = QRadialGradient(QPointF(0, 0), 55)
            gradient.setColorAt(0, _alpha(color, self.orb_mix))
            gradient.setColorAt(1, _alpha(color, 0))
            p.setPen(Qt.NoPen)
            p.setBrush(gradient)
            p.drawEllipse(QPointF(0, 0), 55, 55)
            p.restore()

    def _draw_text(self, p, pill) -> None:
        font = QFont("Segoe UI")
        font.setPixelSize(15)
        font.setWeight(QFont.DemiBold)
        p.setFont(font)
        box = QRectF(pill.left() + 24, pill.top() + 10, PILL_W - 48, 26)
        if self.show_clipboard:
            # Center the icon and label together, reserving 14 px plus a 6 px gap.
            box.setLeft(box.left() + 20)
        text = p.fontMetrics().elidedText(self.text, Qt.ElideRight, int(box.width()))
        p.setPen(QColor(0, 0, 0, 160))
        p.drawText(box.translated(0, 1), Qt.AlignCenter, text)
        p.setPen(QColor("#f8fafc"))
        p.drawText(box, Qt.AlignCenter, text)
        if self.show_clipboard:
            p.save()
            left = box.center().x() - p.fontMetrics().horizontalAdvance(text) / 2
            p.translate(round(left) - 20, box.center().y() - 8)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("#f8fafc"), 1.5, Qt.SolidLine, Qt.RoundCap))
            outline = QPainterPath(QPointF(4, 3))
            outline.lineTo(3, 3)
            outline.quadTo(1, 3, 1, 5)
            outline.lineTo(1, 13)
            outline.quadTo(1, 15, 3, 15)
            outline.lineTo(11, 15)
            outline.quadTo(13, 15, 13, 13)
            outline.lineTo(13, 5)
            outline.quadTo(13, 3, 11, 3)
            outline.lineTo(10, 3)
            p.drawPath(outline)
            p.drawRoundedRect(QRectF(4, 1, 6, 4), 1, 1)
            p.drawLine(5, 8, 9, 8)
            p.drawLine(5, 11, 8, 11)
            p.restore()

    def run(self) -> None:
        prev_handler = signal.getsignal(signal.SIGINT)

        def _handle_sigint(_signum, _frame) -> None:
            if self.on_interrupt is not None:
                self.on_interrupt()
            self.ui_queue.put(("QUIT", None))

        signal.signal(signal.SIGINT, _handle_sigint)
        try:
            self.app.exec()
        finally:
            signal.signal(signal.SIGINT, prev_handler)
