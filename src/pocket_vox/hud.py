"""PySide6 voice HUD: soft, feathered waves."""

import math
import queue
import signal
import sys
import time
from collections.abc import Callable

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QRadialGradient, QLinearGradient, QConicalGradient
from PySide6.QtWidgets import QApplication, QWidget

PILL_W, PILL_H = 150, 60
PAD = 20              # room around the pill for the glow
BOTTOM_GAP = 72       # distance from the pill to the bottom of the screen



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


class HUDQueue(queue.Queue):
    """Wake Qt only for state changes, never for individual audio blocks."""
    wake: Callable[[], None] | None = None

    def put(self, item, block=True, timeout=None):
        super().put(item, block, timeout)
        if self.wake:
            self.wake()


class SpotlightHUD(QWidget):
    """Borderless always-on-top pill with animated soft waves."""

    wake = Signal()

    # mode: (primary, secondary, seconds per wave cycle, default text)
    MODES = {
        "ERROR": ("#fb923c", "#ef4444", 2.0, "Try again"),
        "REC": ("#38bdf8", "#3b82f6", 1.6, "Listening"),
        "ASR": ("#a78bfa", "#7c3aed", 0.8, "Transcribing"),
        "THINKING": ("#2dd4bf", "#06b6d4", 2.6, "Thinking"),
        "SPEAKING": ("#fb7185", "#fbbf24", 1.4, "Speaking"),
    }

    def __init__(
        self,
        ui_queue: "queue.Queue[tuple[str, str | None]]",
        on_interrupt: Callable[[], None] | None = None,
        audio_level: Callable[[str], float] | None = None,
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
        self.audio_level = audio_level
        self.level = 0.0
        self.label_age = 1.0
        self.previous = None
        self.timer.setTimerType(Qt.PreciseTimer)
        self.wake.connect(self._tick, Qt.QueuedConnection)
        if isinstance(ui_queue, HUDQueue):
            ui_queue.wake = self.wake.emit
        else:
            self.timer.start(33)

        self.pill = QRectF(PAD, PAD, PILL_W, PILL_H)
        self.shape = QPainterPath()
        self.shape.addRoundedRect(self.pill, 30, 30)
        self.glass = QLinearGradient(0, PAD, 0, PAD + PILL_H)
        self.glass.setColorAt(0, QColor(31, 38, 54, 248))
        self.glass.setColorAt(0.55, QColor(12, 17, 30, 247))
        self.glass.setColorAt(1, QColor(7, 11, 22, 248))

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
        if self.isVisible() and self.mode:
            self.previous = (self.text, self.show_clipboard)
            self.label_age = 0.0
        else:
            self.previous = None
            self.label_age = 1.0
        self.level = 0.0
        self.show_clipboard = mode == "REC_CLIPBOARD"
        mode = "REC" if self.show_clipboard else mode
        self.mode = mode
        if mode == "ERROR":
            self.error_until = time.monotonic() + 2.0
        self.text = text or self.MODES.get(mode, self.MODES["REC"])[3]
        if not self.isVisible():
            self.primary = QColor(self.MODES[mode][0])
            self.secondary = QColor(self.MODES[mode][1])
            self.orb_mix = 0.0
            self.last = time.monotonic()
            self._place()
            self.setWindowOpacity(self.opacity)
            self.show()
            self.raise_()
        self.timer.start(16)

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
        step = dt / (0.22 if self.mode else 0.15)
        active = self.mode is not None
        self.opacity = min(1.0, self.opacity + step) if active else max(0.0, self.opacity - step)
        if self.opacity < 1 or self.windowOpacity() < 1:
            self.setWindowOpacity(min(1.0, self.opacity * 1.35))
        if self.opacity == 0.0 and not active:
            self.hide()
            if isinstance(self.ui_queue, HUDQueue):
                self.timer.stop()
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

        self.label_age += dt
        target = self.audio_level(self.mode) if self.audio_level and self.mode in ("REC", "SPEAKING") else 0
        self.level += (target - self.level) * (1 - math.exp(-dt * (32 if target > self.level else 7)))
        fast = self.opacity < 1 or self.label_age < 0.15 or self.level > 0.05 or self.mode == "SPEAKING"
        interval = 16 if fast else 33
        if self.timer.interval() != interval:
            self.timer.setInterval(interval)
        self.clock += dt
        self.phase[0] = (self.phase[0] + dt / speed) % 1.0
        self.phase[1] = (self.phase[1] + dt / (speed * 0.7)) % 1.0
        self.beat += dt * math.tau / speed
        self.update()

    # ---------- drawing ----------
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pill = self.pill
        center = pill.center()
        t = 1 - self.opacity
        # Ease past full size once, without moving or resizing the native window.
        scale = 1 + t * t * (0.24 - 0.30 * t) if self.mode else 1 - 0.04 * t
        p.translate(center.x(), center.y() + (6 if self.mode else 4) * t * t)
        p.scale(scale, scale)
        p.translate(-center)

        pulse = 0.5 - 0.5 * math.cos(self.beat)
        energy = pulse if self.mode == "ERROR" else self.level
        p.setBrush(Qt.NoBrush)
        for width, alpha in ((18, .025), (10, .045), (4, .075)):
            p.setPen(QPen(_alpha(self.primary, alpha * (1 + energy)), width))
            p.drawPath(self.shape)
        p.fillPath(self.shape, self.glass)
        p.save()
        p.setClipPath(self.shape)
        if self.orb_mix > 0.01:
            self._draw_orbs(p, pill)
        self._draw_wave(p, pill, self.phase[0], self.primary, pulse)
        self._draw_wave(p, pill, self.phase[1], self.secondary, 1 - pulse)
        p.restore()

        angle = self.clock * 75 if self.mode == "THINKING" else 90 + 15 * math.sin(self.clock)
        edge = QConicalGradient(center, angle)
        for pos, strength in ((0, .8), (.12, .27), (.5, .52), (.88, .27), (1, .8)):
            edge.setColorAt(pos, _alpha(self.primary, strength * (.75 + .25 * energy)))
        edge.setColorAt(0.015, _alpha(QColor("white"), .48))
        p.setPen(QPen(edge, 1))
        p.drawPath(self.shape)

        progress = min(1.0, self.label_age / .15)
        progress = progress * progress * (3 - 2 * progress)
        if self.previous and progress < 1:
            p.save()
            p.setOpacity(1 - progress)
            p.translate(0, -4 * progress)
            self._draw_text(p, pill, *self.previous)
            p.restore()
        p.setOpacity(progress)
        p.translate(0, 4 * (1 - progress))
        self._draw_text(p, pill, self.text, self.show_clipboard)
        p.end()

    def _draw_wave(self, p, pill, phase, color, pulse):
        amplitude = 4 + 3 * pulse + 8 * self.level
        base = pill.bottom() - 8 - 3 * pulse - 5 * self.level
        path = QPainterPath()
        for x in range(0, PILL_W + 1, 6):
            y = base - amplitude * math.sin(math.tau * (x / 174 + phase))
            if x:
                path.lineTo(pill.left() + x, y)
            else:
                path.moveTo(pill.left(), y)
        path.lineTo(pill.right(), pill.bottom())
        path.lineTo(pill.left(), pill.bottom())
        path.closeSubpath()
        fill = QLinearGradient(0, base - amplitude, 0, pill.bottom())
        strength = (1 - .88 * self.orb_mix) * (.55 + .25 * self.level)
        fill.setColorAt(0, _alpha(color, strength * .52))
        fill.setColorAt(1, _alpha(color, strength))
        p.fillPath(path, fill)

    def _draw_orbs(self, p, pill):
        for i, color in enumerate((self.primary, self.secondary, QColor("#34d399"))):
            phase = self.clock * (1.35 + i * .23) + 2.1 * i
            x = pill.center().x() + 48 * math.sin(phase)
            radius = 40 + 6 * math.cos(phase * 1.4)
            center = QPointF(x, pill.bottom() + 7 + 4 * math.cos(phase))
            glow = QRadialGradient(center, radius)
            glow.setColorAt(0, _alpha(color, self.orb_mix * (.73 + .2 * math.sin(phase))))
            glow.setColorAt(1, _alpha(color, 0))
            p.fillRect(pill, glow)

    def _draw_text(self, p, pill, label, clipboard):
        font = QFont("Segoe UI")
        font.setPixelSize(15)
        font.setWeight(QFont.DemiBold)
        p.setFont(font)
        box = QRectF(pill.left() + 24, pill.top() + 10, PILL_W - 48, 26)
        if clipboard:
            # Center the icon and label together, reserving 14 px plus a 6 px gap.
            box.setLeft(box.left() + 20)
        text = p.fontMetrics().elidedText(label, Qt.ElideRight, int(box.width()))
        p.setPen(QColor(0, 0, 0, 160))
        p.drawText(box.translated(0, 1), Qt.AlignCenter, text)
        p.setPen(QColor("#f8fafc"))
        p.drawText(box, Qt.AlignCenter, text)
        if clipboard:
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
            # Let Python handle console Ctrl+C even while the animation timer sleeps.
            heartbeat = QTimer(self)
            heartbeat.timeout.connect(lambda: None)
            heartbeat.start(250)
            self.app.exec()
        finally:
            signal.signal(signal.SIGINT, prev_handler)
