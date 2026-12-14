"""Turn slide actions into key presses.

PowerPoint, Keynote, Google Slides, LibreOffice Impress and most PDF viewers
all move on with the Right arrow / Page Down and back with Left arrow /
Page Up, so sending keys works with nearly any presentation app.
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Protocol

log = logging.getLogger(__name__)


class SlideAction(Enum):
    NEXT = "next"
    PREVIOUS = "previous"


class KeyStyle(Enum):
    ARROWS = "arrows"  # Right / Left arrow
    PAGE = "page"      # Page Down / Page Up, what presenter clickers send


class KeySender(Protocol):
    def send(self, action: SlideAction) -> None: ...


class DryRunKeySender:
    """Logs what it would press. Handy for testing without moving slides."""

    def __init__(self, style: KeyStyle = KeyStyle.ARROWS) -> None:
        self.style = style
        self.sent: list[SlideAction] = []

    def send(self, action: SlideAction) -> None:
        self.sent.append(action)
        log.info("[dry run] would press %s", key_name(action, self.style))


class PynputKeySender:
    """Presses real keys through pynput (works on Windows, macOS and X11)."""

    def __init__(self, style: KeyStyle = KeyStyle.ARROWS) -> None:
        # Imported here so tests and --dry-run work without a display.
        from pynput.keyboard import Controller, Key

        self._keyboard = Controller()
        self._keys = {
            (SlideAction.NEXT, KeyStyle.ARROWS): Key.right,
            (SlideAction.PREVIOUS, KeyStyle.ARROWS): Key.left,
            (SlideAction.NEXT, KeyStyle.PAGE): Key.page_down,
            (SlideAction.PREVIOUS, KeyStyle.PAGE): Key.page_up,
        }
        self.style = style

    def send(self, action: SlideAction) -> None:
        key = self._keys[(action, self.style)]
        self._keyboard.press(key)
        self._keyboard.release(key)
        log.info("pressed %s", key_name(action, self.style))


def key_name(action: SlideAction, style: KeyStyle) -> str:
    names = {
        (SlideAction.NEXT, KeyStyle.ARROWS): "Right arrow",
        (SlideAction.PREVIOUS, KeyStyle.ARROWS): "Left arrow",
        (SlideAction.NEXT, KeyStyle.PAGE): "Page Down",
        (SlideAction.PREVIOUS, KeyStyle.PAGE): "Page Up",
    }
    return names[(action, style)]
