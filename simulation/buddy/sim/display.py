"""Live Tk window for the composed frame; forwards key presses (for in-window fake perception)."""

from __future__ import annotations

import tkinter as tk

from PIL import Image, ImageTk


class LiveWindow:
    def __init__(self, title: str = "SO-101 buddy", scale: float = 0.75):
        self.root = tk.Tk()
        self.root.title(title)
        self.label = tk.Label(self.root, bg="black")
        self.label.pack()
        self.scale = scale
        self.keys: list[str] = []
        self.closed = False
        self.root.bind("<Key>", lambda e: self.keys.append(e.char.lower()) if e.char else None)
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self._photo = None

    def _close(self):
        self.closed = True
        self.root.destroy()

    def show(self, img: Image.Image) -> list[str]:
        """Display a frame, pump Tk events, return keys pressed since the last call."""
        if self.closed:
            return []
        if self.scale != 1.0:
            img = img.resize((int(img.width * self.scale), int(img.height * self.scale)))
        self._photo = ImageTk.PhotoImage(img)
        self.label.configure(image=self._photo)
        self.root.update()
        keys, self.keys = self.keys, []
        return keys
