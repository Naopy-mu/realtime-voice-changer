"""Tk display of an original Japanese sentence with readings above kanji."""
from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont
import unicodedata


def text_cells(text):
    """Allow Japanese text to wrap while keeping combining marks attached."""
    cells = []
    for character in text:
        if cells and (unicodedata.combining(character) or '\ufe00' <= character <= '\ufe0f'):
            cells[-1] += character
        else:
            cells.append(character)
    return cells


def layout_ruby_cells(spans, base_measure, ruby_measure, available_width):
    """Return wrapped cells; annotated word groups always remain together."""
    maximum = max(1, available_width)
    rows = [[]]
    x = 0
    for base, reading in spans:
        if not base:
            continue
        # Plain text can wrap between Japanese characters. A reading belongs to
        # its complete original group; never invent character-level readings.
        groups = [(base, reading)] if reading else [(part, None) for part in text_cells(base)]
        for text, ruby in groups:
            if text == '\n':
                rows.append([])
                x = 0
                continue
            width = max(base_measure(text), ruby_measure(ruby) + 4 if ruby else 0, 1)
            if rows[-1] and x + width > maximum:
                rows.append([])
                x = 0
            rows[-1].append(dict(base=text, ruby=ruby, x=x, width=width))
            x += width
    return rows


class RubyPromptView(tk.Canvas):
    """Resizable read-aloud prompt, backed only by the official ruby text."""

    def __init__(self, master, **kwargs):
        kwargs.setdefault('background', '#f8fafc')
        kwargs.setdefault('highlightthickness', 0)
        kwargs.setdefault('width', 1)
        kwargs.setdefault('height', 90)
        super().__init__(master, **kwargs)
        self.base_font = tkfont.Font(root=self, family='Yu Gothic UI', size=18)
        self.ruby_font = tkfont.Font(root=self, family='Yu Gothic UI', size=10)
        self.spans = []
        self.padding = 10
        self._last_width = None
        self._draw_job = None
        self.bind('<Configure>', self._on_configure)
        self.bind('<Destroy>', self._on_destroy)

    def set_spans(self, spans):
        self.spans = [(str(base), str(reading) if reading else None) for base, reading in spans]
        self._schedule_draw()

    def _on_configure(self, event):
        if event.width != self._last_width:
            self._schedule_draw()

    def _on_destroy(self, event):
        if event.widget is self and self._draw_job is not None:
            self.after_cancel(self._draw_job)
            self._draw_job = None

    def _schedule_draw(self):
        if self._draw_job is None:
            self._draw_job = self.after_idle(self._draw)

    def _draw(self, width=None):
        self._draw_job = None
        actual_width = width if width is not None else self.winfo_width()
        if actual_width <= 1:
            # A not-yet-mapped widget receives its real width on Configure.
            actual_width = 760
        self._last_width = actual_width
        rows = layout_ruby_cells(self.spans, self.base_font.measure,
                                 self.ruby_font.measure, actual_width - self.padding * 2)
        ruby_height = self.ruby_font.metrics('linespace')
        base_height = self.base_font.metrics('linespace')
        row_height = ruby_height + base_height + 10
        self.delete('all')
        for row_index, row in enumerate(rows):
            y = self.padding + row_index * row_height
            for cell_index, cell in enumerate(row):
                center = self.padding + cell['x'] + cell['width'] / 2
                tag = f'row-{row_index}-cell-{cell_index}'
                if cell['ruby']:
                    self.create_text(center, y, text=cell['ruby'], anchor='n',
                                     font=self.ruby_font, fill='#38546c',
                                     tags=('ruby', tag))
                self.create_text(center, y + ruby_height + 2, text=cell['base'],
                                 anchor='n', font=self.base_font, fill='#162637',
                                 tags=('base', tag))
        height = self.padding * 2 + max(1, len(rows)) * row_height
        self.configure(height=height, scrollregion=(0, 0, actual_width, height))
        return rows
