"""Read-aloud ruby layout checks; no audio or visible application is opened."""
from __future__ import annotations

from pathlib import Path
import sys
import tkinter as tk
import unittest

RECORDER = Path(__file__).resolve().parents[1] / 'recorder'
sys.path.insert(0, str(RECORDER))
from ruby_data import load_ruby_prompts
from ruby_view import RubyPromptView, layout_ruby_cells, text_cells


class RubyLayoutTests(unittest.TestCase):
    def test_wrapping_preserves_original_words_readings_and_punctuation(self):
        spans = [('今日は', None), ('東京', 'とうきょう'), ('へ行きます。', None)]
        rows = layout_ruby_cells(spans, lambda text: len(text) * 12,
                                 lambda text: len(text) * 7, 80)
        cells = [cell for row in rows for cell in row]
        self.assertGreater(len(rows), 1)
        self.assertEqual(''.join(cell['base'] for cell in cells), '今日は東京へ行きます。')
        self.assertEqual([(cell['base'], cell['ruby']) for cell in cells if cell['ruby']], [('東京', 'とうきょう')])
        self.assertTrue(all(cell['x'] + cell['width'] <= 80 for cell in cells))
        self.assertEqual(text_cells('か\u3099。'), ['か\u3099', '。'])

    def test_hidden_tk_readings_are_above_kanji_and_width_changes_wrap(self):
        root = tk.Tk()
        root.withdraw()
        try:
            view = RubyPromptView(root)
            view.pack(fill='both', expand=True)
            spans = [('東京', 'とうきょう'), ('の', None), ('図書館', 'としょかん'),
                     ('で本を読みます。' * 4, None)]
            view.set_spans(spans)
            root.update_idletasks()
            narrow = view._draw(width=300)
            for item in view.find_withtag('ruby'):
                tags = view.gettags(item)
                same_cell = [candidate for candidate in view.find_withtag(tags[1])
                             if 'base' in view.gettags(candidate)]
                self.assertEqual(len(same_cell), 1)
                self.assertLessEqual(view.bbox(item)[3], view.bbox(same_cell[0])[1])
            wide = view._draw(width=820)
            self.assertGreater(len(narrow), len(wide))
            self.assertFalse(root.winfo_ismapped())
        finally:
            root.destroy()

    def test_all_official_ruby_fits_minimum_width_at_high_dpi(self):
        root = tk.Tk()
        root.withdraw()
        try:
            # This changes only this hidden test interpreter's font scaling.
            root.tk.call('tk', 'scaling', 2.)
            view = RubyPromptView(root)
            view.pack(fill='both', expand=True)
            prompts = load_ruby_prompts(RECORDER)
            self.assertEqual(len(prompts), 424)
            for clip_id, spans in prompts.items():
                view.set_spans(spans)
                rows = view._draw(width=820)
                for row in rows:
                    for cell in row:
                        self.assertLessEqual(cell['x'] + cell['width'], 800, clip_id)
                bounds = view.bbox('all')
                if bounds:
                    self.assertGreaterEqual(bounds[0], 0, clip_id)
                    self.assertLessEqual(bounds[2], 820, clip_id)
            self.assertFalse(root.winfo_ismapped())
        finally:
            root.destroy()


if __name__ == '__main__':
    unittest.main()
