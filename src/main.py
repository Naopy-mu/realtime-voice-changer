"""GUI entry point and local reproducible diagnostics."""
from __future__ import annotations
import argparse
import multiprocessing
import sys
from pathlib import Path


def main():
    from settings import app_dir
    parser = argparse.ArgumentParser(description='こえスイッチ / LLVC CPU')
    parser.add_argument('--devices', action='store_true')
    parser.add_argument('--gui-smoke', action='store_true', help='Initialize and close hidden GUI without starting audio')
    parser.add_argument('--gui-live-test', action='store_true', help='Test saved devices through actual GUI start/stop threads with output gains zero')
    parser.add_argument('--with-voice-diagnostic', action='store_true', help='Include the real GUI diagnostic countdown in --gui-live-test')
    parser.add_argument('--enhancement-check', action='store_true', help='Run the bundled noise suppressor on generated audio; no microphone or speaker')
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--convert', type=Path)
    parser.add_argument('--capture', type=int, metavar='DEVICE_ID')
    parser.add_argument('--profile-input', type=int, metavar='DEVICE_ID', help='Measure microphone levels and pitch without saving audio or playing output')
    parser.add_argument('--seconds', type=float, default=8)
    parser.add_argument('--live-test', nargs=3, type=int, metavar=('MIC','CALL','MONITOR'))
    parser.add_argument('--model-dir', type=Path, default=app_dir()/'models')
    parser.add_argument('--output', type=Path, default=app_dir()/'artifacts'/'converted.wav')
    parser.add_argument('--report', type=Path, default=app_dir()/'artifacts'/'diagnostics.json')
    args = parser.parse_args()
    if args.with_voice_diagnostic and not args.gui_live_test:
        parser.error('--with-voice-diagnostic requires --gui-live-test')
    if args.profile_input is not None:
        from input_profile import profile_input
        from diagnostics import write_json
        try:
            write_json(args.report, profile_input(args.profile_input, args.seconds))
        except Exception as exc:
            write_json(args.report, {'error': str(exc)})
            raise
        return 0
    if args.enhancement_check:
        from diagnostics import enhancement_check, write_json
        try:
            write_json(args.report, enhancement_check())
        except Exception as exc:
            write_json(args.report, {'error': str(exc)})
            raise
        return 0
    if args.gui_live_test:
        from diagnostics import gui_live_test, write_json
        try:
            result = gui_live_test(with_voice_diagnostic=args.with_voice_diagnostic)
            write_json(args.report, result)
        except Exception as exc:
            write_json(args.report, {'error': str(exc)})
            raise
        return 0
    if args.gui_smoke:
        import tkinter as tk
        from gui import VoiceChangerWindow
        from diagnostics import write_json
        root = tk.Tk()
        root.withdraw()
        window = VoiceChangerWindow(root)
        # Smoke check must not modify the person's saved preferences.
        window._persist = lambda: None
        root.after(1000, window.close)
        root.mainloop()
        write_json(args.report, {'gui_initialized': True, 'gui_closed': True, 'audio_started': False})
        return 0
    if args.devices or args.benchmark or args.convert or args.capture is not None or args.live_test:
        from diagnostics import write_json, benchmark, convert_file, capture_convert, live_test
        try:
            if args.devices:
                from audio import enumerate_devices
                result = enumerate_devices()
            elif args.benchmark:
                result = benchmark(args.model_dir)
            elif args.convert:
                result = convert_file(args.model_dir, args.convert, args.output)
            elif args.capture is not None:
                result = capture_convert(args.model_dir,args.capture,args.output,args.seconds)
            else:
                result = live_test(args.model_dir,*args.live_test)
            write_json(args.report,result)
            if sys.stdout:
                import json
                print(json.dumps(result,ensure_ascii=False,indent=2))
            return 0
        except Exception as exc:
            write_json(args.report,{'error': str(exc)})
            raise
    from gui import run_gui
    run_gui()
    return 0


if __name__ == '__main__':
    multiprocessing.freeze_support()
    # Keep frozen GUI errors available to the user, including native DLL import failures.
    from settings import app_dir
    (app_dir()/'logs').mkdir(exist_ok=True)
    if getattr(sys,'frozen',False):
        sys.stderr = open(app_dir()/'logs'/'error.log','a',encoding='utf-8',buffering=1)
    try:
        raise SystemExit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        if len(sys.argv)==1:
            import tkinter as tk
            from tkinter import messagebox
            root=tk.Tk(); root.withdraw()
            messagebox.showerror('起動できませんでした','logs/error.log を確認してください。\n'+traceback.format_exc()[-1800:])
            root.destroy()
        raise SystemExit(1)
