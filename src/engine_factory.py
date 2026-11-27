"""Select a neural converter; no engine failure ever falls back to raw audio."""

from pathlib import Path


def create_engine(settings, chunk_factor):
    kind=settings.get('engine_type','llvc')
    if kind=='beatrice':
        from engine_beatrice import BeatriceEngine
        mode=settings.get('clarity_mode','off')
        if mode not in ('off','balanced','strong'):
            raise ValueError('サー音の抑制を選択してください。')
        keyboard_suppression = settings.get('keyboard_suppression') is True
        vocal_fry_suppression = settings.get('vocal_fry_suppression') is True
        soften_treble = settings.get('soften_treble') is True
        result=BeatriceEngine(settings,chunk_factor=chunk_factor)
        if mode!='off' or keyboard_suppression or vocal_fry_suppression or soften_treble:
            from noise_suppression import EnhancedEngine
            profile_dir=settings.get('beatrice_app_dir')
            filter_models=Path(profile_dir)/'models/enhancement/DeepFilterNet3_ll' if profile_dir else None
            result=EnhancedEngine(result, mode, keyboard_suppression=keyboard_suppression,
                                  vocal_fry_suppression=vocal_fry_suppression,
                                  soften_treble=soften_treble, filter_models=filter_models)
        return result
    if kind=='llvc':
        from engine import LLVCEngine
        result=LLVCEngine(settings['model_dir'],chunk_factor=chunk_factor,threads=1)
        result.engine_name='LLVC（初期モデル・16kHz）'
        return result
    raise ValueError('変換方式を選択してください。')
