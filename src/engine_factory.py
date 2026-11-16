"""Select a neural converter; no engine failure ever falls back to raw audio."""


def create_engine(settings, chunk_factor):
    kind=settings.get('engine_type','llvc')
    if kind=='beatrice':
        from engine_beatrice import BeatriceEngine
        return BeatriceEngine(settings,chunk_factor=chunk_factor)
    if kind=='llvc':
        from engine import LLVCEngine
        result=LLVCEngine(settings['model_dir'],chunk_factor=chunk_factor,threads=1)
        result.engine_name='LLVC（初期モデル・16kHz）'
        return result
    raise ValueError('変換方式を選択してください。')
