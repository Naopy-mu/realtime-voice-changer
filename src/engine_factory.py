"""Select a neural converter; no engine failure ever falls back to raw audio."""


def create_engine(settings, chunk_factor):
    kind=settings.get('engine_type','llvc')
    if kind=='beatrice':
        from engine_beatrice import BeatriceEngine
        result=BeatriceEngine(settings,chunk_factor=chunk_factor)
        mode=settings.get('clarity_mode','off')
        if mode not in ('off','balanced','strong'):
            result.close()
            raise ValueError('サー音の抑制を選択してください。')
        if mode!='off':
            from noise_suppression import EnhancedEngine
            result=EnhancedEngine(result,mode)
        return result
    if kind=='llvc':
        from engine import LLVCEngine
        result=LLVCEngine(settings['model_dir'],chunk_factor=chunk_factor,threads=1)
        result.engine_name='LLVC（初期モデル・16kHz）'
        return result
    raise ValueError('変換方式を選択してください。')
