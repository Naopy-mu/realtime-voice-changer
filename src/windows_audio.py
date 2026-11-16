"""Initialize COM on every application thread that calls the Windows audio API.

PortAudio initializes its own threads, but cannot initialize threads created by
our GUI. WASAPI stream startup marshals COM interfaces on the calling thread.
"""
from contextlib import contextmanager
from functools import wraps
import os


def _initialize_com():
    import ctypes
    library = ctypes.WinDLL('ole32')
    library.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    library.CoInitializeEx.restype = ctypes.c_long
    library.CoUninitialize.argtypes = []
    library.CoUninitialize.restype = None
    result = library.CoInitializeEx(None, 0)  # COINIT_MULTITHREADED
    return int(result) & 0xFFFFFFFF, library.CoUninitialize


@contextmanager
def com_apartment():
    if os.name != 'nt':
        yield
        return
    result, uninitialize = _initialize_com()
    # An existing STA is already initialized. Do not change or uninitialize it.
    if result not in (0, 1, 0x80010106):  # S_OK, S_FALSE, RPC_E_CHANGED_MODE
        raise OSError(f'Windows音声APIを初期化できません (COM HRESULT 0x{result:08X})')
    try:
        yield
    finally:
        if result in (0, 1):
            uninitialize()


def with_com(function):
    @wraps(function)
    def call(*args, **kwargs):
        with com_apartment():
            return function(*args, **kwargs)
    return call
