"""Only package the non-ASIO PortAudio backend used by this application."""
from pathlib import Path
from PyInstaller.utils.hooks import get_module_file_attribute

data_dir = Path(get_module_file_attribute('sounddevice')).parent / '_sounddevice_data' / 'portaudio-binaries'
destination = '_sounddevice_data/portaudio-binaries'
binaries = [(str(data_dir / 'libportaudio64bit.dll'), destination)]
datas = [(str(data_dir / 'README.md'), destination)]
