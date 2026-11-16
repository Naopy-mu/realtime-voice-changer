import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import windows_audio


class ComApartmentTests(TestCase):
    def test_success_and_already_initialized_balance_on_calling_thread(self):
        for result in (0, 1):
            release = Mock()
            with patch.object(windows_audio.os, 'name', 'nt'), patch.object(windows_audio, '_initialize_com', return_value=(result, release)):
                with windows_audio.com_apartment():
                    release.assert_not_called()
            release.assert_called_once_with()

    def test_existing_sta_is_preserved(self):
        release = Mock()
        with patch.object(windows_audio.os, 'name', 'nt'), patch.object(windows_audio, '_initialize_com', return_value=(0x80010106, release)):
            with windows_audio.com_apartment():
                pass
        release.assert_not_called()

    def test_exception_still_balances_com(self):
        release = Mock()
        with patch.object(windows_audio.os, 'name', 'nt'), patch.object(windows_audio, '_initialize_com', return_value=(0, release)):
            with self.assertRaisesRegex(RuntimeError, 'startup failed'):
                with windows_audio.com_apartment():
                    raise RuntimeError('startup failed')
        release.assert_called_once_with()

    def test_failed_initialization_does_not_enter_audio_code(self):
        release = Mock()
        entered = Mock()
        with patch.object(windows_audio.os, 'name', 'nt'), patch.object(windows_audio, '_initialize_com', return_value=(0x8007000E, release)):
            with self.assertRaisesRegex(OSError, '8007000E'):
                with windows_audio.com_apartment():
                    entered()
        entered.assert_not_called()
        release.assert_not_called()
