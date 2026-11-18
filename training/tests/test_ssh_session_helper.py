"""Offline checks: these fakes never open a socket or request credentials."""
from contextlib import redirect_stdout
import errno
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "toolkit"))
import ssh_session_helper as helper


class Channel:
    def __init__(self, stdout=(), stderr=(), finished=True):
        self.out, self.err = list(stdout), list(stderr)
        self.finished, self.closed, self.input = finished, False, bytearray()

    def settimeout(self, timeout):
        self.timeout = timeout

    def exec_command(self, command):
        self.command = command

    def recv_ready(self):
        return bool(self.out)

    def recv_stderr_ready(self):
        return bool(self.err)

    def recv(self, count):
        return self.out.pop(0)

    def recv_stderr(self, count):
        return self.err.pop(0)

    def exit_status_ready(self):
        return self.finished and not self.out and not self.err

    def recv_exit_status(self):
        return 7

    def send_ready(self):
        return True

    def send(self, chunk):
        self.input.extend(chunk)
        return len(chunk)

    def shutdown_write(self):
        pass

    def close(self):
        self.closed = True


class SSHSessionHelperTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=helper.TRAINING_ROOT / "reports")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.patch = mock.patch.object(helper, "TRAINING_ROOT", self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def args(self):
        return SimpleNamespace(session_dir=str(self.root / "reports" / "ssh-sessions" / str(uuid.uuid4())),
                               host="gpu04.ced.cei.uec.ac.jp", user="s2411607", port=22,
                               known_hosts="C:/Users/naopy/.ssh/known_hosts")

    def module(self, client):
        class AuthenticationException(Exception):
            pass

        class BadHostKeyException(Exception):
            pass

        return SimpleNamespace(SSHClient=mock.Mock(return_value=client), RejectPolicy=mock.Mock(),
                               AuthenticationException=AuthenticationException,
                               BadHostKeyException=BadHostKeyException)

    def test_password_failure_is_sanitized_without_retry(self):
        args, client, secret = self.args(), mock.Mock(), "PRIVATE-PASSWORD-do-not-log"
        module = self.module(client)
        client.connect.side_effect = module.AuthenticationException(secret)
        console = io.StringIO()
        with mock.patch.object(helper.sys.stdin, "isatty", return_value=True), \
                mock.patch.object(helper.getpass, "getpass", return_value=secret) as prompt, \
                redirect_stdout(console):
            self.assertEqual(helper.run(args, module), 1)
        state = json.loads((Path(args.session_dir) / "state.json").read_text())
        self.assertEqual(state["reason"], "authentication_failed")
        self.assertEqual(state["phase"], "failed")
        self.assertNotIn(secret, console.getvalue())
        for path in Path(args.session_dir).rglob("*"):
            if path.is_file():
                self.assertNotIn(secret, path.read_text())
        prompt.assert_called_once()
        client.connect.assert_called_once()
        client.close.assert_called_once()

    def test_strict_known_hosts_password_only_and_serial_close(self):
        args, client = self.args(), mock.Mock()
        requests = Path(args.session_dir) / "requests"
        requests.mkdir(parents=True)
        (requests / "0001.json").write_text('{"type":"close"}', encoding="utf-8")
        module = self.module(client)
        with mock.patch.object(helper.sys.stdin, "isatty", return_value=True), \
                mock.patch.object(helper.getpass, "getpass", return_value="test-secret"), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(helper.run(args, module), 0)
        client.load_host_keys.assert_called_once_with(args.known_hosts)
        client.set_missing_host_key_policy.assert_called_once_with(module.RejectPolicy.return_value)
        client.connect.assert_called_once_with(args.host, port=22, username=args.user,
                                              password="test-secret", allow_agent=False,
                                              look_for_keys=False, timeout=15,
                                              auth_timeout=30, banner_timeout=15)
        client.get_transport.return_value.set_keepalive.assert_called_once_with(30)
        self.assertEqual(json.loads((Path(args.session_dir) / "responses" / "0001.json").read_text()),
                         {"ok": True})
        self.assertEqual(json.loads((Path(args.session_dir) / "state.json").read_text())["phase"], "closed")

    def test_empty_password_cancels_before_connect(self):
        args, client = self.args(), mock.Mock()
        with mock.patch.object(helper.sys.stdin, "isatty", return_value=True), \
                mock.patch.object(helper.getpass, "getpass", return_value=""), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(helper.run(args, self.module(client)), 0)
        client.connect.assert_not_called()
        state = json.loads((Path(args.session_dir) / "state.json").read_text())
        self.assertEqual(state["reason"], "user_cancelled")

    def test_local_remote_and_reparse_path_guards(self):
        valid = self.root / "data.bin"
        self.assertEqual(helper.local_path(str(valid)), valid)
        for value in ("relative.txt", str(self.root.parent / "outside.bin"), str(valid) + "\n"):
            with self.assertRaises(ValueError):
                helper.local_path(value)
        for value in ("relative", "/home/../secret", "/home/./file", "/home/a\nfile", "/", "/home\\file"):
            with self.assertRaises(ValueError):
                helper.remote_path(value)
        self.assertEqual(helper.remote_path("/home/s2411607/private/file.bin"),
                         "/home/s2411607/private/file.bin")
        with mock.patch.object(Path, "lstat", return_value=SimpleNamespace(st_file_attributes=0x400, st_mode=0)):
            with self.assertRaises(ValueError):
                helper.no_links(valid)

    def test_transfer_refuses_existing_files_without_overwrite(self):
        source = self.root / "source.bin"
        source.write_bytes(b"private fixture")
        client, sftp = mock.Mock(), mock.MagicMock()
        client.open_sftp.return_value = sftp
        sftp.__enter__.return_value = sftp
        request = {"type": "upload", "local_path": str(source), "remote_path": "/home/user/file"}
        with self.assertRaisesRegex(ValueError, "remote_destination_exists"):
            helper.transfer(client, request)
        sftp.open.assert_not_called()
        client.reset_mock()
        with self.assertRaisesRegex(ValueError, "download_destination"):
            helper.transfer(client, {**request, "type": "download"})
        client.open_sftp.assert_not_called()
        sftp.remove.assert_not_called()
        sftp.unlink.assert_not_called()

    def test_upload_exclusive_partial_and_explicit_overwrite_extension(self):
        source = self.root / "source.bin"
        source.write_bytes(b"fixture")
        client, sftp = mock.Mock(), mock.MagicMock()
        client.open_sftp.return_value = sftp
        sftp.__enter__.return_value = sftp
        sftp.lstat.side_effect = FileNotFoundError(errno.ENOENT, "not found")
        request = {"type": "upload", "local_path": str(source), "remote_path": "/home/user/file"}
        with redirect_stdout(io.StringIO()):
            helper.transfer(client, request)
        partial, mode = sftp.open.call_args.args
        self.assertEqual(mode, "wx")
        self.assertTrue(partial.startswith("/home/user/file.partial-"))
        sftp.rename.assert_called_once_with(partial, "/home/user/file")
        sftp.posix_rename.assert_not_called()
        sftp.reset_mock()
        sftp.posix_rename.side_effect = OSError("extension unsupported")
        with redirect_stdout(io.StringIO()), self.assertRaises(OSError):
            helper.transfer(client, {**request, "overwrite": True})
        sftp.rename.assert_not_called()
        sftp.remove.assert_not_called()

    def test_execute_drains_both_streams_and_bounds_combined_output(self):
        channel, client = Channel([b"a" * 6, b"b" * 6], [b"error"], finished=False), mock.Mock()
        channel.exit_status_ready = lambda: not channel.out and not channel.err and bool(channel.input)
        client.get_transport.return_value.open_session.return_value = channel
        with mock.patch.object(helper, "MAX_OUTPUT", 10):
            result = helper.execute(client, {"command": "python3 -", "stdin": "print('x')"})
        self.assertEqual(len(result["stdout"]) + len(result["stderr"]), 10)
        self.assertTrue(result["truncated"])
        self.assertEqual(result["exit_code"], 7)
        self.assertFalse(result["timed_out"])
        self.assertEqual(channel.input, b"print('x')")
        self.assertTrue(channel.closed)

    def test_timeout_closes_channel_and_malformed_requests_do_not_execute(self):
        channel, client = Channel(finished=False), mock.Mock()
        client.get_transport.return_value.open_session.return_value = channel
        with mock.patch.object(helper.time, "monotonic", side_effect=[0, 0, 2]), \
                mock.patch.object(helper.time, "sleep"):
            result = helper.execute(client, {"command": "sleep 100", "timeout_seconds": 1})
        self.assertTrue(result["timed_out"])
        self.assertIsNone(result["exit_code"])
        self.assertTrue(channel.closed)
        channel.exec_command = mock.Mock(side_effect=OSError("acknowledgement timeout"))
        with mock.patch.object(helper.time, "monotonic", side_effect=[0, 2]):
            result = helper.execute(client, {"command": "sleep 100", "timeout_seconds": 1})
        self.assertTrue(result["timed_out"])
        request = self.root / "0001.json"
        for value in ('{broken', '[]', '{"type":"exec","command":"x","unknown":1}',
                      '{"type":"exec","command":"x","timeout_seconds":301}'):
            request.write_text(value)
            with mock.patch.object(helper, "execute", wraps=helper.execute) as execute:
                response, close = helper.process_request(client, request)
            self.assertEqual(response, {"ok": False, "reason": "invalid_request"})
            self.assertFalse(close)
        request.write_bytes(b" " * helper.MAX_REQUEST)
        self.assertEqual(helper.process_request(client, request)[0]["reason"], "invalid_request")


if __name__ == "__main__":
    unittest.main()
