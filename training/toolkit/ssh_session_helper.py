"""Visible, password-prompted SSH session with a local, temporary JSON queue.

No credentials are accepted in arguments or saved. This helper is launched in a
normal console so the account owner can enter their password with getpass.
"""
import argparse
import errno
import getpass
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
import threading
import time
import uuid

TRAINING_ROOT = Path(__file__).resolve().parents[1]
QUEUE_NAME = re.compile(r"[0-9]{4}\.json\Z")
MAX_REQUEST = 2 * 1024 * 1024
MAX_OUTPUT = 8 * 1024 * 1024


def no_links(path):
    """Reject symlinks, Windows junctions, and other reparse-point ancestors."""
    for item in (path, *path.parents):
        if item.is_symlink():
            raise ValueError("unsafe_path")
        try:
            if getattr(item.lstat(), "st_file_attributes", 0) & 0x400:
                raise ValueError("unsafe_path")
        except FileNotFoundError:
            pass


def local_path(value):
    if not isinstance(value, str) or any(c in value for c in "\0\r\n"):
        raise ValueError("invalid_local_path")
    path = Path(value)
    if not path.is_absolute():
        raise ValueError("absolute_local_path_required")
    no_links(path)
    path = path.resolve()
    path.relative_to(TRAINING_ROOT.resolve())
    return path


def remote_path(value):
    if (not isinstance(value, str) or not value.startswith("/") or value == "/"
            or any(ord(c) < 32 for c in value) or "\\" in value
            or any(p in (".", "..") for p in value.split("/"))):
        raise ValueError("invalid_remote_path")
    return str(PurePosixPath(value))


def atomic_json(path, value):
    no_links(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".state-", suffix=".partial", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, ensure_ascii=True)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        no_links(path)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def execute(client, request):
    command = request.get("command")
    stdin = request.get("stdin", "")
    timeout = request.get("timeout_seconds", 60)
    if (not isinstance(command, str) or not command or "\0" in command
            or not isinstance(stdin, str) or isinstance(timeout, bool)
            or not isinstance(timeout, (int, float)) or not math.isfinite(timeout)
            or not 0 < timeout <= 300):
        raise ValueError("invalid_exec_request")
    channel = client.get_transport().open_session(timeout=timeout)
    output, errors, recorded, truncated = [], [], 0, False
    deadline = time.monotonic() + timeout
    pending, sent, input_closed = stdin.encode("utf-8"), 0, False
    timed_out, exit_code = False, None
    # Paramiko's exec-request acknowledgement can also block; settimeout alone
    # does not bound that wait. Closing the channel releases its internal event.
    watchdog = threading.Timer(timeout, channel.close)
    watchdog.daemon = True
    watchdog.start()
    try:
        channel.settimeout(min(1, timeout))
        channel.exec_command(command)
        while True:
            if time.monotonic() >= deadline:
                timed_out = True
                break
            progress = False
            for ready, receive, collection in ((channel.recv_ready, channel.recv, output),
                                               (channel.recv_stderr_ready, channel.recv_stderr, errors)):
                if ready():
                    chunk = receive(65536)
                    room = max(0, MAX_OUTPUT - recorded)
                    collection.append(chunk[:room]) if room else None
                    recorded += min(room, len(chunk))
                    truncated |= len(chunk) > room
                    progress = True
            if channel.exit_status_ready() and not channel.recv_ready() and not channel.recv_stderr_ready():
                exit_code = channel.recv_exit_status()
                break
            if sent < len(pending) and channel.send_ready():
                sent += channel.send(pending[sent:sent + 65536])
                progress = True
            if sent == len(pending) and not input_closed:
                channel.shutdown_write()
                input_closed = True
            if not progress:
                time.sleep(0.02)
    except Exception:
        if time.monotonic() < deadline:
            raise
        timed_out = True
    finally:
        watchdog.cancel()
        channel.close()
    return {"exit_code": exit_code, "timed_out": timed_out, "truncated": truncated,
            "stdout": b"".join(output).decode("utf-8", "replace"),
            "stderr": b"".join(errors).decode("utf-8", "replace")}


def transfer(client, request):
    local = local_path(request.get("local_path"))
    remote = remote_path(request.get("remote_path"))
    overwrite = request.get("overwrite", False)
    if type(overwrite) is not bool:
        raise ValueError("invalid_overwrite")
    upload = request["type"] == "upload"
    if upload and not local.is_file():
        raise ValueError("upload_file_required")
    if not upload and (not local.parent.is_dir() or (local.exists() and not overwrite)):
        raise ValueError("download_destination_exists_or_parent_missing")
    with client.open_sftp() as sftp:
        sftp.get_channel().settimeout(300)
        if upload:
            try:
                sftp.lstat(remote)
            except OSError as error:
                if error.errno != errno.ENOENT:
                    raise
            else:
                if not overwrite:
                    raise ValueError("remote_destination_exists")
        last_report = [0.0]

        def progress(sent, total):
            if time.monotonic() - last_report[0] >= 10 or sent == total:
                print(f"Transfer: {sent}/{total} bytes", flush=True)
                last_report[0] = time.monotonic()

        if upload:
            partial = remote + ".partial-" + uuid.uuid4().hex
            # Exclusive creation prevents accidentally replacing even a partial file.
            with sftp.open(partial, "wx") as destination, local.open("rb") as source:
                sent, total = 0, local.stat().st_size
                while chunk := source.read(1024 * 1024):
                    destination.write(chunk)
                    sent += len(chunk)
                    progress(sent, total)
            if overwrite:
                sftp.posix_rename(partial, remote)
            else:
                sftp.rename(partial, remote)
        else:
            partial = local.with_name(local.name + ".partial-" + uuid.uuid4().hex)
            # Create exclusively before handing the stream to Paramiko.
            with partial.open("xb") as destination:
                sftp.getfo(remote, destination, callback=progress)
                destination.flush()
                os.fsync(destination.fileno())
            no_links(local)
            if overwrite:
                os.replace(partial, local)
            else:
                # Atomic no-replace publication also works on POSIX systems.
                os.link(partial, local)
                partial.unlink()
    return {"local_path": str(local), "remote_path": remote, "bytes": local.stat().st_size}


def process_request(client, path):
    try:
        no_links(path)
        with path.open("rb") as stream:
            raw = stream.read(MAX_REQUEST)
        if len(raw) >= MAX_REQUEST:
            raise ValueError("request_too_large")
        request = json.loads(raw.decode("utf-8"))
        if not isinstance(request, dict):
            raise ValueError("invalid_request")
        kind = request.get("type")
        allowed = {"exec": {"type", "command", "stdin", "timeout_seconds"},
                   "upload": {"type", "local_path", "remote_path", "overwrite"},
                   "download": {"type", "local_path", "remote_path", "overwrite"}, "close": {"type"}}
        if kind not in allowed or request.keys() - allowed[kind]:
            raise ValueError("invalid_request")
        result = execute(client, request) if kind == "exec" else (
            transfer(client, request) if kind in ("upload", "download") else {})
        return {"ok": True, **result}, kind == "close"
    except (ValueError, TypeError, UnicodeError):
        return {"ok": False, "reason": "invalid_request"}, False
    except Exception:
        # Never serialize exception text: authentication/server errors may contain secrets.
        return {"ok": False, "reason": "operation_failed"}, False


def run(args, paramiko_module=None):
    session = local_path(args.session_dir)
    sessions = TRAINING_ROOT.resolve() / "reports" / "ssh-sessions"
    if session.parent != sessions or str(uuid.UUID(session.name)) != session.name:
        raise ValueError("invalid_session_directory")
    for directory in (session, session / "requests", session / "responses"):
        no_links(directory)
        directory.mkdir(parents=True, exist_ok=True)
    state = {"host": args.host, "user": args.user}

    def phase(name, reason=None):
        atomic_json(session / "state.json", {**state, "phase": name, **({"reason": reason} if reason else {})})

    phase("starting")
    client = None
    try:
        if paramiko_module is None:
            import paramiko as paramiko_module
        client = paramiko_module.SSHClient()
        client.load_host_keys(args.known_hosts)
        client.set_missing_host_key_policy(paramiko_module.RejectPolicy())
        if not sys.stdin.isatty():
            phase("failed", "interactive_console_required")
            return 1
        phase("awaiting_password")
        print(f"Temporary SSH helper: {args.user}@{args.host}:{args.port}", flush=True)
        password = getpass.getpass("University SSH password (not saved): ")
        try:
            if not password:
                phase("closed", "user_cancelled")
                return 0
            client.connect(args.host, port=args.port, username=args.user, password=password,
                           allow_agent=False, look_for_keys=False, timeout=15,
                           auth_timeout=30, banner_timeout=15)
        finally:
            password = None
        client.get_transport().set_keepalive(30)
        phase("connected")
        print("SSH connected. This visible helper holds the session open; Ctrl+C closes it. "
              "It closes after one hour without a request. Command timeouts close the SSH "
              "channel; they do not guarantee the remote process stops.", flush=True)
        active = time.monotonic()
        while time.monotonic() - active < 3600:
            if not client.get_transport().is_active():
                phase("failed", "connection_lost")
                return 1
            no_links(session / "requests")
            for request in sorted((session / "requests").iterdir()):
                if not QUEUE_NAME.fullmatch(request.name):
                    continue
                response = session / "responses" / request.name
                no_links(response)
                if response.exists():
                    continue
                result, close = process_request(client, request)
                atomic_json(response, result)
                active = time.monotonic()
                if close:
                    phase("closed", "requested")
                    return 0
            time.sleep(0.2)
        phase("closed", "idle_timeout")
        return 0
    except KeyboardInterrupt:
        phase("closed", "user_closed")
        return 0
    except Exception as error:
        authentication = getattr(paramiko_module, "AuthenticationException", ())
        host_key = getattr(paramiko_module, "BadHostKeyException", ())
        reason = ("authentication_failed" if isinstance(error, authentication) else
                  "host_key_mismatch" if isinstance(error, host_key) else "connection_or_helper_failed")
        phase("failed", reason)
        print(f"SSH helper stopped: {reason}. No automatic password retry.", flush=True)
        return 1
    finally:
        if client is not None:
            client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", required=True)
    parser.add_argument("--host", required=True, choices=["gpu04.ced.cei.uec.ac.jp"])
    parser.add_argument("--user", required=True, choices=["s2411607"])
    parser.add_argument("--port", type=int, choices=[22], default=22)
    parser.add_argument("--known-hosts", required=True)
    try:
        return run(parser.parse_args())
    except Exception:
        print("SSH helper stopped: invalid or unavailable session directory.", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
