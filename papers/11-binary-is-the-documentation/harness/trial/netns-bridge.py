#!/usr/bin/env python3
"""
Minimal bidirectional socket bridge for airgapped `unshare --net` trial sandboxes.

Modes:
  host  <unix_sock> <dest_host> <dest_port>  : listens on Unix socket in root netns,
                                               connects to controller over Fly 6PN.
  guest <listen_port> <unix_sock>            : listens on 127.0.0.1:<listen_port> inside
                                               airgapped netns, connects to Unix socket.
"""

from __future__ import annotations

import os
import socket
import sys
import threading


def pipe(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            data = src.recv(16384)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def bridge(a: socket.socket, b: socket.socket) -> None:
    t1 = threading.Thread(target=pipe, args=(a, b), daemon=True)
    t2 = threading.Thread(target=pipe, args=(b, a), daemon=True)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    try:
        a.close()
    except OSError:
        pass
    try:
        b.close()
    except OSError:
        pass


def run_host(sock_path: str, dest_host: str, dest_port: int) -> None:
    os.makedirs(os.path.dirname(sock_path), exist_ok=True)
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    os.chmod(sock_path, 0o666)
    srv.listen(64)

    def handle(client: socket.socket) -> None:
        try:
            upstream = socket.create_connection((dest_host, dest_port), timeout=30)
            upstream.settimeout(None)
        except OSError:
            client.close()
            return
        bridge(client, upstream)

    while True:
        conn, _ = srv.accept()
        threading.Thread(target=handle, args=(conn,), daemon=True).start()


def run_guest(listen_port: int, sock_path: str) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", listen_port))
    srv.listen(64)

    def handle(client: socket.socket) -> None:
        try:
            upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            upstream.connect(sock_path)
        except OSError:
            client.close()
            return
        bridge(client, upstream)

    while True:
        conn, _ = srv.accept()
        threading.Thread(target=handle, args=(conn,), daemon=True).start()


def main() -> int:
    mode = sys.argv[1]
    if mode == "host":
        run_host(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif mode == "guest":
        run_guest(int(sys.argv[2]), sys.argv[3])
    else:
        sys.stderr.write(f"unknown mode: {mode}\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
