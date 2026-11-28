"""Owned loopback cluster configurations using this repository's test identities."""
import hashlib
import json
import os
from pathlib import Path
import socket


def prepare(root, destination, threads, placement):
    if threads < 2 or threads % 2:
        raise ValueError("two-endpoint clusters require an even total thread budget")
    fixtures = Path(root) / "crates/radix-device-cluster/tests/fixtures"
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    job, session = list(os.urandom(16)), list(os.urandom(16))
    incarnations = [list(os.urandom(16)) for _ in range(3)]
    endpoints = []
    sockets = []
    for _ in range(2):
        bound = socket.socket()
        bound.bind(("127.0.0.1", 0))
        sockets.append(bound)
        endpoints.append(f"127.0.0.1:{bound.getsockname()[1]}")
    names = ["coordinator", "worker", "worker2"]

    def identity(name):
        return {"certificate": str(fixtures / f"{name}.cert.der"),
                "key": str(fixtures / f"{name}.key.der"),
                "ca": str(fixtures / "ca.cert.der")}

    members = [{"worker": i, "incarnation": incarnations[i],
                "endpoint": "" if i == 0 else endpoints[i - 1],
                "certificate_sha256": list(hashlib.sha256(
                    (fixtures / f"{name}.cert.der").read_bytes()).digest())}
               for i, name in enumerate(names)]
    workers = [{"job": job, "session": session, "worker": i + 1,
                "incarnation": incarnations[i + 1], "endpoint": endpoints[i],
                "partitions": [{"id": i, "threads": threads // 2, "budget_bytes": 1024**3}],
                "identity": identity(names[i + 1]), "members": members,
                "allow_non_loopback": False, "timeout_ms": 30000}
               for i in range(2)]
    config = {"coordinator": identity("coordinator"), "workers": workers,
              "local": placement == "private-local", "spawn_local": placement == "private-process"}
    path = destination / "cluster.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    for bound in sockets:
        bound.close()
    return path
