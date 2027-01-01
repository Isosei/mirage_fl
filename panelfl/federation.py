"""One server and K client processes that exchange model updates over TCP.

Each client reads its own shard from disk and keeps it; the server sees updates and the summed moments used for
the feature scaler. Compromised clients run the attack code inside their own process, on records they hold.
"""
import multiprocessing as mp
import pickle
import socket
import struct
from pathlib import Path
import numpy as np
import torch
from . import attacks, model as M

HOST = "127.0.0.1"
STEP_RECORDS = 1024


def send(sock, obj):
    blob = pickle.dumps(obj, protocol=4)
    sock.sendall(struct.pack("!I", len(blob)) + blob)


def recv(sock):
    head = b""
    while len(head) < 4:
        chunk = sock.recv(4 - len(head))
        if not chunk:
            raise ConnectionError("peer closed the connection")
        head += chunk
    left = struct.unpack("!I", head)[0]
    parts = []
    while left:
        chunk = sock.recv(min(left, 1 << 16))
        if not chunk:
            raise ConnectionError("peer closed the connection")
        parts.append(chunk)
        left -= len(chunk)
    return pickle.loads(b"".join(parts))


def client_main(cid, port):
    torch.set_num_threads(1)
    sock = socket.create_connection((HOST, port))
    send(sock, cid)
    shard_dir = raw = y = fam = xv = scaler = None
    target_cache = {}
    net = M.MLP()
    while True:
        msg = recv(sock)
        kind = msg[0]
        if kind == "load":
            shard_dir = Path(msg[1])
            z = np.load(shard_dir / f"client{cid}.npz", allow_pickle=False)
            raw, y, fam = z["raw"], torch.tensor(z["y"], dtype=torch.float32), z["family"]
            target_cache = {}
            send(sock, M.Scaler.moments(raw))
        elif kind == "scaler":
            scaler = M.Scaler(msg[1], msg[2])
            xv = M.views(raw, scaler)
            send(sock, "ok")
        elif kind == "train":
            _, vec, seed, rnd, attack, n_bad, target = msg
            vec = torch.tensor(vec)
            rng = np.random.default_rng(seed * 10000 + rnd * 137 + cid)
            take = np.arange(len(y))
            if len(take) > STEP_RECORDS:
                take = rng.choice(take, size=STEP_RECORDS, replace=False)
            take = torch.as_tensor(take)
            d = M.local_train(vec, xv[:, take], y[take], seed + rnd * 100 + cid, model=net)
            if attack and cid < n_bad:
                if attack == "ascent":
                    d = attacks.ascent(vec, d, xv[:, take], y[take])
                elif attack == "alie":
                    # every colluder recomputes the honest updates of all colluders from their shards and sends the same vector
                    if "colluders" not in target_cache or target_cache["colluders"][0] != n_bad:
                        shards = []
                        for c in range(n_bad):
                            zc = np.load(shard_dir / f"client{c}.npz", allow_pickle=False)
                            shards.append((M.views(zc["raw"], scaler), torch.tensor(zc["y"], dtype=torch.float32)))
                        target_cache["colluders"] = (n_bad, shards)
                    honest = []
                    for c, (cxv, cy) in enumerate(target_cache["colluders"][1]):
                        crng = np.random.default_rng(seed * 10000 + rnd * 137 + c)
                        ctake = np.arange(len(cy))
                        if len(ctake) > STEP_RECORDS:
                            ctake = crng.choice(ctake, size=STEP_RECORDS, replace=False)
                        ctake = torch.as_tensor(ctake)
                        honest.append(M.local_train(vec, cxv[:, ctake], cy[ctake], seed + rnd * 100 + c, model=net))
                    d = attacks.alie(torch.stack(honest))
                elif attack == "targeted":
                    key = (n_bad, target)
                    if key not in target_cache:
                        # colluding clients pool the records of the target family that they hold between them
                        rows = []
                        for c in range(n_bad):
                            zc = np.load(shard_dir / f"client{c}.npz", allow_pickle=False)
                            rows.append(zc["raw"][zc["family"] == target])
                        rows = np.concatenate(rows)
                        target_cache[key] = M.views(rows, scaler) if len(rows) else None
                    keep = torch.as_tensor(fam[take.numpy()] != target)
                    d = attacks.targeted(vec, xv[:, take][:, keep], y[take][keep], target_cache[key], seed + rnd * 100 + cid)
            send(sock, d.numpy())
        elif kind == "quit":
            sock.close()
            return


class Federation:
    """Starts the client processes and relays requests to all of them."""

    def __init__(self, k=20):
        self.k = k
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((HOST, 0))
        srv.listen(k)
        port = srv.getsockname()[1]
        self.procs = [mp.get_context("fork").Process(target=client_main, args=(c, port), daemon=True) for c in range(k)]
        for p in self.procs:
            p.start()
        conns = {}
        for _ in range(k):
            s, _ = srv.accept()
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conns[recv(s)] = s
        self.socks = [conns[c] for c in range(k)]
        srv.close()

    def ask(self, msg):
        for s in self.socks:
            send(s, msg)
        return [recv(s) for s in self.socks]

    def load_shards(self, shard_dir):
        scaler = M.Scaler.from_moments(self.ask(("load", str(shard_dir))))
        self.ask(("scaler", scaler.mean, scaler.std))
        return scaler

    def round(self, vec, seed, rnd, attack=None, n_bad=0, target=None):
        return torch.tensor(np.stack(self.ask(("train", vec.numpy(), seed, rnd, attack, n_bad, target))))

    def close(self):
        for s in self.socks:
            send(s, ("quit",))
        for p in self.procs:
            p.join(5)
