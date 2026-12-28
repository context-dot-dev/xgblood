"""Authenticated loopback transport for local Python collective operations."""

import ctypes as c
import json
import secrets
import socket
import struct
import threading
from contextlib import ExitStack
from multiprocessing.connection import Connection, answer_challenge, deliver_challenge

import numpy as np

_TYPES = ("f2", "f4", "f8", "f16", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8")
_OPS = (np.maximum, np.minimum, np.add, np.bitwise_and, np.bitwise_or, np.bitwise_xor)
_HEADER = struct.Struct("!iiQ")
_CHUNK = 1024 * 1024


def _connect(sock, key, server):
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    pipe = Connection(sock.detach())
    try:
        if server:
            deliver_challenge(pipe, key)
        answer_challenge(pipe, key)
        if not server:
            deliver_challenge(pipe, key)
        return pipe
    except Exception:
        pipe.close()
        raise


class Tracker:
    def __init__(self, config):
        host = config.get("host") or "127.0.0.1"
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(f"Failed to bind socket on {host}: only loopback tracking is supported")
        self.count = config["n_workers"]
        if self.count < 1:
            raise ValueError("Invalid worker count")
        self.sort_by_task = config.get("sortby") == 1
        self.key = secrets.token_bytes(32)
        self.listener = socket.socket(socket.AF_INET6 if host == "::1" else socket.AF_INET)
        try:
            self.listener.bind((host, config.get("port", 0)))
            self.listener.listen(self.count)
            self.listener.settimeout(config.get("timeout") or 60)
        except OSError as exc:
            self.listener.close()
            raise ValueError(f"Failed to bind socket: {exc}") from exc
        self.error = None
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        try:
            with ExitStack() as stack:
                clients = []
                for _ in range(self.count):
                    sock, _ = self.listener.accept()
                    conn = stack.enter_context(_connect(sock, self.key, True))
                    clients.append((conn.recv_bytes(4096), conn))
                if self.sort_by_task:
                    clients.sort(key=lambda pair: pair[0])
                pipes = [worker for task, worker in clients]
                for rank, pipe in enumerate(pipes):
                    pipe.send_bytes(struct.pack("!II", rank, len(pipes)))
                while True:
                    headers = [pipe.recv_bytes(_HEADER.size) for pipe in pipes]
                    if len(set(headers)) != 1:
                        raise ValueError("Inconsistent collective calls")
                    if not headers[0]:
                        return
                    kind, op, size = _HEADER.unpack(headers[0])
                    if kind == -1:
                        if not 0 <= op < len(pipes):
                            raise ValueError("Invalid broadcast rank")
                        payload = pipes[op].recv_bytes(size)
                    else:
                        dtype = np.dtype(_TYPES[kind])
                        total = np.frombuffer(pipes[0].recv_bytes(size), dtype).copy()
                        for pipe in pipes[1:]:
                            _OPS[op](total, np.frombuffer(pipe.recv_bytes(size), dtype), out=total)
                        payload = total.tobytes()
                    if len(payload) != size:
                        raise ValueError("Unexpected payload length")
                    for pipe in pipes:
                        pipe.send_bytes(payload)
        except Exception as exc:
            self.error = exc


class CollectiveMixin:
    def XGTrackerCreate(self, args, out):
        self.register(Tracker(json.loads(self.text(args))), out)

    def XGTrackerRun(self, h, args):
        self.get(h).thread.start()

    def XGTrackerWorkerArgs(self, h, out):
        tracker = self.get(h)
        host, port = tracker.listener.getsockname()[:2]
        args = dict(dmlc_tracker_uri=host, dmlc_tracker_port=port, local_session=tracker.key.hex())
        self.write(out, self.keep(json.dumps(args).encode()), c.c_char_p)

    def XGTrackerWaitFor(self, h, args):
        tracker = self.get(h)
        tracker.thread.join(json.loads(self.text(args)).get("timeout") or None)
        if tracker.thread.is_alive():
            raise TimeoutError("Timeout waiting for the tracker")
        if tracker.error:
            raise tracker.error

    def XGTrackerFree(self, h):
        tracker = self.get(h)
        tracker.listener.close()
        self.free(h)
        if tracker.thread.is_alive():
            tracker.thread.join(0.5)
            if tracker.thread.is_alive() or tracker.error:
                raise ValueError("Failed to accept tracker connections")

    def XGCommunicatorInit(self, args):
        config = json.loads(self.text(args))
        if config.get("dmlc_timeout", 0) < 0:
            raise ValueError("comm_group requires timeout >= 0")
        host = config.get("dmlc_tracker_uri")
        if host not in ("127.0.0.1", "::1") or not config.get("dmlc_tracker_port"):
            raise ValueError("Failed to bootstrap the communication. Expected a local tracker.")
        sock = socket.create_connection((host, config["dmlc_tracker_port"]), timeout=10)
        sock.settimeout(None)
        pipe = _connect(sock, bytes.fromhex(config["local_session"]), False)
        pipe.send_bytes(str(config.get("dmlc_task_id", config.get("DMLC_TASK_ID", ""))).encode())
        self.state.rank, self.state.world = struct.unpack("!II", pipe.recv_bytes(8))
        self.state.pipe = pipe

    def XGCommunicatorFinalize(self):
        pipe = self.state.pipe
        try:
            pipe.send_bytes(b"")
        finally:
            pipe.close()
            self.state.pipe = None
            self.state.rank = 0
            self.state.world = 1

    def XGCommunicatorGetRank(self):
        return getattr(self.state, "rank", 0)

    def XGCommunicatorGetWorldSize(self):
        return getattr(self.state, "world", 1)

    def XGCommunicatorIsDistributed(self):
        return int(getattr(self.state, "pipe", None) is not None)

    def XGCommunicatorPrint(self, msg):
        print(self.text(msg))

    def _exchange(self, ptr, n, kind, op):
        pipe = getattr(self.state, "pipe", None)
        if pipe is None:
            return
        address = c.cast(ptr, c.c_void_p).value
        for start in range(0, n, _CHUNK):
            size = min(_CHUNK, n - start)
            pipe.send_bytes(_HEADER.pack(kind, op, size))
            if kind >= 0 or self.state.rank == op:
                pipe.send_bytes(c.string_at(address + start, size))
            result = pipe.recv_bytes(size)
            if len(result) != size:
                raise ValueError("Truncated payload")
            if kind >= 0 or self.state.rank != op:
                c.memmove(address + start, result, size)

    def XGCommunicatorBroadcast(self, ptr, n, root):
        self._exchange(ptr, self.number(n), -1, self.number(root))

    def XGCommunicatorAllreduce(self, ptr, n, dtype, op):
        index = self.number(dtype)
        self._exchange(ptr, self.number(n) * np.dtype(_TYPES[index]).itemsize, index, self.number(op))

    def max_columns(self, width):
        value = c.c_uint64(width)
        self._exchange(c.byref(value), c.sizeof(value), _TYPES.index("u8"), _OPS.index(np.maximum))
        return value.value

    def gather_matrix(self, matrix):
        """Replicate row shards in rank order, including metadata for empty workers."""
        from dataclasses import replace

        from .bridge_io import _cats, _decode_cats

        workers = self.XGCommunicatorGetWorldSize()
        if workers <= 1:
            return matrix
        rank = self.XGCommunicatorGetRank()
        fields = {"x": matrix.x, **matrix.info}
        descriptor = json.dumps(
            dict(
                shapes={k: v.shape for k, v in fields.items()},
                names=matrix.names,
                types=matrix.types,
                categories=_cats(matrix.categories),
            )
        ).encode()
        shards = []
        for root in range(workers):
            length = c.c_uint64(len(descriptor))
            self._exchange(c.byref(length), 8, -1, root)
            if length.value > 64 * 1024 * 1024:
                raise ValueError("Matrix header too large")
            buf = c.create_string_buffer(descriptor if root == rank else b"", length.value)
            self._exchange(buf, length.value, -1, root)
            meta = json.loads(buf.raw)
            if not meta["shapes"]["x"][0]:
                continue
            values = {}
            for name, shape in sorted(meta["shapes"].items()):
                dtype = np.uint32 if name == "group_ptr" else np.float32
                a = (
                    np.ascontiguousarray(fields[name], dtype=dtype)
                    if rank == root
                    else np.empty(shape, dtype=dtype)
                )
                self._exchange(a.ctypes.data, a.nbytes, -1, root)
                values[name] = a
            shards.append((meta, values))
        if not shards:
            return matrix
        first, sample = shards[0]
        if any(
            v.keys() != sample.keys() or m["types"] != first["types"] or m["names"] != first["names"]
            for m, v in shards
        ):
            raise ValueError("Row shards have incompatible metadata")
        categories = _decode_cats(first["categories"])
        if any(m["categories"] != first["categories"] for m, _ in shards):
            dictionaries = [_decode_cats(m["categories"]) for m, _ in shards]
            if not all(dictionaries):
                raise ValueError("Missing category dictionaries on one or more workers")
            categories = []
            for columns in zip(*dictionaries, strict=True):
                if all(col is None for col in columns):
                    categories.append(None)
                    continue
                if any(col is None for col in columns) or any(
                    col.dtype != columns[0].dtype for col in columns
                ):
                    raise ValueError("Incompatible categories on distributed workers")
                categories.append(
                    np.asarray(list(dict.fromkeys(np.concatenate(columns))), dtype=columns[0].dtype)
                )
            for (_, shard), local in zip(shards, dictionaries):
                shard["x"] = self.recode(shard["x"], local, categories)
        collected = {name: [v[name] for _, v in shards] for name in sample}
        x = np.concatenate(collected.pop("x"))
        if "group_ptr" in collected:
            sizes = np.concatenate([np.diff(p) for p in collected.pop("group_ptr")])
            collected["group_ptr"] = [np.r_[0, sizes.cumsum()].astype("uint32")]
        if "feature_weights" in collected:
            collected["feature_weights"] = collected["feature_weights"][:1]
        info = {k: np.concatenate(values) for k, values in collected.items()}
        return replace(
            matrix,
            x=x,
            info=info,
            names=first["names"],
            types=first["types"],
            categories=categories,
            ref=None,
            row_ptr=None,
            cuts=None,
        )
