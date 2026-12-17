"""Shared message format between the MirrorCall app and the cloud Face Swap GPU server.

WebSocket /v1/session  (header  Authorization: Bearer <token>)
  app  -> {"type":"hello","version":1,"mode":"swap","quality":80,"options":{"high":true,"keep_mouth":false}}
  srv  -> {"type":"ready","gpu":"...","renderer":"...","mode":"swap"}   or {"type":"error","code":...,"message":...}
  app  -> binary  b"S" + 40 bytes face points + JPEG  (the chosen face photo, once)
  srv  -> {"type":"source_ok"}
  app  -> binary  b"D" + frame_id(4 bytes) + 40 bytes face points + JPEG  (your webcam picture)
  srv  -> binary  b"F" + frame_id(4 bytes) + JPEG  (the same picture with the chosen face)
  srv  -> {"type":"usage","used_h":..,"left_h":..}   every 30 s

The face points are MediaPipe's five points (eyes, nose, mouth corners), so the server needs no face
detector of its own.
"""
import struct

VERSION = 1


def pack(kind: bytes, frame_id: int, data: bytes) -> bytes:
    return kind + struct.pack(">I", frame_id & 0xFFFFFFFF) + data


def unpack(msg: bytes):
    return msg[:1], struct.unpack(">I", msg[1:5])[0], msg[5:]


KPS_BYTES = 40


def pack_kps(kps) -> bytes:
    import numpy as np
    return np.asarray(kps, "<f4").reshape(5, 2).tobytes()


def unpack_kps(data: bytes):
    import numpy as np
    return np.frombuffer(data[:KPS_BYTES], "<f4").reshape(5, 2).astype(np.float64), data[KPS_BYTES:]
