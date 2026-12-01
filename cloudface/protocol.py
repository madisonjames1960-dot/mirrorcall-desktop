"""Shared message format between the MirrorCall app and the Cloud Face GPU server.

WebSocket /v1/session  (header  Authorization: Bearer <token>)
  app  -> {"type":"hello","version":1,"out_size":384,"quality":80}
  srv  -> {"type":"ready","gpu":"...","renderer":"..."}       or {"type":"error","code":...,"message":...}
  app  -> binary  b"S" + JPEG  (source face crop, 512x512, once)
  srv  -> {"type":"source_ok"}
  app  -> binary  b"D" + frame_id(4 bytes) + JPEG (your face crop from the webcam, 256x256)
  srv  -> binary  b"F" + frame_id(4 bytes) + JPEG (the twin's face, out_size x out_size)
  app  -> {"type":"reset"}           (re-anchor: "this is my relaxed face")
  srv  -> {"type":"usage","used_h":..,"left_h":..}   every 30 s
"""
import struct

VERSION = 1
SOURCE_SIZE = 512
DRIVER_SIZE = 256
SOURCE_CROP = dict(scale=2.3, vx_ratio=0.0, vy_ratio=-0.125)   # same framing the model was trained on
DRIVER_CROP = dict(scale=2.2, vx_ratio=0.0, vy_ratio=-0.1)


def pack(kind: bytes, frame_id: int, data: bytes) -> bytes:
    return kind + struct.pack(">I", frame_id & 0xFFFFFFFF) + data


def unpack(msg: bytes):
    return msg[:1], struct.unpack(">I", msg[1:5])[0], msg[5:]
