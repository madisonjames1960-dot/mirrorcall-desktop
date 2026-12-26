// MirrorCall Camera: the shared picture that MirrorCall writes and the camera drivers read.
//
// Windows 11 camera (Media Foundation, camera/mf): Windows' camera service ("Frame Server") runs the
// camera code in another session, so the block is created there, in the Global namespace, and
// MirrorCall opens it (mirrorcall/mirror_camera.py). Keep this file and that Python file in step.
//
// Layout, little-endian:
//   0  uint32 magic          'MCCM' = 0x4D43434D
//   4  uint32 version        1
//   8  uint32 width          of the picture now in the block (even)
//   12 uint32 height
//   16 uint32 seq            odd while MirrorCall is writing a picture, even when it is complete
//   20 uint32 reserved
//   24 uint64 frame_counter  pictures written so far
//   32 uint64 writer_tick    GetTickCount64() when MirrorCall last wrote a picture
//   40 uint64 reader_tick    GetTickCount64() when a call app last took a picture
//   48 .. 63 reserved
//   64 NV12 picture: width*height bytes of Y, then width*height/2 bytes of interleaved U,V
#pragma once
#include <stdint.h>

#define MCCAM_SHM_NAME L"Global\\MirrorCallCamera1"
#define MCCAM_MAGIC 0x4D43434Du
#define MCCAM_VERSION 1u
#define MCCAM_HEADER_SIZE 64u
#define MCCAM_MAX_WIDTH 1920u
#define MCCAM_MAX_HEIGHT 1080u
#define MCCAM_SHM_SIZE (MCCAM_HEADER_SIZE + MCCAM_MAX_WIDTH * MCCAM_MAX_HEIGHT * 3u / 2u)
// A picture older than this is treated as "MirrorCall is not sending" (the camera then shows its
// waiting picture instead of a frozen one).
#define MCCAM_STALE_MS 2000u

#pragma pack(push, 1)
struct MCCamHeader
{
    uint32_t magic;
    uint32_t version;
    uint32_t width;
    uint32_t height;
    volatile uint32_t seq;
    uint32_t reserved0;
    volatile uint64_t frame_counter;
    volatile uint64_t writer_tick;
    volatile uint64_t reader_tick;
    uint8_t reserved1[16];
};
#pragma pack(pop)
static_assert(sizeof(MCCamHeader) == MCCAM_HEADER_SIZE, "MCCamHeader must be 64 bytes");
