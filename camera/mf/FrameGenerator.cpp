#include "pch.h"
#include <sddl.h>
#include "Undocumented.h"
#include "Tools.h"
#include "EnumNames.h"
#include "MFTools.h"
#include "FrameGenerator.h"
#include "..\common\mccam_shm.h"

// MirrorCall navy, shown while MirrorCall is not sending (BT.709 Y, U, V for RGB 16, 24, 48).
static const BYTE WAIT_Y = 37, WAIT_U = 140, WAIT_V = 124;

HRESULT FrameGenerator::EnsureRenderTarget(UINT width, UINT height)
{
	if (_width != width || _height != height || _nv12.size() != (size_t)width * height * 3 / 2)
	{
		_width = width;
		_height = height;
		_nv12.assign((size_t)width * height * 3 / 2, 0);
		_haveFrame = false;
		FillWaiting();
	}
	return S_OK;
}

void FrameGenerator::FillWaiting()
{
	size_t ySize = (size_t)_width * _height;
	if (_nv12.size() < ySize * 3 / 2)
		return;
	memset(_nv12.data(), WAIT_Y, ySize);
	for (size_t i = ySize; i + 1 < ySize * 3 / 2; i += 2)
	{
		_nv12[i] = WAIT_U;
		_nv12[i + 1] = WAIT_V;
	}
}

void FrameGenerator::TryOpen()
{
	if (_view)
		return;
	auto now = GetTickCount64();
	if (_lastOpenTry && now - _lastOpenTry < 1000)
		return;
	_lastOpenTry = now;

	// Windows' camera service (Local Service) may create objects in the Global namespace; MirrorCall,
	// running as the signed-in user, may not. So the service side creates the block and lets signed-in
	// users write pictures into it (low-integrity processes can't write).
	SECURITY_ATTRIBUTES sa{ sizeof(sa) };
	PSECURITY_DESCRIPTOR sd = nullptr;
	if (ConvertStringSecurityDescriptorToSecurityDescriptorW(
		L"D:P(A;;GA;;;SY)(A;;GA;;;LS)(A;;GA;;;BA)(A;;GA;;;AU)S:(ML;;NW;;;LW)", SDDL_REVISION_1, &sd, nullptr))
	{
		sa.lpSecurityDescriptor = sd;
	}
	auto h = CreateFileMappingW(INVALID_HANDLE_VALUE, sd ? &sa : nullptr, PAGE_READWRITE, 0, MCCAM_SHM_SIZE, MCCAM_SHM_NAME);
	if (sd)
		LocalFree(sd);
	if (!h)
	{
		// Not the camera service (or no right to create): open one that exists.
		h = OpenFileMappingW(FILE_MAP_READ | FILE_MAP_WRITE, FALSE, MCCAM_SHM_NAME);
	}
	if (!h)
	{
		WINTRACE(L"MirrorCall Camera: shared picture not available (%u)", GetLastError());
		return;
	}
	auto view = (BYTE*)MapViewOfFile(h, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, MCCAM_SHM_SIZE);
	if (!view)
	{
		CloseHandle(h);
		return;
	}
	_mapping = h;
	_view = view;
	WINTRACE(L"MirrorCall Camera: shared picture open");
}

void FrameGenerator::Close()
{
	if (_view)
	{
		UnmapViewOfFile(_view);
		_view = nullptr;
	}
	if (_mapping)
	{
		CloseHandle(_mapping);
		_mapping = nullptr;
	}
}

// Copies the newest complete picture into _nv12. Returns true if MirrorCall is sending.
bool FrameGenerator::ReadShared()
{
	TryOpen();
	if (!_view)
		return false;

	auto hdr = (MCCamHeader*)_view;
	auto now = GetTickCount64();
	hdr->reader_tick = now;   // lets MirrorCall see that a call app is using the camera

	if (hdr->magic != MCCAM_MAGIC || hdr->version != MCCAM_VERSION)
		return false;
	if (hdr->writer_tick == 0 || now - hdr->writer_tick > MCCAM_STALE_MS)
		return false;
	if (hdr->width != _width || hdr->height != _height)
		return false;   // MirrorCall always sends the camera's own size

	for (int attempt = 0; attempt < 3; attempt++)
	{
		uint32_t s1 = hdr->seq;
		MemoryBarrier();
		if (s1 & 1)
		{
			Sleep(1);
			continue;
		}
		uint64_t counter = hdr->frame_counter;
		if (_haveFrame && counter == _lastCounter)
			return true;   // nothing new: keep the last picture
		memcpy(_nv12.data(), _view + MCCAM_HEADER_SIZE, _nv12.size());
		MemoryBarrier();
		if (hdr->seq == s1)
		{
			_lastCounter = counter;
			_haveFrame = true;
			_lastGoodTick = now;
			return true;
		}
	}
	return _haveFrame;
}

static inline BYTE Clamp255(int v)
{
	return (BYTE)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

HRESULT FrameGenerator::Generate(IMFSample* sample, REFGUID format, IMFSample** outSample)
{
	RETURN_HR_IF_NULL(E_POINTER, sample);
	RETURN_HR_IF_NULL(E_POINTER, outSample);
	*outSample = nullptr;
	RETURN_HR_IF(E_UNEXPECTED, !_width || !_height);

	if (!ReadShared() && _haveFrame)
	{
		// MirrorCall stopped sending: show the waiting picture, not a frozen face.
		_haveFrame = false;
		FillWaiting();
	}

	wil::com_ptr_nothrow<IMFMediaBuffer> mediaBuffer;
	RETURN_IF_FAILED(sample->GetBufferByIndex(0, &mediaBuffer));
	wil::com_ptr_nothrow<IMF2DBuffer2> buffer2D;
	BYTE* scanline;
	LONG pitch;
	BYTE* start;
	DWORD length;
	RETURN_IF_FAILED(mediaBuffer->QueryInterface(IID_PPV_ARGS(&buffer2D)));
	RETURN_IF_FAILED(buffer2D->Lock2DSize(MF2DBuffer_LockFlags_Write, &scanline, &pitch, &start, &length));

	HRESULT hr = S_OK;
	const BYTE* srcY = _nv12.data();
	const BYTE* srcUV = _nv12.data() + (size_t)_width * _height;
	if (format == MFVideoFormat_RGB32)
	{
		for (UINT y = 0; y < _height; y++)
		{
			BYTE* dst = scanline + (LONG_PTR)y * pitch;
			const BYTE* yRow = srcY + (size_t)y * _width;
			const BYTE* uvRow = srcUV + (size_t)(y / 2) * _width;
			for (UINT x = 0; x < _width; x++)
			{
				int c = yRow[x] - 16;
				int d = uvRow[x & ~1u] - 128;
				int e = uvRow[(x & ~1u) + 1] - 128;
				// BT.709 limited range, as MirrorCall sends it
				int c298 = 298 * c + 128;
				dst[4 * x + 0] = Clamp255((c298 + 541 * d) >> 8);            // B
				dst[4 * x + 1] = Clamp255((c298 - 55 * d - 136 * e) >> 8);   // G
				dst[4 * x + 2] = Clamp255((c298 + 459 * e) >> 8);            // R
				dst[4 * x + 3] = 255;
			}
		}
	}
	else
	{
		// NV12: Y rows, then the U/V rows straight after `height` rows of pitch.
		for (UINT y = 0; y < _height; y++)
			memcpy(scanline + (LONG_PTR)y * pitch, srcY + (size_t)y * _width, _width);
		BYTE* uvDst = scanline + (LONG_PTR)_height * pitch;
		for (UINT y = 0; y < _height / 2; y++)
			memcpy(uvDst + (LONG_PTR)y * pitch, srcUV + (size_t)y * _width, _width);
	}
	buffer2D->Unlock2D();

	if (SUCCEEDED(hr))
	{
		sample->AddRef();
		*outSample = sample;
	}
	return hr;
}
