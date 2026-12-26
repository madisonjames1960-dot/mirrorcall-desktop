#pragma once

// MirrorCall Camera: fills each camera sample with the newest picture MirrorCall wrote into the
// shared block (camera/common/mccam_shm.h). Replaces the upstream sample's Direct2D test pattern.
// CPU only: the picture is already in memory, so no graphics card is needed.
class FrameGenerator
{
	UINT _width;
	UINT _height;
	HANDLE _mapping;
	BYTE* _view;
	ULONGLONG _lastOpenTry;
	ULONGLONG _lastGoodTick;
	uint64_t _lastCounter;
	std::vector<BYTE> _nv12;   // the last complete picture (NV12, _width x _height)
	bool _haveFrame;

	void TryOpen();
	void Close();
	bool ReadShared();
	void FillWaiting();

public:
	FrameGenerator() :
		_width(0),
		_height(0),
		_mapping(nullptr),
		_view(nullptr),
		_lastOpenTry(0),
		_lastGoodTick(0),
		_lastCounter(0),
		_haveFrame(false)
	{
	}

	~FrameGenerator()
	{
		Close();
	}

	HRESULT EnsureRenderTarget(UINT width, UINT height);
	HRESULT Generate(IMFSample* sample, REFGUID format, IMFSample** outSample);
};
