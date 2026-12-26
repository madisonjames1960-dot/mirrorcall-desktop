#include "pch.h"
#include "Undocumented.h"
#include "Tools.h"
#include "EnumNames.h"
#include "MFTools.h"
#include "FrameGenerator.h"
#include "MediaStream.h"
#include "MediaSource.h"
#include "Activator.h"

// MirrorCall Camera media source: b1ede089-ab36-482a-b84a-a3878f4b12da
GUID CLSID_VCam = { 0xb1ede089,0xab36,0x482a,{0xb8,0x4a,0xa3,0x87,0x8f,0x4b,0x12,0xda} };
HMODULE _hModule;

BOOL APIENTRY DllMain(HMODULE hModule, DWORD dwReason, LPVOID lpReserved)
{
	switch (dwReason)
	{
	case DLL_PROCESS_ATTACH:
		_hModule = hModule;
		WinTraceRegister();
		WINTRACE(L"DllMain DLL_PROCESS_ATTACH '%s'", GetCommandLine());
		DisableThreadLibraryCalls(hModule);

		wil::SetResultLoggingCallback([](wil::FailureInfo const& failure) noexcept
			{
				wchar_t str[2048];
				if (SUCCEEDED(wil::GetFailureLogString(str, _countof(str), failure)))
				{
					WinTrace(2, 0, str); // 2 => error
				}
			});
		break;

	case DLL_PROCESS_DETACH:
		WINTRACE(L"DllMain DLL_PROCESS_DETACH '%s'", GetCommandLine());
		WinTraceUnregister();
		break;
	}
	return TRUE;
}

struct ClassFactory : winrt::implements<ClassFactory, IClassFactory>
{
	STDMETHODIMP CreateInstance(IUnknown* outer, GUID const& riid, void** result) noexcept final
	{
		RETURN_HR_IF_NULL(E_POINTER, result);
		*result = nullptr;
		if (outer)
			RETURN_HR(CLASS_E_NOAGGREGATION);

		auto vcam = winrt::make_self<Activator>();
		RETURN_IF_FAILED(vcam->Initialize());
		auto hr = vcam->QueryInterface(riid, result);
		if (FAILED(hr))
		{
			auto iid = GUID_ToStringW(riid);
			WINTRACE(L"ClassFactory QueryInterface failed on IID %s", iid.c_str());
		}
		return hr;
	}

	STDMETHODIMP LockServer(BOOL) noexcept final
	{
		return S_OK;
	}
};

__control_entrypoint(DllExport)
STDAPI DllCanUnloadNow()
{
	if (winrt::get_module_lock())
	{
		WINTRACE(L"DllCanUnloadNow S_FALSE");
		return S_FALSE;
	}

	winrt::clear_factory_cache();
	WINTRACE(L"DllCanUnloadNow S_OK");
	return S_OK;
}

_Check_return_
STDAPI DllGetClassObject(_In_ REFCLSID rclsid, _In_ REFIID riid, _Outptr_ LPVOID FAR* ppv)
{
	WINTRACE(L"DllGetClassObject rclsid:%s riid:%s", GUID_ToStringW(rclsid).c_str(), GUID_ToStringW(riid).c_str());
	RETURN_HR_IF_NULL(E_POINTER, ppv);
	*ppv = nullptr;

	if (rclsid == CLSID_VCam)
		return winrt::make_self<ClassFactory>()->QueryInterface(riid, ppv);

	RETURN_HR(E_NOINTERFACE);
}

using registry_key = winrt::handle_type<registry_traits>;

STDAPI DllRegisterServer()
{
	std::wstring exePath = wil::GetModuleFileNameW(_hModule).get();
	WINTRACE(L"DllRegisterServer '%s'", exePath.c_str());
	auto clsid = GUID_ToStringW(CLSID_VCam, false);
	std::wstring path = L"Software\\Classes\\CLSID\\" + clsid + L"\\InprocServer32";

	// note: a vcam *must* be registered in HKEY_LOCAL_MACHINE
	// for the frame server to be able to talk with it.
	registry_key key;
	RETURN_IF_WIN32_ERROR(RegWriteKey(HKEY_LOCAL_MACHINE, path.c_str(), key.put()));
	RETURN_IF_WIN32_ERROR(RegWriteValue(key.get(), nullptr, exePath));
	RETURN_IF_WIN32_ERROR(RegWriteValue(key.get(), L"ThreadingModel", L"Both"));
	return S_OK;
}

STDAPI DllUnregisterServer()
{
	std::wstring exePath = wil::GetModuleFileNameW(_hModule).get();
	WINTRACE(L"DllUnregisterServer '%s'", exePath.c_str());
	auto clsid = GUID_ToStringW(CLSID_VCam, false);
	std::wstring path = L"Software\\Classes\\CLSID\\" + clsid;
	RETURN_IF_WIN32_ERROR(RegDeleteTree(HKEY_LOCAL_MACHINE, path.c_str()));
	return S_OK;
}

// ---------------------------------------------------------------------------------------------
// MirrorCall: create the "MirrorCall Camera" while MirrorCall runs (mirrorcall/mirror_camera.py).
// The camera lives as long as MirrorCall keeps it (session lifetime, this Windows user only), so it
// needs no administrator rights and disappears cleanly when MirrorCall closes, even after a crash.
// All camera calls run on one worker thread of their own (multi-threaded COM), whatever thread the
// app calls from.

typedef HRESULT(WINAPI* PFN_MFCreateVirtualCamera)(MFVirtualCameraType, MFVirtualCameraLifetime, MFVirtualCameraAccess,
	LPCWSTR, LPCWSTR, const GUID*, ULONG, IMFVirtualCamera**);

static std::thread g_camThread;
static HANDLE g_camStop = nullptr;
static HANDLE g_camReady = nullptr;
static std::atomic<HRESULT> g_camResult = E_PENDING;
static std::wstring g_camName;

static PFN_MFCreateVirtualCamera GetCreateVirtualCamera()
{
	auto dll = LoadLibraryExW(L"mfsensorgroup.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
	if (!dll)
		return nullptr;
	return (PFN_MFCreateVirtualCamera)GetProcAddress(dll, "MFCreateVirtualCamera");
}

// 1 when this Windows has the virtual camera feature (Windows 11), else 0.
extern "C" int WINAPI MCCam_IsSupported()
{
	return GetCreateVirtualCamera() ? 1 : 0;
}

static void CameraThread()
{
	HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
	bool coInit = SUCCEEDED(hr);
	bool mfInit = false;
	wil::com_ptr_nothrow<IMFVirtualCamera> cam;
	if (SUCCEEDED(hr))
	{
		hr = MFStartup(MF_VERSION);
		mfInit = SUCCEEDED(hr);
	}
	if (SUCCEEDED(hr))
	{
		auto create = GetCreateVirtualCamera();
		if (!create)
			hr = HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED);
		else
		{
			auto clsid = GUID_ToStringW(CLSID_VCam, false);
			hr = create(MFVirtualCameraType_SoftwareCameraSource, MFVirtualCameraLifetime_Session,
				MFVirtualCameraAccess_CurrentUser, g_camName.c_str(), clsid.c_str(), nullptr, 0, &cam);
			WINTRACE(L"MCCam MFCreateVirtualCamera hr:0x%08X", hr);
			if (SUCCEEDED(hr))
			{
				hr = cam->Start(nullptr);
				WINTRACE(L"MCCam Start hr:0x%08X", hr);
			}
		}
	}
	g_camResult = hr;
	SetEvent(g_camReady);

	if (SUCCEEDED(hr))
		WaitForSingleObject(g_camStop, INFINITE);

	if (cam)
	{
		// Remove only (not Shutdown too): see the upstream sample's notes.
		auto rhr = cam->Remove();
		WINTRACE(L"MCCam Remove hr:0x%08X", rhr);
		cam.reset();
	}
	if (mfInit)
		MFShutdown();
	if (coInit)
		CoUninitialize();
}

// Creates and starts the camera. Returns S_OK (0) or the Windows error code. Safe to call twice.
extern "C" HRESULT WINAPI MCCam_Start(LPCWSTR friendlyName)
{
	if (g_camThread.joinable())
		return g_camResult.load();
	if (!g_camStop)
		g_camStop = CreateEventW(nullptr, TRUE, FALSE, nullptr);
	if (!g_camReady)
		g_camReady = CreateEventW(nullptr, TRUE, FALSE, nullptr);
	if (!g_camStop || !g_camReady)
		return HRESULT_FROM_WIN32(GetLastError());
	ResetEvent(g_camStop);
	ResetEvent(g_camReady);
	g_camName = (friendlyName && *friendlyName) ? friendlyName : L"MirrorCall Camera";
	g_camResult = E_PENDING;
	try
	{
		g_camThread = std::thread(CameraThread);
	}
	catch (...)
	{
		return E_OUTOFMEMORY;
	}
	if (WaitForSingleObject(g_camReady, 30000) != WAIT_OBJECT_0)
		return HRESULT_FROM_WIN32(ERROR_TIMEOUT);   // the thread keeps going; MCCam_Stop ends it
	HRESULT hr = g_camResult.load();
	if (FAILED(hr))
	{
		g_camThread.join();
	}
	return hr;
}

// Removes the camera. Safe to call when it was never started.
extern "C" void WINAPI MCCam_Stop()
{
	if (!g_camThread.joinable())
		return;
	SetEvent(g_camStop);
	g_camThread.join();
}
