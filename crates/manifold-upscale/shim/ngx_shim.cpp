// Thin C ABI bridge over NVIDIA's official NGX D3D12 helper headers for DLSS Super Resolution & DLAA.
// Supports both Windows x86_64 and native Windows ARM64 (`_arm64_nvngx.dll`).
#include <windows.h>
#include <d3d12.h>
#include <string.h>

#include "nvsdk_ngx.h"
#include "nvsdk_ngx_helpers.h"

static NVSDK_NGX_Parameter* g_caps = nullptr;

struct ManifoldNgxCaps {
    int available;
    int needs_updated_driver;
    unsigned int min_driver_major;
    unsigned int min_driver_minor;
    int feature_init_result;
};

struct ManifoldNgxOptimal {
    unsigned int render_w;
    unsigned int render_h;
    unsigned int max_w;
    unsigned int max_h;
    unsigned int min_w;
    unsigned int min_h;
    float sharpness;
};

extern "C" {

unsigned int manifold_ngx_init(
    const char* project_id,
    const char* engine_version,
    const wchar_t* log_dir,
    const wchar_t* dll_dir,
    ID3D12Device* dev
) {
    const wchar_t* paths[1] = { dll_dir };
    NVSDK_NGX_FeatureCommonInfo info = {};
    info.PathListInfo.Path = paths;
    info.PathListInfo.Length = dll_dir ? 1u : 0u;
    info.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_OFF;

    NVSDK_NGX_Result r = NVSDK_NGX_D3D12_Init_with_ProjectID(
        project_id,
        NVSDK_NGX_ENGINE_TYPE_CUSTOM,
        engine_version,
        log_dir,
        dev,
        &info,
        NVSDK_NGX_Version_API
    );
    if (NVSDK_NGX_FAILED(r)) {
        return (unsigned int)r;
    }
    g_caps = nullptr;
    NVSDK_NGX_Result caps = NVSDK_NGX_D3D12_GetCapabilityParameters(&g_caps);
    if (NVSDK_NGX_FAILED(caps)) {
        // Init succeeded but the caller will treat this as failure and never shut down: do it here.
        g_caps = nullptr;
        NVSDK_NGX_D3D12_Shutdown1(dev);
    }
    return (unsigned int)caps;
}

int manifold_ngx_caps(ManifoldNgxCaps* out) {
    if (!g_caps || !out) return 0;
    memset(out, 0, sizeof(*out));
    NVSDK_NGX_Parameter_GetI(g_caps, NVSDK_NGX_Parameter_SuperSampling_Available, &out->available);
    NVSDK_NGX_Parameter_GetI(g_caps, NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver, &out->needs_updated_driver);
    NVSDK_NGX_Parameter_GetUI(g_caps, NVSDK_NGX_Parameter_SuperSampling_MinDriverVersionMajor, &out->min_driver_major);
    NVSDK_NGX_Parameter_GetUI(g_caps, NVSDK_NGX_Parameter_SuperSampling_MinDriverVersionMinor, &out->min_driver_minor);
    NVSDK_NGX_Parameter_GetI(g_caps, NVSDK_NGX_Parameter_SuperSampling_FeatureInitResult, &out->feature_init_result);
    return 1;
}

unsigned int manifold_ngx_optimal(
    unsigned int out_w,
    unsigned int out_h,
    int quality,
    ManifoldNgxOptimal* out
) {
    if (!g_caps || !out) return (unsigned int)NVSDK_NGX_Result_FAIL_NotInitialized;
    memset(out, 0, sizeof(*out));
    return (unsigned int)NGX_DLSS_GET_OPTIMAL_SETTINGS(
        g_caps,
        out_w,
        out_h,
        (NVSDK_NGX_PerfQuality_Value)quality,
        &out->render_w,
        &out->render_h,
        &out->max_w,
        &out->max_h,
        &out->min_w,
        &out->min_h,
        &out->sharpness
    );
}

unsigned int manifold_ngx_create(
    ID3D12GraphicsCommandList* list,
    unsigned int render_w,
    unsigned int render_h,
    unsigned int out_w,
    unsigned int out_h,
    int quality,
    int flags,
    NVSDK_NGX_Parameter** params,
    NVSDK_NGX_Handle** handle
) {
    *params = nullptr;
    *handle = nullptr;
    NVSDK_NGX_Result r = NVSDK_NGX_D3D12_AllocateParameters(params);
    if (NVSDK_NGX_FAILED(r)) return (unsigned int)r;

    NVSDK_NGX_DLSS_Create_Params c = {};
    c.Feature.InWidth = render_w;
    c.Feature.InHeight = render_h;
    c.Feature.InTargetWidth = out_w;
    c.Feature.InTargetHeight = out_h;
    c.Feature.InPerfQualityValue = (NVSDK_NGX_PerfQuality_Value)quality;
    c.InFeatureCreateFlags = flags;
    return (unsigned int)NGX_D3D12_CREATE_DLSS_EXT(list, 1, 1, handle, *params, &c);
}

unsigned int manifold_ngx_eval(
    ID3D12GraphicsCommandList* list,
    NVSDK_NGX_Handle* handle,
    NVSDK_NGX_Parameter* params,
    ID3D12Resource* color,
    ID3D12Resource* depth,
    ID3D12Resource* motion,
    ID3D12Resource* output,
    float jitter_x,
    float jitter_y,
    float mv_scale_x,
    float mv_scale_y,
    unsigned int render_w,
    unsigned int render_h,
    int reset
) {
    NVSDK_NGX_D3D12_DLSS_Eval_Params e = {};
    e.Feature.pInColor = color;
    e.Feature.pInOutput = output;
    e.pInDepth = depth;
    e.pInMotionVectors = motion;
    e.InJitterOffsetX = jitter_x;
    e.InJitterOffsetY = jitter_y;
    e.InRenderSubrectDimensions.Width = render_w;
    e.InRenderSubrectDimensions.Height = render_h;
    e.InReset = reset;
    e.InMVScaleX = mv_scale_x;
    e.InMVScaleY = mv_scale_y;
    return (unsigned int)NGX_D3D12_EVALUATE_DLSS_EXT(list, handle, params, &e);
}

unsigned int manifold_ngx_release(NVSDK_NGX_Handle* handle, NVSDK_NGX_Parameter* params) {
    unsigned int r = handle ? (unsigned int)NVSDK_NGX_D3D12_ReleaseFeature(handle) : 1u;
    if (params) NVSDK_NGX_D3D12_DestroyParameters(params);
    return r;
}

unsigned int manifold_ngx_shutdown(ID3D12Device* dev) {
    if (g_caps) {
        NVSDK_NGX_D3D12_DestroyParameters(g_caps);
        g_caps = nullptr;
    }
    return (unsigned int)NVSDK_NGX_D3D12_Shutdown1(dev);
}

} // extern "C"
