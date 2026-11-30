// Fuzz harness for nvidia-vaapi-driver's decode path.
//
// The driver's only public interface is __vaDriverInit_1_0(), which fills a VADriverVTable. Media
// bytes reach it as VA buffers (picture/IQ/Huffman/slice params + slice data) passed to
// vaCreateBuffer/vaRenderPicture/vaEndPicture. This harness drives that vtable exactly as a VA client
// (ffmpeg, Firefox, Chrome) would, with:
//   * CUDA + NVDEC replaced by typed stubs: the driver's sources are compiled with
//     -Ddlopen=nvfuzz_dlopen -Ddlsym=nvfuzz_dlsym -Ddlclose=nvfuzz_dlclose, so ffnvcodec's loader
//     resolves libcuda/libnvcuvid symbols to the functions below instead of a GPU driver;
//   * the DMA-BUF export backend (src/direct, src/export-buf.c: NVIDIA ioctls / EGL) replaced by a
//     no-op backend, since it only talks to the kernel driver.
// The cuvidDecodePicture stub reads every byte of the bitstream and slice-offset arrays the driver
// hands NVDEC, so ASan reports bad lengths/offsets the driver computes.
//
// The codec is fixed at compile time (-DNVFUZZ_CODEC_<name>), one Mayhem target per codec.
//
// Input layout:
//   [0] profile selector  [1] flags (bit0: report the codec unsupported after init)
//   [2..3] width  [4..5] height (u16 LE)  [6] surface count  [7] RT-format selector
//   then ops, each starting with one byte (op % 5):
//     0 CREATE  <type sel u8> <len u16 LE> <len bytes>   create a VA buffer, queue it for render
//     1 RENDER                                            vaRenderPicture(queued buffers)
//     2 NEXT    <surface u8>                              vaEndPicture, vaSyncSurface, vaBeginPicture
//     3 DESTROY <surface u8>                              vaDestroySurfaces on a non-target surface
//     4 SYNC    <surface u8>                              vaSyncSurface
//
// VA contract kept (checked before the driver runs, never "patched valid"):
//   * structured buffers are passed with size = sizeof(VA struct) * num_elements, as libva clients do
//     (va.h: vaCreateBuffer "size: size of each element", "num_elements");
//   * a slice-data buffer is described by a slice-parameter buffer of the same picture, and must hold the
//     slices it describes (va.h
//     VASliceParameterBufferBase: slice_data_offset/slice_data_size locate the slice "in the slice data
//     buffer"); an input violating this is rejected with -1.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

#include <va/va.h>
#include <va/va_backend.h>
#include <va/va_backend_vpp.h>
#include <va/va_dec_vp8.h>
#include <va/va_dec_vp9.h>
#include <va/va_dec_hevc.h>
#include <va/va_dec_av1.h>
#include <va/va_dec_jpeg.h>
#include <ffnvcodec/dynlink_loader.h>

#include "../../src/vabackend.h"

/* ------------------------------------------------------------------ stub CUDA / NVDEC ------ */

static volatile uint32_t nvfuzz_sink;
static bool nvfuzz_caps_unsupported;
static bool nvfuzz_trace;   // set by the test build (NVFUZZ_TRACE=1): print what NVDEC receives

// Declared through ffnvcodec's typedefs so the compiler checks each stub's signature (UBSan's
// -fsanitize=function checks the indirect calls at run time too).
static tcuInit s_cuInit;
static tcuDeviceGet s_cuDeviceGet;
static tcuCtxCreate_v2 s_cuCtxCreate;
static tcuCtxDestroy_v2 s_cuCtxDestroy;
static tcuCtxPushCurrent_v2 s_cuCtxPushCurrent;
static tcuCtxPopCurrent_v2 s_cuCtxPopCurrent;
static tcuGetErrorString s_cuGetErrorString;
static tcuMemAlloc_v2 s_cuMemAlloc;
static tcuMemFree_v2 s_cuMemFree;
static tcuMemcpy2D_v2 s_cuMemcpy2D;
static tcuMemcpy2DAsync_v2 s_cuMemcpy2DAsync;
static tcuStreamSynchronize s_cuStreamSynchronize;
static tcuModuleUnload s_cuModuleUnload;
static tcuArrayDestroy s_cuArrayDestroy;
static tcuvidGetDecoderCaps s_cuvidGetDecoderCaps;
static tcuvidCreateDecoder s_cuvidCreateDecoder;
static tcuvidDestroyDecoder s_cuvidDestroyDecoder;
static tcuvidReconfigureDecoder s_cuvidReconfigureDecoder;
static tcuvidDecodePicture s_cuvidDecodePicture;
static tcuvidMapVideoFrame s_cuvidMapVideoFrame;
static tcuvidUnmapVideoFrame s_cuvidUnmapVideoFrame;
static tcuvidCtxLockCreate s_cuvidCtxLockCreate;

static CUresult CUDAAPI s_cuInit(unsigned int flags) { (void) flags; return CUDA_SUCCESS; }
static CUresult CUDAAPI s_cuDeviceGet(CUdevice *d, int ordinal) { *d = ordinal < 0 ? 0 : ordinal; return CUDA_SUCCESS; }
static CUresult CUDAAPI s_cuCtxCreate(CUcontext *c, unsigned int flags, CUdevice dev) {
    (void) flags; (void) dev; *c = (CUcontext) (uintptr_t) 0x1000; return CUDA_SUCCESS;
}
static CUresult CUDAAPI s_cuCtxDestroy(CUcontext c) { (void) c; return CUDA_SUCCESS; }
static CUresult CUDAAPI s_cuCtxPushCurrent(CUcontext c) { (void) c; return CUDA_SUCCESS; }
static CUresult CUDAAPI s_cuCtxPopCurrent(CUcontext *c) { if (c) *c = NULL; return CUDA_SUCCESS; }
static CUresult CUDAAPI s_cuGetErrorString(CUresult e, const char **s) { (void) e; *s = "stub"; return CUDA_SUCCESS; }
static CUresult CUDAAPI s_cuMemAlloc(CUdeviceptr *p, size_t n) { (void) n; *p = (CUdeviceptr) 0x2000; return CUDA_SUCCESS; }
static CUresult CUDAAPI s_cuMemFree(CUdeviceptr p) { (void) p; return CUDA_SUCCESS; }
static CUresult CUDAAPI s_cuMemcpy2D(const CUDA_MEMCPY2D *c) { (void) c; return CUDA_SUCCESS; }
static CUresult CUDAAPI s_cuMemcpy2DAsync(const CUDA_MEMCPY2D *c, CUstream s) { (void) c; (void) s; return CUDA_SUCCESS; }
static CUresult CUDAAPI s_cuStreamSynchronize(CUstream s) { (void) s; return CUDA_SUCCESS; }
static CUresult CUDAAPI s_cuModuleUnload(CUmodule m) { (void) m; return CUDA_SUCCESS; }
static CUresult CUDAAPI s_cuArrayDestroy(CUarray a) { (void) a; return CUDA_SUCCESS; }

static CUresult CUDAAPI s_cuvidGetDecoderCaps(CUVIDDECODECAPS *c) {
    if (nvfuzz_caps_unsupported) {
        c->bIsSupported = 0;
        return CUDA_SUCCESS;
    }
    c->bIsSupported = 1;
    c->nNumNVDECs = 1;
    c->nOutputFormatMask = 0xffff;
    c->nMaxWidth = 8192;
    c->nMaxHeight = 8192;
    c->nMaxMBCount = (8192 / 16) * (8192 / 16);
    c->nMinWidth = 16;
    c->nMinHeight = 16;
    return CUDA_SUCCESS;
}
static CUresult CUDAAPI s_cuvidCreateDecoder(CUvideodecoder *d, CUVIDDECODECREATEINFO *ci) {
    (void) ci; *d = (CUvideodecoder) (uintptr_t) 0x3000; return CUDA_SUCCESS;
}
static CUresult CUDAAPI s_cuvidDestroyDecoder(CUvideodecoder d) { (void) d; return CUDA_SUCCESS; }
static CUresult CUDAAPI s_cuvidReconfigureDecoder(CUvideodecoder d, CUVIDRECONFIGUREDECODERINFO *r) {
    (void) d; (void) r; return CUDA_SUCCESS;
}
static CUresult CUDAAPI s_cuvidDecodePicture(CUvideodecoder d, CUVIDPICPARAMS *p) {
    (void) d;
    // Consume exactly what NVDEC documents it reads (cuviddec.h): nBitstreamDataLen bytes of
    // pBitstreamData and nNumSlices entries of pSliceDataOffsets. A crash in the loops below is the
    // DRIVER's bug, not the stub's: nvEndPicture (src/vabackend.c) passes ctx->sliceOffsets.buf,
    // but the copy*SliceParams handlers add buffer->elements to nNumSlices while sliceOffsets only
    // grows in copy*SliceData (e.g. src/h264.c:88 vs :99; same in hevc/mpeg2/vp8/vp9), so a
    // slice-param buffer without a following data buffer leaves nNumSlices > offsets built and
    // real NVDEC over-reads the same heap entries.
    // The stub is MORE lenient than NVDEC in one respect: a NULL array with a non-zero count is
    // skipped here, where NVDEC would dereference it.
    uint32_t h = 2166136261u;
    if (p->pBitstreamData != NULL)
    for (unsigned int i = 0; i < p->nBitstreamDataLen; i++) {
        h = (h ^ p->pBitstreamData[i]) * 16777619u;
    }
    uint32_t oh = 0;
    if (p->pSliceDataOffsets != NULL)
    for (unsigned int i = 0; i < p->nNumSlices; i++) {
        oh = oh * 31u + p->pSliceDataOffsets[i];
    }
    nvfuzz_sink += h + oh;
    if (nvfuzz_trace) {
        printf("decode idx=%d len=%u slices=%u fnv=%08x offs=%08x %ux%u\n", p->CurrPicIdx,
               p->nBitstreamDataLen, p->nNumSlices, h, oh, p->PicWidthInMbs, p->FrameHeightInMbs);
    }
    return CUDA_SUCCESS;
}
static CUresult CUDAAPI s_cuvidMapVideoFrame(CUvideodecoder d, int idx, unsigned long long *dp,
                                             unsigned int *pitch, CUVIDPROCPARAMS *pp) {
    (void) d; (void) idx; (void) pp; *dp = 0x4000; *pitch = 64; return CUDA_SUCCESS;
}
static CUresult CUDAAPI s_cuvidUnmapVideoFrame(CUvideodecoder d, unsigned long long dp) {
    (void) d; (void) dp; return CUDA_SUCCESS;
}
static CUresult CUDAAPI s_cuvidCtxLockCreate(CUvideoctxlock *l, CUcontext c) {
    (void) c; *l = NULL; return CUDA_SUCCESS;
}
// Symbols the driver loads but never calls on the decode path; never invoked.
static CUresult CUDAAPI s_unused(void) { abort(); }

static int nvfuzz_lib_tag;

void *nvfuzz_dlopen(const char *path, int flags);
void *nvfuzz_dlsym(void *lib, const char *name);
int nvfuzz_dlclose(void *lib);

void *nvfuzz_dlopen(const char *path, int flags) {
    (void) flags;
    if (path != NULL && (strstr(path, "libcuda") != NULL || strstr(path, "libnvcuvid") != NULL)) {
        return &nvfuzz_lib_tag;
    }
    return NULL;
}
int nvfuzz_dlclose(void *lib) { (void) lib; return 0; }

#define STUB(n) { #n, (void *) s_##n }
static const struct { const char *name; void *fn; } nvfuzz_syms[] = {
    STUB(cuInit), STUB(cuDeviceGet), STUB(cuCtxCreate), STUB(cuCtxDestroy), STUB(cuCtxPushCurrent),
    STUB(cuCtxPopCurrent), STUB(cuGetErrorString), STUB(cuMemAlloc), STUB(cuMemFree), STUB(cuMemcpy2D),
    STUB(cuMemcpy2DAsync), STUB(cuStreamSynchronize), STUB(cuModuleUnload), STUB(cuArrayDestroy),
    STUB(cuvidGetDecoderCaps), STUB(cuvidCreateDecoder), STUB(cuvidDestroyDecoder),
    STUB(cuvidReconfigureDecoder), STUB(cuvidDecodePicture), STUB(cuvidMapVideoFrame),
    STUB(cuvidUnmapVideoFrame), STUB(cuvidCtxLockCreate),
};

void *nvfuzz_dlsym(void *lib, const char *name) {
    if (lib != &nvfuzz_lib_tag || name == NULL) {
        return NULL;
    }
    // ffnvcodec asks for versioned names (cuCtxCreate_v2, cuvidMapVideoFrame64, ...).
    char base[128];
    snprintf(base, sizeof(base), "%s", name);
    size_t n = strlen(base);
    if (n > 3 && strcmp(base + n - 3, "_v2") == 0) base[n - 3] = 0;
    else if (n > 3 && strcmp(base + n - 3, "_v3") == 0) base[n - 3] = 0;
    else if (n > 2 && strcmp(base + n - 2, "64") == 0) base[n - 2] = 0;
    if (strcmp(name, "cuDeviceTotalMem_v2") == 0) {
        return NULL;  // optional; the driver falls back to its default cache size
    }
    for (size_t i = 0; i < sizeof(nvfuzz_syms) / sizeof(nvfuzz_syms[0]); i++) {
        if (strcmp(base, nvfuzz_syms[i].name) == 0) {
            return nvfuzz_syms[i].fn;
        }
    }
    return (void *) s_unused;
}

/* ------------------------------------------------------------------ stub export backend ---- */

static bool b_init(NVDriver *drv) { (void) drv; return true; }
static void b_release(NVDriver *drv) { (void) drv; }
static bool b_export(NVDriver *drv, CUdeviceptr ptr, NVSurface *surface, uint32_t pitch) {
    (void) drv; (void) ptr; (void) pitch;
    nvSetSurfaceResolving(surface, false);
    return true;
}
static void b_detach(NVDriver *drv, NVSurface *surface) { (void) drv; (void) surface; }
static bool b_realise(NVDriver *drv, NVSurface *surface) { (void) drv; (void) surface; return false; }
static bool b_fill(NVDriver *drv, NVSurface *surface, VADRMPRIMESurfaceDescriptor *desc) {
    (void) drv; (void) surface; (void) desc; return false;
}
static void b_destroyAll(NVDriver *drv) { (void) drv; }

const NVBackend DIRECT_BACKEND = {
    .name = "fuzz", .initExporter = b_init, .releaseExporter = b_release, .exportCudaPtr = b_export,
    .detachBackingImageFromSurface = b_detach, .realiseSurface = b_realise,
    .fillExportDescriptor = b_fill, .destroyAllBackingImage = b_destroyAll,
};
const NVBackend EGL_BACKEND = {
    .name = "fuzz-egl", .initExporter = b_init, .releaseExporter = b_release, .exportCudaPtr = b_export,
    .detachBackingImageFromSurface = b_detach, .realiseSurface = b_realise,
    .fillExportDescriptor = b_fill, .destroyAllBackingImage = b_destroyAll,
};

/* ------------------------------------------------------------------ per-codec tables ------- */

typedef struct { VABufferType type; size_t elem; bool sliceParam; } BufSpec;

#if defined(NVFUZZ_CODEC_JPEG)
static const VAProfile kProfiles[] = { VAProfileJPEGBaseline };
static const BufSpec kBufs[] = {
    { VAPictureParameterBufferType, sizeof(VAPictureParameterBufferJPEGBaseline), false },
    { VAIQMatrixBufferType, sizeof(VAIQMatrixBufferJPEGBaseline), false },
    { VAHuffmanTableBufferType, sizeof(VAHuffmanTableBufferJPEGBaseline), false },
    { VASliceParameterBufferType, sizeof(VASliceParameterBufferJPEGBaseline), true },
    { VASliceDataBufferType, 0, false },
};
#elif defined(NVFUZZ_CODEC_VC1)
static const VAProfile kProfiles[] = { VAProfileVC1Simple, VAProfileVC1Main, VAProfileVC1Advanced };
static const BufSpec kBufs[] = {
    { VAPictureParameterBufferType, sizeof(VAPictureParameterBufferVC1), false },
    { VASliceParameterBufferType, sizeof(VASliceParameterBufferVC1), true },
    { VASliceDataBufferType, 0, false },
    { VABitPlaneBufferType, 0, false },
};
#elif defined(NVFUZZ_CODEC_AV1)
static const VAProfile kProfiles[] = { VAProfileAV1Profile0, VAProfileAV1Profile1 };
static const BufSpec kBufs[] = {
    { VAPictureParameterBufferType, sizeof(VADecPictureParameterBufferAV1), false },
    { VASliceParameterBufferType, sizeof(VASliceParameterBufferAV1), true },
    { VASliceDataBufferType, 0, false },
};
#elif defined(NVFUZZ_CODEC_HEVC)
static const VAProfile kProfiles[] = { VAProfileHEVCMain, VAProfileHEVCMain10, VAProfileHEVCMain12,
                                       VAProfileHEVCMain444, VAProfileHEVCMain444_10, VAProfileHEVCMain444_12 };
static const BufSpec kBufs[] = {
    { VAPictureParameterBufferType, sizeof(VAPictureParameterBufferHEVCExtension), false },
    { VAIQMatrixBufferType, sizeof(VAIQMatrixBufferHEVC), false },
    { VASliceParameterBufferType, sizeof(VASliceParameterBufferHEVC), true },
    { VASliceDataBufferType, 0, false },
};
#elif defined(NVFUZZ_CODEC_VP9)
static const VAProfile kProfiles[] = { VAProfileVP9Profile0, VAProfileVP9Profile1, VAProfileVP9Profile2,
                                       VAProfileVP9Profile3 };
static const BufSpec kBufs[] = {
    { VAPictureParameterBufferType, sizeof(VADecPictureParameterBufferVP9), false },
    { VASliceParameterBufferType, sizeof(VASliceParameterBufferVP9), true },
    { VASliceDataBufferType, 0, false },
};
#elif defined(NVFUZZ_CODEC_VP8)
static const VAProfile kProfiles[] = { VAProfileVP8Version0_3 };
static const BufSpec kBufs[] = {
    { VAPictureParameterBufferType, sizeof(VAPictureParameterBufferVP8), false },
    { VAIQMatrixBufferType, sizeof(VAIQMatrixBufferVP8), false },
    { VAProbabilityBufferType, sizeof(VAProbabilityDataBufferVP8), false },
    { VASliceParameterBufferType, sizeof(VASliceParameterBufferVP8), true },
    { VASliceDataBufferType, 0, false },
};
#elif defined(NVFUZZ_CODEC_H264)
static const VAProfile kProfiles[] = { VAProfileH264ConstrainedBaseline, VAProfileH264Main, VAProfileH264High };
static const BufSpec kBufs[] = {
    { VAPictureParameterBufferType, sizeof(VAPictureParameterBufferH264), false },
    { VAIQMatrixBufferType, sizeof(VAIQMatrixBufferH264), false },
    { VASliceParameterBufferType, sizeof(VASliceParameterBufferH264), true },
    { VASliceDataBufferType, 0, false },
};
#elif defined(NVFUZZ_CODEC_MPEG2)
static const VAProfile kProfiles[] = { VAProfileMPEG2Simple, VAProfileMPEG2Main };
static const BufSpec kBufs[] = {
    { VAPictureParameterBufferType, sizeof(VAPictureParameterBufferMPEG2), false },
    { VAIQMatrixBufferType, sizeof(VAIQMatrixBufferMPEG2), false },
    { VASliceParameterBufferType, sizeof(VASliceParameterBufferMPEG2), true },
    { VASliceDataBufferType, 0, false },
};
#else
#error "define NVFUZZ_CODEC_<JPEG|VC1|AV1|HEVC|VP9|VP8|H264|MPEG2>"
#endif

#define NBUFS (sizeof(kBufs) / sizeof(kBufs[0]))
#define NPROFILES (sizeof(kProfiles) / sizeof(kProfiles[0]))
#define MAX_SURFACES 40
#define MAX_PENDING 16
#define MAX_PIC_BUFFERS 256

typedef struct { const uint8_t *p; size_t n; } Reader;
static bool rd_u8(Reader *r, uint8_t *v) { if (r->n < 1) return false; *v = *r->p++; r->n--; return true; }
static bool rd_u16(Reader *r, uint16_t *v) {
    if (r->n < 2) return false; *v = (uint16_t) (r->p[0] | (r->p[1] << 8)); r->p += 2; r->n -= 2; return true;
}

VAStatus __vaDriverInit_1_0(VADriverContextP ctx);
int LLVMFuzzerInitialize(int *argc, char ***argv);
int LLVMFuzzerInitialize(int *argc, char ***argv) {
    (void) argc; (void) argv;
    nvfuzz_trace = getenv("NVFUZZ_TRACE") != NULL;
    return 0;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    Reader r = { data, size };
    uint8_t profSel, flags, nsurf, rtSel;
    uint16_t w16, h16;
    if (!rd_u8(&r, &profSel) || !rd_u8(&r, &flags) || !rd_u16(&r, &w16) || !rd_u16(&r, &h16) ||
        !rd_u8(&r, &nsurf) || !rd_u8(&r, &rtSel)) {
        return -1;
    }

    int result = 0;
    struct VADriverContext ctx;
    struct VADriverVTable vtable;
    struct VADriverVTableVPP vtableVpp;
    memset(&ctx, 0, sizeof(ctx));
    memset(&vtable, 0, sizeof(vtable));
    memset(&vtableVpp, 0, sizeof(vtableVpp));
    ctx.vtable = &vtable;
    ctx.vtable_vpp = &vtableVpp;
    nvfuzz_caps_unsupported = false;
    if (__vaDriverInit_1_0(&ctx) != VA_STATUS_SUCCESS) {
        return 0;
    }
    struct VADriverVTable *vt = ctx.vtable;
    // flags bit0: the GPU reports the codec unsupported from here on (driver keeps its cached profile
    // list from init, as when caps change between init and config creation).
    nvfuzz_caps_unsupported = (flags & 1) != 0;

    VAProfile profile = kProfiles[profSel % NPROFILES];
    unsigned int width = 16 + (w16 % 4081), height = 16 + (h16 % 4081);
    unsigned int numSurfaces = 1 + (nsurf % MAX_SURFACES);

    VAConfigAttrib attr = { .type = VAConfigAttribRTFormat };
    VAConfigID config = VA_INVALID_ID;
    VAContextID context = VA_INVALID_ID;
    VASurfaceID surfaces[MAX_SURFACES];
    bool alive[MAX_SURFACES];
    unsigned int surfacesCreated = 0;
    VABufferID picBuffers[MAX_PIC_BUFFERS];
    unsigned int numPicBuffers = 0;
    VABufferID pending[MAX_PENDING];
    int numPending = 0;
    bool inPicture = false;
    unsigned int target = 0;
    const uint8_t *lastSliceParam = NULL;
    size_t lastSliceParamCount = 0, lastSliceParamElem = 0;

    if (vt->vaGetConfigAttributes(&ctx, profile, VAEntrypointVLD, &attr, 1) != VA_STATUS_SUCCESS ||
        attr.value == VA_ATTRIB_NOT_SUPPORTED || attr.value == 0) {
        goto out;
    }
    {
        // pick one RT format the driver advertises
        unsigned int bits[32], nb = 0;
        for (unsigned int i = 0; i < 32; i++) if (attr.value & (1u << i)) bits[nb++] = 1u << i;
        attr.value = bits[rtSel % nb];
    }
    if (vt->vaCreateConfig(&ctx, profile, VAEntrypointVLD, &attr, 1, &config) != VA_STATUS_SUCCESS) {
        goto out;
    }
    if (vt->vaCreateSurfaces2(&ctx, attr.value, width, height, surfaces, numSurfaces, NULL, 0) != VA_STATUS_SUCCESS) {
        goto out;
    }
    surfacesCreated = numSurfaces;
    for (unsigned int i = 0; i < numSurfaces; i++) alive[i] = true;
    if (vt->vaCreateContext(&ctx, config, width, height, VA_PROGRESSIVE, surfaces, numSurfaces, &context) != VA_STATUS_SUCCESS) {
        context = VA_INVALID_ID;
        goto out;
    }
    if (vt->vaBeginPicture(&ctx, context, surfaces[target]) != VA_STATUS_SUCCESS) {
        goto out;
    }
    inPicture = true;

    uint8_t op;
    while (rd_u8(&r, &op)) {
        switch (op % 5) {
        case 0: {  // CREATE
            uint8_t sel; uint16_t len;
            if (!rd_u8(&r, &sel) || !rd_u16(&r, &len)) goto done_ops;
            size_t take = len < r.n ? len : r.n;
            const BufSpec *spec = &kBufs[sel % NBUFS];
            unsigned int elems = 1;
            size_t bufSize = take;
            if (spec->elem != 0) {
                elems = spec->sliceParam ? (unsigned int) (take / spec->elem) : 1;
                if (elems == 0) elems = 1;
                if (elems > 64) elems = 64;
                bufSize = spec->elem;  // per-element size, as vaCreateBuffer takes it
            } else if (take == 0) {
                goto done_ops;
            }
            size_t total = bufSize * elems;
            uint8_t *tmp = calloc(1, total);
            if (tmp == NULL) goto done_ops;
            memcpy(tmp, r.p, take < total ? take : total);
            r.p += take; r.n -= take;
            if (spec->type == VASliceDataBufferType && lastSliceParam == NULL) {
                free(tmp);
                result = -1;  // slice data with no slice-parameter buffer in this picture (see header)
                goto done_ops;
            }
            if (spec->type == VASliceDataBufferType) {
                for (size_t i = 0; i < lastSliceParamCount; i++) {
                    const VASliceParameterBufferBase *b =
                        (const VASliceParameterBufferBase *) (lastSliceParam + i * lastSliceParamElem);
                    if ((uint64_t) b->slice_data_offset + b->slice_data_size > total) {
                        free(tmp);
                        result = -1;  // violates the VA slice-data contract (see header)
                        goto done_ops;
                    }
                }
            }
            if (numPicBuffers >= MAX_PIC_BUFFERS) { free(tmp); goto done_ops; }
            VABufferID id;
            VAStatus st = vt->vaCreateBuffer(&ctx, context, spec->type, (unsigned int) bufSize, elems, tmp, &id);
            free(tmp);
            if (st != VA_STATUS_SUCCESS) break;
            picBuffers[numPicBuffers++] = id;
            if (spec->sliceParam) {
                // remember the client-side copy for the contract check above
                void *mapped = NULL;
                if (vt->vaMapBuffer(&ctx, id, &mapped) == VA_STATUS_SUCCESS) {
                    lastSliceParam = mapped; lastSliceParamCount = elems; lastSliceParamElem = spec->elem;
                    vt->vaUnmapBuffer(&ctx, id);
                }
            }
            if (numPending == MAX_PENDING) {
                vt->vaRenderPicture(&ctx, context, pending, numPending);
                numPending = 0;
            }
            pending[numPending++] = id;
            break;
        }
        case 1:  // RENDER
            if (numPending) vt->vaRenderPicture(&ctx, context, pending, numPending);
            numPending = 0;
            break;
        case 2: {  // NEXT picture
            uint8_t s;
            if (!rd_u8(&r, &s)) goto done_ops;
            if (numPending) vt->vaRenderPicture(&ctx, context, pending, numPending);
            numPending = 0;
            vt->vaEndPicture(&ctx, context);
            inPicture = false;
            vt->vaSyncSurface(&ctx, surfaces[target]);
            for (unsigned int i = 0; i < numPicBuffers; i++) vt->vaDestroyBuffer(&ctx, picBuffers[i]);
            numPicBuffers = 0;
            lastSliceParam = NULL;
            unsigned int t = s % numSurfaces;
            if (!alive[t]) goto done_ops;
            target = t;
            if (vt->vaBeginPicture(&ctx, context, surfaces[target]) != VA_STATUS_SUCCESS) goto done_ops;
            inPicture = true;
            break;
        }
        case 3: {  // DESTROY a surface that is not the current render target
            uint8_t s;
            if (!rd_u8(&r, &s)) goto done_ops;
            unsigned int t = s % numSurfaces;
            if (t == target || !alive[t]) break;
            vt->vaDestroySurfaces(&ctx, &surfaces[t], 1);
            alive[t] = false;
            break;
        }
        case 4: {  // SYNC
            uint8_t s;
            if (!rd_u8(&r, &s)) goto done_ops;
            unsigned int t = s % numSurfaces;
            if (alive[t] && t != target) vt->vaSyncSurface(&ctx, surfaces[t]);
            break;
        }
        }
    }
done_ops:
    if (inPicture) {
        if (result == 0 && numPending) vt->vaRenderPicture(&ctx, context, pending, numPending);
        vt->vaEndPicture(&ctx, context);
        vt->vaSyncSurface(&ctx, surfaces[target]);
    }
    for (unsigned int i = 0; i < numPicBuffers; i++) vt->vaDestroyBuffer(&ctx, picBuffers[i]);
out:
    if (context != VA_INVALID_ID) vt->vaDestroyContext(&ctx, context);
    for (unsigned int i = 0; i < surfacesCreated; i++) {
        if (alive[i]) vt->vaDestroySurfaces(&ctx, &surfaces[i], 1);
    }
    if (config != VA_INVALID_ID) vt->vaDestroyConfig(&ctx, config);
    vt->vaTerminate(&ctx);
    return result;
}
