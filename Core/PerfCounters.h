// Copyright (c) 2026- DavPSP Project, based on PPSSPP.

// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, version 2.0 or later versions.

// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License 2.0 for more details.

// A copy of the GPL 2.0 should have been included with the program.
// If not, see http://www.gnu.org/licenses/

#pragma once

// DavPSP performance counters for the on-screen CPU/GPU overlay.
// Modeled on DavCast's perf_counters. Everything here runs on the emulation thread
// (the thread that calls NativeFrame) unless noted.

#include <cstdint>

#include "Core/Opcode.h"

struct GPUStatistics;
struct HLEFunction;

namespace perf {

// Once per host frame, from NativeFrame. Publishes the values once a second.
void OnHostFrame();
// Emulated vblank.
void OnVblank();
// A new game frame was sent to the screen.
void OnActualFlip();
// Frameskip dropped a frame.
void OnSkippedFrame();
// Per host frame GPU statistics, read just before they are reset.
void OnGpuStats(const GPUStatistics &stats);

float GetMinFrameTime();
float GetAvgFrameTime();
float GetMaxFrameTime();
float GetEmuCpuUsage();
float GetEmuCpuTime();
// Negative when the render thread is not known (render work runs on the emulation thread).
float GetRendCpuUsage();
float GetRendCpuTime();

// TEMPORARY diagnostics hooks, remove after optimization. All on the emulation thread.

// One HLE syscall and how long it took.
void OnSyscall(const HLEFunction *func, double seconds);
// The ARM64 JIT calls this instead of the interpreter function for instructions it can't compile.
void CountedInterpret(Memory::Opcode op);
void OnJitBlockCompiled(uint32_t guestAddr);
void OnJitBlockDestroyed();
// MIPSState::InvalidateICache: caller = native return address; blocks it destroys are counted against it.
void OnJitInvalidateBegin(uintptr_t caller);
void OnJitInvalidateEnd();
// Time spent in the JIT compiler (Arm64Jit::Compile), ms.
void OnJitCompileTime(double ms);
void OnJitCacheClear();

// Where a texture invalidation came from. Set with InvSourceScope around gpu->InvalidateCache().
enum InvSource {
	INV_SRC_OTHER,
	INV_SRC_DCACHE,     // sceKernelDcache* HLE
	INV_SRC_REPLACE,    // replaced game functions (ReplaceTables)
	INV_SRC_BLOCKXFER,  // GE block transfer
	INV_SRC_GECOPY,     // GPU memcpy/memset/update paths
	INV_SRC_PGF,        // font rendering
	INV_SRC_COUNT,
};
class InvSourceScope {
public:
	explicit InvSourceScope(InvSource src);
	~InvSourceScope();
private:
	InvSource prev_;
	double start_;
};
// The invalidation source open on the calling thread (the GE thread runs queued invalidations under it).
InvSource CurrentInvSource();
// GE thread (GPU/GeWorker.h) start and end: adds it to and removes it from the hot PC sampler (DAVPSP_HOTPC=1).
void OnGeThreadStart();
void OnGeThreadEnd();
// A cached texture was marked invalid (counted under the current InvSourceScope).
void OnTexInvalidated();
// A cached texture's content changed (hash mismatch) and it is reloaded.
void OnTexContentChanged();

// Per submitted primitive: vertex type and whether skinning is done in the decoder.
void OnPrimSubmitted(uint32_t vertType, bool skinInDecode);
void OnVertexDecoderMiss();

// Force 30 FPS: a flip was delayed by this many microseconds.
void OnForce30Delay(int64_t us);
// The game waited for vblank(s).
void OnVblankWait(int vblanks);
// 1 = no 30 FPS cheat found, 2 = cheat from the game's cheat ini, 3 = cheat from cheat.db.
void SetForce30CheatState(int state);

// Scene marker hotkey: writes a marker line into the logs.
void Mark();

// GE diagnostics (all on the emulation thread).
// GE command that is about to run (FastRunLoop): a draw flush that follows is counted under it.
extern int geCurrentCmd;
inline void SetGeCmd(int cmd) { geCurrentCmd = cmd; }
// A draw flush with vertices (DrawEngine Flush): counted under the current GE command. caller = return address of
// Flush(); flushes outside the GE command loop are also counted by caller (flushsite lines).
void OnDrawFlush(void *caller);
#if defined(__GNUC__) || defined(__clang__)
#define PERF_CALLER_ADDR() __builtin_return_address(0)
#else
#define PERF_CALLER_ADDR() ((void *)nullptr)
#endif
// The flushed draw used software transform; prim type and whether lighting was on.
void OnSoftDraw(int prim, bool lighting);
// TEMPORARY diagnostics (drawst lines), GE thread: one hardware-transform draw into the render target at fbAddr, with the
// fragment shader discarding for alpha test / color test, or writing alpha 0 instead (discardToZero), and pipeline state.
void OnDrawState(uint32_t fbAddr, bool alphaTest, bool colorTest, bool discardToZero, bool blend, bool depthTest, bool depthWrite, bool stencil, int vertexCount);
// Why a software-transform draw could not use hardware transform (first reason that holds), with its vertex count.
enum SoftXformReason { SWXF_CONFIG = 0, SWXF_THROUGH, SWXF_RECT, SWXF_POINTS, SWXF_LINES, SWXF_FLAT, SWXF_COUNT };
void OnSoftXform(int reason, int verts);
// Prim type of a submitted prim (after KEEP_PREVIOUS is resolved).
void OnPrimType(int prim);
// A texture hash over sizeBytes of RAM (format, width, height of the texture).
void OnTexHash(int format, int w, int h, uint32_t sizeBytes);
// A full texture re-hash found the same data as before.
void OnTexHashSame();
// A texture hash was skipped (already hashed this frame, not invalidated since).
void OnTexHashSkip();
// One in 64 skipped hashes is checked with a real hash; changed = the skip would have missed new data.
void OnTexHashVerify(bool changed);
// The current CLUT was re-hashed (Vulkan UpdateCurrentClut); same = identical content to the previous CLUT.
// hash = content hash, palFormat = GEPaletteFormat (0 565, 1 5551, 2 4444, 3 8888), bytes = bytes hashed.
void OnClutUpdate(bool same, uint32_t hash, int palFormat, uint32_t bytes);
// DAVPSP_CLUTSKIP=1: a LOADCLUT; skipped = same data as the loaded CLUT, so the batched draws were not flushed.
void OnClutLoad(bool skipped);
// DAVPSP_HWLINES=1: a hardware-transform line draw with this many vertices (GE thread).
void OnHwLineDraw(int verts);
// Vulkan device: wideLines feature available and maximum line width (once, at device init).
void SetLineCaps(bool wideLines, float maxWidth);
// One flush whose vertex decode took over 5 ms: total ms, ms for the vertex part, vertices decoded, vertices drawn,
// GE vertex type, prim (GE thread).
void OnBigDecode(double ms, double vertMs, int decodedVerts, int drawVerts, uint32_t vtype, int prim);
// One ApplyTexture over 5 ms: ms, texture size, GE texture format, max mip level (GE thread).
void OnBigTex(double ms, int w, int h, int format, int maxLevel);
// sceGeListEnQueue/EnQueueHead list address; sceGeDrawSync (drawSync) / sceGeListSync start (wait = mode 0) and end.
void OnGeEnqueue(uint32_t listAddr);
void OnGeSyncBegin(bool drawSync, bool wait);
void OnGeSyncEnd();
// SetTexture with an indexed (CLUT) texture format: 4 = CLUT4, 5 = CLUT8, 6 = CLUT16, 7 = CLUT32.
void OnClutTexture(int texFormat);
// TEMPORARY diagnostics (hitch columns), any thread: a texture built (decoded and uploaded), level 0 size, host ms.
void OnTexBuild(int texFormat, int w, int h, double ms);
// Bounding-box culling test in Execute_Prim; passed = drawn.
void OnBBoxTest(bool passed);
// Vertices decoded: path 0 = hand-written NEON, 1 = vertex JIT, 2 = C steps; vtype = GE vertex type, size = PSP vertex bytes.
void OnDecodeVerts(int path, int count, uint32_t vtype, int size);
// DAVPSP_HAZARD=1 (read once, default off): PSP memory the GE read (vertices, texture, CLUT, display list), hashed when read;
// re-hashed at the next sceGeListEnQueue to count ranges the CPU changed after the GE read them (hazard lines).
enum HazardType { HZ_VERT, HZ_TEX, HZ_CLUT, HZ_LIST, HZ_COUNT };
extern const bool hazardOn;
void OnHazardRead(int type, uint32_t addr, uint32_t size);
void OnHazardCheck();
// DAVPSP_OVLPROBE=1 (read once, default off, 4 KB host pages only): after each sceGeDrawSync (mode 0) the GE has finished,
// the PSP pages the GE read since the last one are write-protected until the next sceGeListEnQueue/UpdateStallAddr; the
// first CPU write into them, per type, is timed (ovl lines): how long the CPU runs before touching memory the GE read,
// i.e. how much GE work could run alongside it. Pages are unprotected on their first write. Behaviour is unchanged.
extern const bool ovlProbeOn;
extern const bool geReadTrackOn;  // hazardOn || ovlProbeOn: the GE read hooks record ranges
void OnOvlArm();
// Hang report: every syscall (emulation thread) into a ring; with no frame for 2 s a watchdog writes
// /opt/davpsp/davpsp_hang.txt (last 64 calls, counts over the ring's last 2 s, GE list states, GE thread state).
void OnSyscallTrace(const char *name, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t v0, uint32_t pc);
void OnOvlSyncCall();  // sceGeDrawSync (mode 0) entry, before waiting for the GE
void OnOvlDisarm();
// Fault handler (any thread, signal context): true = a probe page, now writable again; retry the access.
bool OnOvlFault(uintptr_t hostAddress);
// DAVPSP_RTCSPIN (sceRtcGetCurrentTick): one call; ra = caller, spin = idled to the next event, idledCycles = cycles idled,
// gapCycles = PSP cycles since the same caller's previous call returned (-1 = previous call from another caller).
void OnRtcTick(uint32_t ra, bool spin, int64_t idledCycles, int64_t gapCycles);

// GE thread estimate: display list processing (GPUCommon::ProcessDLQueue) and CPU waits on the GE
// (sceGeDrawSync / sceGeListSync). A model replays them as if the GE ran on its own core.
void GeSimWorkBegin();
void GeSimWorkEnd();
void GeSimSync(bool wait);
struct GeSimScope {
	GeSimScope() { GeSimWorkBegin(); }
	~GeSimScope() { GeSimWorkEnd(); }
};

}  // namespace perf
