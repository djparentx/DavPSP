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

#include <cstdint>
#include <functional>

// DavPSP: display list processing (GPUCommon::ProcessDLQueue) on its own thread, behind DAVPSP_GE_THREAD=1 (Vulkan only).
// The emulation thread posts the work and keeps running the CPU. Every entry point that reads or changes GPU state
// from the emulation thread calls Barrier() first: it waits until the worker is idle, then runs the calls the worker
// deferred (CoreTiming events for GE interrupts and syncs, which are not thread-safe).
// Implemented in GPU/GPUCommon.cpp.
namespace GeWorker {

// Called from GPU_Init: vulkan = the GPU core is Vulkan. Reads DAVPSP_GE_THREAD once.
void Configure(bool vulkan);
// DAVPSP_GE_THREAD=1 and the Vulkan GPU core.
bool Enabled();
// Emulation thread: runs fn(ctx, ticks) on the worker after any queued work. Starts the thread on first use.
void Post(void (*fn)(void *ctx, uint64_t ticks), void *ctx, uint64_t ticks);
// Emulation thread: runs fn on the worker after everything already posted or queued, without waiting for it.
// Only for work whose result the emulation thread does not read (any later read goes through a Barrier).
void Queue(std::function<void()> fn);
// Waits until the worker is idle.
void WaitIdle();
// The worker has posted or queued work not yet finished.
bool IsBusy();
// The calling thread is the worker.
bool OnWorker();
// Worker: run fn on the emulation thread at the next barrier or CoreTiming::Advance, in order.
void Defer(std::function<void()> fn);
// Emulation thread: runs the deferred calls. Cheap when there are none.
void DrainDeferred();
// Emulation thread: WaitIdle + DrainDeferred, counted under who (a string literal). Does nothing on the worker or when off.
void Barrier(const char *who);
// Waits idle and ends the thread (GPU_Shutdown). The next Post starts it again.
void Stop();

// Diagnostics, emulation thread: per barrier site calls, calls that found the worker busy, ms waited; then resets.
void TakeBarrierStats(const std::function<void(const char *who, unsigned int calls, unsigned int busy, double waitMs)> &cb);
// Diagnostics: posts, queued jobs and ms the worker ran since the last call; then resets.
void TakeWorkStats(unsigned int *posts, unsigned int *queued, double *workMs);

// DAVPSP_STALLASYNC (read once in Configure): 0 = sceGeListUpdateStallAddr waits for the GE thread (default),
// 1 = it does not wait, 2 = it does not wait but runs the GE interrupts already deferred before returning,
// 3 = as 1, but a list already marked NONE/COMPLETED returns INVALID_ID/ALREADY as the waiting path does.
int StallAsyncMode();
// The worker has deferred calls (GE interrupts, syncs) not yet run on the emulation thread.
bool HasDeferred();

// DAVPSP_OVERLAP=1 (read once in Configure; GE thread on, DAVPSP_STALLASYNC off, 4 KB pages): sceGeDrawSync returns
// while the GE thread still runs the queued lists. GPUCommon scans the queued lists for every page the GE will read
// and write-protects them (cached and uncached views); a CPU write into one waits until the GE thread is idle, then
// all protection comes off. The next barrier (any GE call) also waits and releases.
bool OverlapEnabled();
// Emulation thread, the worker busy: the scanned pages (bitmap, see OverlapPageIndex) are protected; reset(ctx) runs
// at the release, on the emulation thread (lists that completed meanwhile become free, as after a waiting DrawSync).
// Returns the number of mprotect runs.
int OverlapArm(const uint32_t *pageBits, void (*reset)(void *ctx), void *ctx);
// Page index of a PSP address for the overlap bitmap (RAM 0x08000000-0x09FFFFFF, then VRAM 0x04000000-0x041FFFFF
// with its mirrors folded), -1 = not tracked.
int OverlapPageIndex(uint32_t addr);
constexpr int OVERLAP_PAGES = (0x02000000 >> 12) + (0x00200000 >> 12);
constexpr int OVERLAP_WORDS = OVERLAP_PAGES / 32;
// Fault handler (any thread, signal context): true = an overlap page; it is writable again (after the GE thread
// finished, unless the GE thread itself is writing); retry the access.
bool OverlapFault(uintptr_t hostAddress);
// Diagnostics: one sceGeDrawSync seen by the overlap path; armed = returned early, else abort reason index.
enum OverlapAbort { OVA_ARMED, OVA_IDLE, OVA_NOLISTS, OVA_LIMIT, OVA_SIGFLOW, OVA_TRANSFER, OVA_BADADDR, OVA_DIVERGE, OVA_STACK, OVA_COUNT };
void OnOverlapSync(int reason, double scanMs, int pages);
struct OverlapStats {
	unsigned int syncs, reasons[OVA_COUNT], waits, workerWrites, releases, releasesBusy;
	double scanMs, armMs, pages, runs, waitMs, releaseMs;
};
void TakeOverlapStats(OverlapStats *out);
// Diagnostics, emulation thread: one stall update that did not wait; busy = the worker was still running earlier work,
// pending = deferred calls were waiting at that moment.
void OnStallAsync(bool busy, bool pending);
// Diagnostics: stall updates that did not wait, of those busy, of those pending, since the last call; then resets.
void TakeStallStats(unsigned int *calls, unsigned int *busy, unsigned int *pending);
// Diagnostics (stallseg): one sceGeListUpdateStallAddr with the GE thread on. wrapped = the new stall address is below
// the list's previous one, bytes = size of the released segment (0 when wrapped or unknown), hashed = hashed for the
// rewrite check (DAVPSP_STALLASYNC=1 or 2, segment up to 64 KB).
void OnStallSegment(bool wrapped, uint32_t bytes, bool hashed);
// GE thread: a hashed segment changed between sceGeListUpdateStallAddr and the GE thread reading it.
void OnStallRewrite();
// Diagnostics (stallinl), emulation thread: one list continuation after sceGeListUpdateStallAddr run on the emulation
// thread instead of the GE thread, taking ms.
void OnStallInline(double ms);
// Diagnostics: inline stall continuations and their ms since the last call; then resets.
void TakeStallInlineStats(unsigned int *calls, double *ms);
// Largest released list segment (bytes) whose continuation runs on the emulation thread; 0 = never (DAVPSP_STALLINL=0).
uint32_t StallInlineMaxBytes();
// Diagnostics (stallinl), emulation thread: a stall update's continuation was routed inline or to the GE thread.
void OnStallRoute(bool inlined, uint32_t bytes);
// Diagnostics: routed inline / to the GE thread and their bytes since the last call; then resets.
void TakeStallRouteStats(unsigned int *inlined, unsigned long long *inlineBytes, unsigned int *worker, unsigned long long *workerBytes);
// Diagnostics: stall updates, wrapped, segment bytes, hashed, rewritten since the last call; then resets.
void TakeStallSegStats(unsigned int *calls, unsigned int *wrapped, unsigned long long *bytes, unsigned int *hashed, unsigned int *rewritten);

}  // namespace GeWorker
