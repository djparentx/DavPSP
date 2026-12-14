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
#include <cstdio>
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
// Worker (DAVPSP_STALLASYNC=6): as Defer, but run only by the drain in CoreTiming::Advance, never inside a barrier.
void DeferAtAdvance(std::function<void()> fn);
// Emulation thread: runs the deferred calls. Cheap when there are none.
void DrainDeferred(bool atAdvance = false);
// TEMPORARY diagnostics: ring of the last 1024 GE thread events (any thread), dumped into the hang report.
void LogEvent(const char *what, int list, uint32_t a, uint32_t b);
void DumpEvents(FILE *f);
// Emulation thread: WaitIdle + DrainDeferred, counted under who (a string literal). Does nothing on the worker or when off.
void Barrier(const char *who);
// Waits idle and ends the thread (GPU_Shutdown). The next Post starts it again.
void Stop();

// Diagnostics, emulation thread: per barrier site calls, calls that found the worker busy, ms waited; then resets.
void TakeBarrierStats(const std::function<void(const char *who, unsigned int calls, unsigned int busy, double waitMs)> &cb);
// Diagnostics: posts, queued jobs and ms the worker ran since the last call; then resets.
void TakeWorkStats(unsigned int *posts, unsigned int *queued, double *workMs);
// Diagnostics (DAVPSP_GESPIN): jobs that woke the sleeping GE thread, jobs picked up while spinning, ms spent spinning.
void TakeSpinStats(unsigned int *wakes, unsigned int *spinHits, double *spinMs);
int SpinUs();

// DAVPSP_STALLASYNC (read once in Configure): 0 = sceGeListUpdateStallAddr waits for the GE thread (default),
// 1 = it does not wait, 2 = it does not wait but runs the GE interrupts already deferred before returning,
// 3 = as 1, but a list already marked NONE/COMPLETED returns INVALID_ID/ALREADY as the waiting path does,
// 4 = as 3, only for released segments with no command that can end, branch or interrupt the list (SIGNAL, FINISH,
// END, CALL, JUMP, BJUMP, RET, TRANSFERSTART) and only while nothing but such updates ran since the last barrier;
// everything else waits as with 0 (see GPUCommon::StallAsyncSafe),
// 5 = as 3, but the GE thread continues the list only when nothing it deferred (GE interrupts, syncs) is still waiting for
// the emulation thread; otherwise it sets the stall and defers the continuation, which then runs after those calls,
// 6 = as 5, but the deferred continuation runs only from the drain in CoreTiming::Advance, never inside a barrier.
int StallAsyncMode();
// Barriers run on the emulation thread so far. Every post of list work comes after a barrier.
uint64_t BarrierCount();
// Diagnostics, emulation thread: ms waited in barriers since the last call (hitch columns).
double TakeFrameBarrierMs();
// The worker has deferred calls (GE interrupts, syncs) not yet run on the emulation thread.
bool HasDeferred();
// Diagnostics, emulation thread: one stall update that did not wait; busy = the worker was still running earlier work,
// pending = deferred calls were waiting at that moment.
void OnStallAsync(bool busy, bool pending);
// Diagnostics: stall updates that did not wait, of those busy, of those pending, since the last call; then resets.
void TakeStallStats(unsigned int *calls, unsigned int *busy, unsigned int *pending);
// Diagnostics, emulation thread (DAVPSP_STALLASYNC=4): one stall update that waited instead, by reason.
enum Stall4Wait { S4W_SEGMENT, S4W_COMMAND, S4W_INTERRUPT, S4W_LIST, S4W_POSTED, S4W_OTHERLIST, S4W_COUNT };
void OnStall4Wait(int reason);
void TakeStall4Stats(unsigned int out[S4W_COUNT]);
// Diagnostics, GE thread (DAVPSP_STALLASYNC=5): a continuation deferred to the emulation thread.
void OnStall5Deferred();
unsigned int TakeStall5Deferred();
// Diagnostics (DAVPSP_STALLASYNC 5/6): a list held at a HANDLER_SUSPEND signal until its handler has run.
void OnSuspendHold();
unsigned int TakeSuspendHolds();
// DAVPSP_IDLEDRAIN=1 (DAVPSP_STALLASYNC 5/6 only): before the emulation thread idles to the next CoreTiming event, wait for
// the GE thread and run what it deferred, so pending GE interrupts are scheduled before time is skipped.
bool IdleDrain();
// Diagnostics (idlege), emulation thread: one idle; outstanding = GE work or deferred calls were pending when it began,
// skippedUs = emulated us the idle skipped, drains = barrier+drain rounds run first (DAVPSP_IDLEDRAIN).
void OnIdle(bool outstanding, double skippedUs, int drains);
void TakeIdleStats(unsigned int *idles, unsigned int *outstanding, double *skippedUs, double *outstandingSkippedUs, unsigned int *drains);
// Diagnostics (ivlat), emulation thread: one GE interrupt. raiseUs = emulated us from the GE reaching the signal to the
// interrupt being queued on the emulation thread, runUs = to its handler running.
void OnIntrLatency(double raiseUs, double runUs);
void TakeIntrLatency(unsigned int *count, double *raiseUsSum, double *runUsSum, double *runUsMax);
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
