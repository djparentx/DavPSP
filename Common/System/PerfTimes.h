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

// DavPSP performance counters written by the GPU backends (Common) and read by Core/PerfCounters.
// Header only, so Common does not need to link against Core.

#include <atomic>
#include <chrono>
#include <cstdint>

#ifndef _WIN32
#include <pthread.h>
#include <time.h>
#endif

namespace perf {

// Present call time (vkQueuePresentKHR / SDL_GL_SwapWindow), render thread.
inline std::atomic<uint64_t> g_presentNs{ 0 };
inline std::atomic<uint64_t> g_presentMaxNs{ 0 };
inline std::atomic<uint32_t> g_presentCount{ 0 };
// Time the emulation thread waits for the render thread / GPU in BeginFrame.
inline std::atomic<uint64_t> g_syncWaitNs{ 0 };
// CPU clock of the render thread, -1 when it has no thread of its own.
inline std::atomic<int> g_renderClock{ -1 };
// Audio resampler underruns (audio thread).
inline std::atomic<uint32_t> g_audioUnderruns{ 0 };

inline uint64_t SecondsToNs(double seconds) {
	return seconds > 0.0 ? (uint64_t)(seconds * 1000000000.0) : 0;
}

inline void AddPresent(double seconds) {
	const uint64_t ns = SecondsToNs(seconds);
	g_presentNs.fetch_add(ns, std::memory_order_relaxed);
	g_presentCount.fetch_add(1, std::memory_order_relaxed);
	uint64_t prev = g_presentMaxNs.load(std::memory_order_relaxed);
	while (ns > prev && !g_presentMaxNs.compare_exchange_weak(prev, ns, std::memory_order_relaxed)) {
	}
}

// GPU time per Vulkan step (render pass, copy, blit, readback), from timestamp queries. Set by Core/PerfCounters
// in the diagnostics build; when set, the Vulkan backend turns timestamps on every frame.
inline void (*g_gpuStepCallback)(const char *description, double milliseconds) = nullptr;
// TEMPORARY diagnostics (gpupass depth columns), render thread: per Vulkan render step, what it does with depth and
// stencil; and, when a later step replaces or reads the depth/stencil a step stored, whether it was read first.
struct GpuStepDepth {
	uint32_t draws = 0;
	uint32_t depthTest = 0;    // draws that compare depth (test on, compare not ALWAYS)
	uint32_t depthWrite = 0;   // draws that write depth
	uint32_t stencil = 0;      // draws with the stencil test on
	int firstClear = -1;       // aspects of a clear before the first draw (VK_IMAGE_ASPECT_*), -1 = a draw came first or none
};
inline void (*g_gpuStepDepthCallback)(const char *description, const GpuStepDepth &d) = nullptr;
inline void (*g_gpuDepthReadCallback)(const char *storedByDescription, bool read) = nullptr;

// TEMPORARY diagnostics (hitch columns): parts of Vulkan texture builds, any thread. Taken per host frame by
// Core/PerfCounters. createNs = image create (vmaCreateImage and view), pushNs = upload buffer space, decodeNs = decode
// into it. vmaBlocks/vmaBlockBytes = new device memory blocks VMA allocated (any resource).
inline std::atomic<uint64_t> g_texCreateNs{ 0 };
inline std::atomic<uint64_t> g_texPushNs{ 0 };
inline std::atomic<uint64_t> g_texDecodeNs{ 0 };
inline std::atomic<uint32_t> g_vmaBlocks{ 0 };
inline std::atomic<uint64_t> g_vmaBlockBytes{ 0 };
inline std::atomic<uint32_t> g_vmaFrees{ 0 };  // device memory blocks VMA freed (any resource)

inline uint64_t NowNs() {
	return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Adds the scope's duration to an accumulator.
struct NsScope {
	std::atomic<uint64_t> &acc;
	const uint64_t start;
	explicit NsScope(std::atomic<uint64_t> &a) : acc(a), start(NowNs()) {}
	~NsScope() { acc.fetch_add(NowNs() - start, std::memory_order_relaxed); }
};

// VulkanRenderManager::BindFramebufferAsRenderTarget (GE or emulation thread): rebinds of the framebuffer already being
// rendered (with the number of step commands they scan) and binds that start a new render step.
inline std::atomic<uint32_t> g_fbBindSame{ 0 };
inline std::atomic<uint32_t> g_fbBindNewStep{ 0 };
inline std::atomic<uint64_t> g_fbBindScanned{ 0 };

inline void OnFbBind(bool sameFb, int commandsScanned) {
	if (sameFb) {
		g_fbBindSame.fetch_add(1, std::memory_order_relaxed);
		g_fbBindScanned.fetch_add(commandsScanned > 0 ? (uint64_t)commandsScanned : 0, std::memory_order_relaxed);
	} else {
		g_fbBindNewStep.fetch_add(1, std::memory_order_relaxed);
	}
}

// VulkanQueueRunner::ApplyDepthStoreDiscard (render thread): render passes whose depth/stencil store is not needed
// (the next pass on the framebuffer clears it), and of those, how many were set to DONT_CARE (DAVPSP_DEPTHDISCARD=1).
inline std::atomic<uint32_t> g_dsDiscardPossible{ 0 };
inline std::atomic<uint32_t> g_dsDiscardApplied{ 0 };

// Audio time-stretch (audio thread): SoundTouch time, calls, tempo (x1000, summed and minimum), frames in/out, frames padded.
inline std::atomic<uint64_t> g_stretchNs{ 0 };
inline std::atomic<uint32_t> g_stretchCalls{ 0 };
inline std::atomic<uint64_t> g_stretchTempoSum{ 0 };
inline std::atomic<uint32_t> g_stretchTempoMin{ 100000 };
inline std::atomic<uint64_t> g_stretchFramesIn{ 0 };
inline std::atomic<uint64_t> g_stretchFramesOut{ 0 };
inline std::atomic<uint64_t> g_stretchFramesPadded{ 0 };

inline void OnStretchMix(uint64_t ns, float tempo, uint32_t framesIn, uint32_t framesOut, uint32_t framesPadded) {
	g_stretchNs.fetch_add(ns, std::memory_order_relaxed);
	g_stretchCalls.fetch_add(1, std::memory_order_relaxed);
	const uint32_t t = (uint32_t)(tempo * 1000.0f + 0.5f);
	g_stretchTempoSum.fetch_add(t, std::memory_order_relaxed);
	uint32_t cur = g_stretchTempoMin.load(std::memory_order_relaxed);
	while (t < cur && !g_stretchTempoMin.compare_exchange_weak(cur, t, std::memory_order_relaxed)) {
	}
	g_stretchFramesIn.fetch_add(framesIn, std::memory_order_relaxed);
	g_stretchFramesOut.fetch_add(framesOut, std::memory_order_relaxed);
	g_stretchFramesPadded.fetch_add(framesPadded, std::memory_order_relaxed);
}

inline void AddSyncWait(double seconds) {
	g_syncWaitNs.fetch_add(SecondsToNs(seconds), std::memory_order_relaxed);
}

// Call on the thread that does the rendering work.
inline void RegisterRenderThread() {
#ifndef _WIN32
	clockid_t cid;
	if (pthread_getcpuclockid(pthread_self(), &cid) == 0)
		g_renderClock.store((int)cid, std::memory_order_relaxed);
#endif
}

inline void UnregisterRenderThread() {
	g_renderClock.store(-1, std::memory_order_relaxed);
}

}  // namespace perf
