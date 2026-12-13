#include "ppsspp_config.h"

#include <algorithm>  // std::remove
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <vector>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "Common/Profiler/Profiler.h"

#include "Common/GraphicsContext.h"
#include "Common/LogReporting.h"
#include "Common/Math/SIMDHeaders.h"
#include "Common/Serialize/Serializer.h"
#include "Common/Serialize/SerializeFuncs.h"
#include "Common/Serialize/SerializeList.h"
#include "Common/TimeUtil.h"
#include "Common/Thread/ThreadUtil.h"
#include "GPU/GeDisasm.h"
#include "GPU/GPU.h"
#include "GPU/GPUCommon.h"
#include "GPU/GPUState.h"
#include "GPU/GeWorker.h"
#include "GPU/Common/VertexDecoderCommon.h"
#include "GPU/Common/TextureDecoder.h"
#include "Core/Config.h"
#include "Core/PerfCounters.h"
#include "Core/Core.h"
#include "Core/CoreTiming.h"
#include "Core/Debugger/MemBlockInfo.h"
#include "Core/MemMap.h"
#include "Core/Reporting.h"
#include "Core/HLE/HLE.h"
#include "Core/HLE/ErrorCodes.h"
#include "Core/HLE/sceKernelMemory.h"
#include "Core/HLE/sceKernelInterrupt.h"
#include "Core/HLE/sceGe.h"
#include "Core/Util/PPGeDraw.h"
#include "Core/MemMapHelpers.h"
#include "GPU/Common/DrawEngineCommon.h"
#include "ext/xxhash.h"

// TEMPORARY diagnostics (stallseg): last stall address per display list, emulation thread only.
static u32 g_stallSegLast[64];
#include "GPU/Common/FramebufferManagerCommon.h"
#include "GPU/Common/TextureCacheCommon.h"
#include "GPU/Common/SoftwareTransformCommon.h"
#include "GPU/Debugger/Debugger.h"
#include "GPU/Debugger/Record.h"
#include "GPU/Debugger/Stepping.h"

bool __KernelIsDispatchEnabled();

// DavPSP: GE thread (see GPU/GeWorker.h).
namespace GeWorker {

static bool g_enabled;
static std::mutex g_lock;
static std::condition_variable g_workCv;
static std::condition_variable g_idleCv;
static std::thread g_thread;
static bool g_running;
static bool g_quit;
static std::deque<std::function<void()>> g_jobs;  // run in order
static std::atomic<bool> g_busy{ false };          // jobs queued or running
static thread_local bool t_onWorker;

static std::mutex g_deferLock;
static std::vector<std::function<void()>> g_deferred;
static std::atomic<bool> g_hasDeferred{ false };

struct BarrierTally {
	unsigned int calls = 0;
	unsigned int busy = 0;
	double waitMs = 0.0;
};
static std::mutex g_statLock;
static std::map<const char *, BarrierTally> g_barrierStats;
static unsigned int g_posts;
static unsigned int g_queued;
static int g_stallAsync;
static unsigned int g_stallCalls, g_stallBusy, g_stallPending;
static unsigned int g_segCalls, g_segWrap, g_segHashed, g_segRewrite;
static unsigned long long g_segBytes;
static unsigned int g_inlineCalls;
static double g_inlineMs;
static unsigned int g_routeInline, g_routeWorker;
static unsigned long long g_routeInlineBytes, g_routeWorkerBytes;
static uint32_t g_stallInlineMax = 512;
static double g_workMs;

// ---- DAVPSP_OVERLAP ----
static bool g_overlap;
static uint32_t g_ovlBits[OVERLAP_WORDS];          // pages protected this window (bits stay set until the next arm)
static std::atomic<bool> g_ovlArmed{ false };
static std::atomic<bool> g_ovlNeedReset{ false };  // emulation thread runs g_ovlReset at the next barrier
static void (*g_ovlReset)(void *ctx);
static void *g_ovlResetCtx;
static OverlapStats g_ovlStats;                    // g_statLock, except the fault counters below
static std::atomic<unsigned int> g_ovlWaits{ 0 }, g_ovlWorkerWrites{ 0 };
static std::atomic<int64_t> g_ovlWaitUs{ 0 };
static constexpr int OVL_RAM_PAGES = 0x02000000 >> 12;
static void OvlEndWindow(bool busyAtBarrier, double releaseStart);

void Configure(bool vulkan) {
	const char *env = getenv("DAVPSP_GE_THREAD");
	g_enabled = vulkan && env && strcmp(env, "1") == 0;
	// DAVPSP_STALLINL=0: every continuation after sceGeListUpdateStallAddr goes to the GE thread.
	const char *inl = getenv("DAVPSP_STALLINL");
	g_stallInlineMax = (inl && atoi(inl) == 0) ? 0 : 512;
	const char *stall = getenv("DAVPSP_STALLASYNC");
	g_stallAsync = stall ? atoi(stall) : 0;
	if (g_stallAsync < 0 || g_stallAsync > 3)
		g_stallAsync = 0;
	const char *ovl = getenv("DAVPSP_OVERLAP");
	g_overlap = g_enabled && g_stallAsync == 0 && ovl && atoi(ovl) != 0 && sysconf(_SC_PAGESIZE) == 4096;
}

int StallAsyncMode() {
	return g_enabled ? g_stallAsync : 0;
}

bool HasDeferred() {
	return g_hasDeferred.load(std::memory_order_acquire);
}

void OnStallAsync(bool busy, bool pending) {
	std::lock_guard<std::mutex> guard(g_statLock);
	g_stallCalls++;
	if (busy)
		g_stallBusy++;
	if (pending)
		g_stallPending++;
}

void TakeStallStats(unsigned int *calls, unsigned int *busy, unsigned int *pending) {
	std::lock_guard<std::mutex> guard(g_statLock);
	*calls = g_stallCalls;
	*busy = g_stallBusy;
	*pending = g_stallPending;
	g_stallCalls = g_stallBusy = g_stallPending = 0;
}

void OnStallSegment(bool wrapped, uint32_t bytes, bool hashed) {
	std::lock_guard<std::mutex> guard(g_statLock);
	g_segCalls++;
	if (wrapped)
		g_segWrap++;
	g_segBytes += bytes;
	if (hashed)
		g_segHashed++;
}

void OnStallRewrite() {
	std::lock_guard<std::mutex> guard(g_statLock);
	g_segRewrite++;
}

void OnStallInline(double ms) {
	std::lock_guard<std::mutex> guard(g_statLock);
	g_inlineCalls++;
	g_inlineMs += ms;
}

void TakeStallInlineStats(unsigned int *calls, double *ms) {
	std::lock_guard<std::mutex> guard(g_statLock);
	*calls = g_inlineCalls;
	*ms = g_inlineMs;
	g_inlineCalls = 0;
	g_inlineMs = 0.0;
}

uint32_t StallInlineMaxBytes() {
	return g_stallInlineMax;
}

void OnStallRoute(bool inlined, uint32_t bytes) {
	std::lock_guard<std::mutex> guard(g_statLock);
	if (inlined) {
		g_routeInline++;
		g_routeInlineBytes += bytes;
	} else {
		g_routeWorker++;
		g_routeWorkerBytes += bytes;
	}
}

void TakeStallRouteStats(unsigned int *inlined, unsigned long long *inlineBytes, unsigned int *worker, unsigned long long *workerBytes) {
	std::lock_guard<std::mutex> guard(g_statLock);
	*inlined = g_routeInline;
	*inlineBytes = g_routeInlineBytes;
	*worker = g_routeWorker;
	*workerBytes = g_routeWorkerBytes;
	g_routeInline = g_routeWorker = 0;
	g_routeInlineBytes = g_routeWorkerBytes = 0;
}

void TakeStallSegStats(unsigned int *calls, unsigned int *wrapped, unsigned long long *bytes, unsigned int *hashed, unsigned int *rewritten) {
	std::lock_guard<std::mutex> guard(g_statLock);
	*calls = g_segCalls;
	*wrapped = g_segWrap;
	*bytes = g_segBytes;
	*hashed = g_segHashed;
	*rewritten = g_segRewrite;
	g_segCalls = g_segWrap = g_segHashed = g_segRewrite = 0;
	g_segBytes = 0;
}

bool Enabled() {
	return g_enabled;
}

static void WorkerMain() {
	SetCurrentThreadName("GeThread");
	t_onWorker = true;
	perf::OnGeThreadStart();
	std::unique_lock<std::mutex> lk(g_lock);
	while (true) {
		g_workCv.wait(lk, [] { return !g_jobs.empty() || g_quit; });
		if (g_jobs.empty())
			break;
		std::function<void()> job = std::move(g_jobs.front());
		g_jobs.pop_front();
		lk.unlock();
		const double start = time_now_d();
		job();
		const double ms = (time_now_d() - start) * 1000.0;
		{
			std::lock_guard<std::mutex> guard(g_statLock);
			g_workMs += ms;
		}
		lk.lock();
		if (g_jobs.empty()) {
			g_busy.store(false, std::memory_order_release);
			g_idleCv.notify_all();
		}
	}
	lk.unlock();
	perf::OnGeThreadEnd();
}

// g_lock held: starts the thread if needed and appends a job.
static void PushLocked(std::function<void()> &&job) {
	if (!g_running) {
		g_quit = false;
		g_thread = std::thread(&WorkerMain);
		g_running = true;
	}
	g_jobs.push_back(std::move(job));
	g_busy.store(true, std::memory_order_release);
	g_workCv.notify_one();
}

void Post(void (*fn)(void *ctx, uint64_t ticks), void *ctx, uint64_t ticks) {
	{
		std::lock_guard<std::mutex> lk(g_lock);
		PushLocked([fn, ctx, ticks]() { fn(ctx, ticks); });
	}
	std::lock_guard<std::mutex> guard(g_statLock);
	g_posts++;
}

void Queue(std::function<void()> fn) {
	{
		std::lock_guard<std::mutex> lk(g_lock);
		PushLocked(std::move(fn));
	}
	std::lock_guard<std::mutex> guard(g_statLock);
	g_queued++;
}

void WaitIdle() {
	if (!g_busy.load(std::memory_order_acquire))
		return;
	std::unique_lock<std::mutex> lk(g_lock);
	g_idleCv.wait(lk, [] { return !g_busy.load(std::memory_order_acquire); });
}

bool IsBusy() {
	return g_busy.load(std::memory_order_acquire);
}

bool OnWorker() {
	return t_onWorker;
}

void Defer(std::function<void()> fn) {
	std::lock_guard<std::mutex> guard(g_deferLock);
	g_deferred.push_back(std::move(fn));
	g_hasDeferred.store(true, std::memory_order_release);
}

void DrainDeferred() {
	if (!g_hasDeferred.load(std::memory_order_acquire))
		return;
	std::vector<std::function<void()>> calls;
	{
		std::lock_guard<std::mutex> guard(g_deferLock);
		calls.swap(g_deferred);
		g_hasDeferred.store(false, std::memory_order_release);
	}
	for (auto &fn : calls)
		fn();
}

void Barrier(const char *who) {
	if (!g_enabled || t_onWorker)
		return;
	const bool busy = g_busy.load(std::memory_order_acquire);
	double waitMs = 0.0;
	const double start = time_now_d();
	if (busy) {
		WaitIdle();
		waitMs = (time_now_d() - start) * 1000.0;
	}
	if (g_overlap && (g_ovlArmed.load(std::memory_order_acquire) || g_ovlNeedReset.load(std::memory_order_acquire)))
		OvlEndWindow(busy, start);
	DrainDeferred();
	std::lock_guard<std::mutex> guard(g_statLock);
	BarrierTally &tally = g_barrierStats[who];
	tally.calls++;
	if (busy)
		tally.busy++;
	tally.waitMs += waitMs;
}

bool OverlapEnabled() {
	return g_overlap;
}

int OverlapPageIndex(uint32_t addr) {
	addr &= 0x3FFFFFFF;
	if (addr >= 0x08000000 && addr < 0x0A000000)
		return (int)((addr - 0x08000000) >> 12);
	if (addr >= 0x04000000 && addr < 0x04800000)
		return OVL_RAM_PAGES + (int)((addr & 0x001FFFFF) >> 12);
	return -1;
}

static double OvlNow() {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

// Pages [first, first + count) in the cached and uncached views. A run never crosses RAM/VRAM.
static void OvlProtectRun(int first, int count, bool protect) {
	const int prot = protect ? PROT_READ : (PROT_READ | PROT_WRITE);
	const size_t len = (size_t)count << 12;
	uintptr_t off;
	if (first < OVL_RAM_PAGES)
		off = 0x08000000 + ((uintptr_t)first << 12);
	else
		off = 0x04000000 + ((uintptr_t)(first - OVL_RAM_PAGES) << 12);
	mprotect(Memory::base + off, len, prot);
	mprotect(Memory::base + 0x40000000 + off, len, prot);
}

static int OvlProtectAll(bool protect) {
	int runs = 0, runStart = -1;
	for (int i = 0; i <= OVERLAP_PAGES; i++) {
		const bool set = i < OVERLAP_PAGES && (__atomic_load_n(&g_ovlBits[i >> 5], __ATOMIC_RELAXED) & (1u << (i & 31))) != 0;
		if (runStart >= 0 && (!set || i == OVL_RAM_PAGES)) {
			OvlProtectRun(runStart, i - runStart, protect);
			runs++;
			runStart = -1;
		}
		if (set && runStart < 0)
			runStart = i;
	}
	return runs;
}

// Unprotects everything once (whoever clears g_ovlArmed). Any thread.
static bool OvlRelease() {
	bool expected = true;
	if (!g_ovlArmed.compare_exchange_strong(expected, false, std::memory_order_acq_rel))
		return false;
	OvlProtectAll(false);
	g_ovlNeedReset.store(true, std::memory_order_release);
	return true;
}

int OverlapArm(const uint32_t *pageBits, void (*reset)(void *ctx), void *ctx) {
	const double start = OvlNow();
	int pages = 0;
	for (int w = 0; w < OVERLAP_WORDS; w++) {
		__atomic_store_n(&g_ovlBits[w], pageBits[w], __ATOMIC_RELAXED);
		pages += __builtin_popcount(pageBits[w]);
	}
	g_ovlReset = reset;
	g_ovlResetCtx = ctx;
	g_ovlArmed.store(true, std::memory_order_release);
	const int runs = OvlProtectAll(true);
	std::lock_guard<std::mutex> guard(g_statLock);
	g_ovlStats.armMs += (OvlNow() - start) * 1000.0;
	g_ovlStats.runs += runs;
	return runs;
}

bool OverlapFault(uintptr_t hostAddress) {
	if (!g_overlap || !Memory::base)
		return false;
	const uintptr_t b = (uintptr_t)Memory::base;
	if (hostAddress < b || hostAddress - b >= 0x100000000ULL)
		return false;
	const int idx = OverlapPageIndex((uint32_t)(hostAddress - b));
	if (idx < 0 || !(__atomic_load_n(&g_ovlBits[idx >> 5], __ATOMIC_ACQUIRE) & (1u << (idx & 31))))
		return false;
	if (t_onWorker || !g_ovlArmed.load(std::memory_order_acquire)) {
		// The GE thread writing (its own output), or a release in progress: just this page.
		if (t_onWorker)
			g_ovlWorkerWrites.fetch_add(1, std::memory_order_relaxed);
		OvlProtectRun(idx, 1, false);
		return true;
	}
	// A CPU write into memory the GE may still read: wait for the GE thread to finish everything queued.
	const double start = OvlNow();
	while (g_busy.load(std::memory_order_acquire)) {
		struct timespec ts{ 0, 50000 };
		nanosleep(&ts, nullptr);
	}
	if (!OvlRelease())
		OvlProtectRun(idx, 1, false);
	g_ovlWaits.fetch_add(1, std::memory_order_relaxed);
	g_ovlWaitUs.fetch_add((int64_t)((OvlNow() - start) * 1e6), std::memory_order_relaxed);
	return true;
}

void OnOverlapSync(int reason, double scanMs, int pages) {
	std::lock_guard<std::mutex> guard(g_statLock);
	g_ovlStats.syncs++;
	if (reason >= 0 && reason < OVA_COUNT)
		g_ovlStats.reasons[reason]++;
	g_ovlStats.scanMs += scanMs;
	if (reason == OVA_ARMED)
		g_ovlStats.pages += pages;
}

void TakeOverlapStats(OverlapStats *out) {
	std::lock_guard<std::mutex> guard(g_statLock);
	*out = g_ovlStats;
	out->waits = g_ovlWaits.exchange(0);
	out->workerWrites = g_ovlWorkerWrites.exchange(0);
	out->waitMs = g_ovlWaitUs.exchange(0) / 1000.0;
	g_ovlStats = OverlapStats{};
}

// Emulation thread, the worker idle: the overlap window ends (protection off, completed lists freed).
static void OvlEndWindow(bool busyAtBarrier, double releaseStart) {
	const bool released = OvlRelease();
	if (g_ovlNeedReset.exchange(false, std::memory_order_acq_rel) && g_ovlReset)
		g_ovlReset(g_ovlResetCtx);
	if (released) {
		std::lock_guard<std::mutex> guard(g_statLock);
		g_ovlStats.releases++;
		if (busyAtBarrier)
			g_ovlStats.releasesBusy++;
		g_ovlStats.releaseMs += (OvlNow() - releaseStart) * 1000.0;
	}
}

void Stop() {
	std::unique_lock<std::mutex> lk(g_lock);
	if (!g_running)
		return;
	g_idleCv.wait(lk, [] { return !g_busy.load(std::memory_order_acquire); });
	g_quit = true;
	g_workCv.notify_one();
	lk.unlock();
	g_thread.join();
	lk.lock();
	g_running = false;
	g_quit = false;
	lk.unlock();
	// Calls deferred by the last work would schedule CoreTiming events after shutdown: drop them.
	std::lock_guard<std::mutex> guard(g_deferLock);
	g_deferred.clear();
	g_hasDeferred.store(false, std::memory_order_release);
}

void TakeBarrierStats(const std::function<void(const char *who, unsigned int calls, unsigned int busy, double waitMs)> &cb) {
	std::map<const char *, BarrierTally> stats;
	{
		std::lock_guard<std::mutex> guard(g_statLock);
		stats.swap(g_barrierStats);
	}
	for (const auto &it : stats)
		cb(it.first, it.second.calls, it.second.busy, it.second.waitMs);
}

void TakeWorkStats(unsigned int *posts, unsigned int *queued, double *workMs) {
	std::lock_guard<std::mutex> guard(g_statLock);
	*posts = g_posts;
	*queued = g_queued;
	*workMs = g_workMs;
	g_posts = 0;
	g_queued = 0;
	g_workMs = 0.0;
}

}  // namespace GeWorker

void GPUCommon::Flush() {
	drawEngineCommon_->Flush();
}

GPUCommon::GPUCommon(GraphicsContext *gfxCtx, Draw::DrawContext *draw) :
	gfxCtx_(gfxCtx),
	draw_(draw)
{
	// This assert failed on GCC x86 32-bit (but not MSVC 32-bit!) before adding the
	// "padding" field at the end. This is important for save state compatibility.
	// The compiler was not rounding the struct size up to an 8 byte boundary, which
	// you'd expect due to the int64 field, but the Linux ABI apparently does not require that.
	static_assert(sizeof(DisplayList) == 456, "Bad DisplayList size");

	Reinitialize();
	gstate.Reset();
	gstate_c.Reset();
	gpuStats.Reset();

	PPGeSetDrawContext(draw);
	ResetMatrices();
}

void GPUCommon::BeginHostFrame(const DisplayLayoutConfig &config) {
	ReapplyGfxState();

	// TODO: Assume config may have changed - maybe move to resize.
	gstate_c.Dirty(DIRTY_ALL);

	UpdateCmdInfo();

	UpdateMSAALevel(draw_);
	CheckConfigChanged(config);
	CheckDisplayResized();
	CheckRenderResized(config);
}

void GPUCommon::EndHostFrame() {
	// Probably not necessary.
	if (draw_) {
		draw_->Invalidate(InvalidationFlags::CACHED_RENDER_STATE);
	}
}

void GPUCommon::Reinitialize() {
	GeWorker::Barrier("Reinitialize");  // DavPSP GE thread
	memset(dls, 0, sizeof(dls));
	for (int i = 0; i < DisplayListMaxCount; ++i) {
		dls[i].state = PSP_GE_DL_STATE_NONE;
		dls[i].waitUntilTicks = 0;
	}

	nextListID = 0;
	currentList = nullptr;
	isbreak = false;
	drawCompleteTicks = 0;
	busyTicks = 0;
	interruptsEnabled_ = true;

	if (textureCache_)
		textureCache_->Clear(true);
	if (framebufferManager_)
		framebufferManager_->DestroyAllFBOs();
}

int GPUCommon::EstimatePerVertexCost() {
	// TODO: This is transform cost, also account for rasterization cost somehow... although it probably
	// runs in parallel with transform.

	// Also, this is all pure guesswork. If we can find a way to do measurements, that would be great.

	// GTA wants a low value to run smooth, GoW wants a high value (otherwise it thinks things
	// went too fast and starts doing all the work over again).

	int cost = 20;
	if (gstate.isLightingEnabled()) {
		cost += 10;

		for (int i = 0; i < 4; i++) {
			if (gstate.isLightChanEnabled(i))
				cost += 7;
		}
	}

	if (gstate.getUVGenMode() != GE_TEXMAP_TEXTURE_COORDS) {
		cost += 20;
	}
	int morphCount = gstate.getNumMorphWeights();
	if (morphCount > 1) {
		cost += 5 * morphCount;
	}
	return cost;
}

void GPUCommon::PopDLQueue() {
	if(!dlQueue.empty()) {
		dlQueue.pop_front();
		if(!dlQueue.empty()) {
			bool running = currentList->state == PSP_GE_DL_STATE_RUNNING;
			currentList = &dls[dlQueue.front()];
			if (running)
				currentList->state = PSP_GE_DL_STATE_RUNNING;
		} else {
			currentList = nullptr;
		}
	}
}

bool GPUCommon::BusyDrawing() {
	GeWorker::Barrier("BusyDrawing");  // DavPSP GE thread
	u32 state = DrawSync(1);
	if (state == PSP_GE_LIST_DRAWING || state == PSP_GE_LIST_STALLING) {
		if (currentList && currentList->state != PSP_GE_DL_STATE_PAUSED) {
			return true;
		}
	}
	return false;
}

void GPUCommon::NotifyConfigChanged() {
	GeWorker::Barrier("NotifyConfigChanged");  // DavPSP GE thread
	configChanged_ = true;
}

void GPUCommon::NotifyRenderResized(const DisplayLayoutConfig &config) {
	GeWorker::Barrier("NotifyRenderResized");  // DavPSP GE thread
	renderResized_ = true;
}

void GPUCommon::NotifyDisplayResized() {
	GeWorker::Barrier("NotifyDisplayResized");  // DavPSP GE thread
	displayResized_ = true;
}

void GPUCommon::DumpNextFrame() {
	GeWorker::Barrier("DumpNextFrame");  // DavPSP GE thread
	dumpNextFrame_ = true;
}

u32 GPUCommon::DrawSync(int mode) {
	gpuStats.numDrawSyncs++;

	if (mode < 0 || mode > 1)
		return SCE_KERNEL_ERROR_INVALID_MODE;

	if (mode == 0) {
		if (!__KernelIsDispatchEnabled()) {
			return SCE_KERNEL_ERROR_CAN_NOT_WAIT;
		}
		if (__IsInInterrupt()) {
			return SCE_KERNEL_ERROR_ILLEGAL_CONTEXT;
		}

		if (drawCompleteTicks > CoreTiming::GetTicks()) {
			__GeWaitCurrentThread(GPU_SYNC_DRAW, 1, "GeDrawSync");
		} else {
			for (int i = 0; i < DisplayListMaxCount; ++i) {
				if (dls[i].state == PSP_GE_DL_STATE_COMPLETED) {
					dls[i].state = PSP_GE_DL_STATE_NONE;
				}
			}
		}
		return 0;
	}

	// If there's no current list, it must be complete.
	DisplayList *top = NULL;
	for (int i : dlQueue) {
		if (dls[i].state != PSP_GE_DL_STATE_COMPLETED) {
			top = &dls[i];
			break;
		}
	}
	if (!top || top->state == PSP_GE_DL_STATE_COMPLETED)
		return PSP_GE_LIST_COMPLETED;

	if (currentList->pc == currentList->stall)
		return PSP_GE_LIST_STALLING;

	return PSP_GE_LIST_DRAWING;
}

void GPUCommon::CheckDrawSync() {
	if (dlQueue.empty()) {
		for (int i = 0; i < DisplayListMaxCount; ++i)
			dls[i].state = PSP_GE_DL_STATE_NONE;
	}
}

int GPUCommon::ListSync(int listid, int mode) {
	gpuStats.numListSyncs++;

	if (listid < 0 || listid >= DisplayListMaxCount)
		return SCE_KERNEL_ERROR_INVALID_ID;

	if (mode < 0 || mode > 1)
		return SCE_KERNEL_ERROR_INVALID_MODE;

	DisplayList& dl = dls[listid];
	if (mode == 1) {
		switch (dl.state) {
		case PSP_GE_DL_STATE_QUEUED:
			if (dl.interrupted)
				return PSP_GE_LIST_PAUSED;
			return PSP_GE_LIST_QUEUED;

		case PSP_GE_DL_STATE_RUNNING:
			if (dl.pc == dl.stall)
				return PSP_GE_LIST_STALLING;
			return PSP_GE_LIST_DRAWING;

		case PSP_GE_DL_STATE_COMPLETED:
			return PSP_GE_LIST_COMPLETED;

		case PSP_GE_DL_STATE_PAUSED:
			return PSP_GE_LIST_PAUSED;

		default:
			return SCE_KERNEL_ERROR_INVALID_ID;
		}
	}

	if (!__KernelIsDispatchEnabled()) {
		return SCE_KERNEL_ERROR_CAN_NOT_WAIT;
	}
	if (__IsInInterrupt()) {
		return SCE_KERNEL_ERROR_ILLEGAL_CONTEXT;
	}

	if (dl.waitUntilTicks > CoreTiming::GetTicks()) {
		__GeWaitCurrentThread(GPU_SYNC_LIST, listid, "GeListSync");
	}
	return PSP_GE_LIST_COMPLETED;
}

int GPUCommon::GetStack(int index, u32 stackPtr) {
	GeWorker::Barrier("GetStack");  // DavPSP GE thread
	if (!currentList) {
		// Seems like it doesn't return an error code?
		return 0;
	}

	if (currentList->stackptr <= index) {
		return SCE_KERNEL_ERROR_INVALID_INDEX;
	}

	if (index >= 0) {
		auto stack = PSPPointer<u32_le>::Create(stackPtr);
		if (stack.IsValid()) {
			auto entry = currentList->stack[index];
			// Not really sure what most of these values are.
			stack[0] = 0;
			stack[1] = entry.pc + 4;
			stack[2] = entry.offsetAddr;
			stack[7] = entry.baseAddr;
		}
	}

	return currentList->stackptr;
}

static void CopyMatrix24(u32_le *result, const float *mtx, u32 count, u32 cmdbits) {
	// Screams out for simple SIMD, but probably not called often enough to be worth it.
	for (u32 i = 0; i < count; ++i) {
		result[i] = toFloat24(mtx[i]) | cmdbits;
	}
}

bool GPUCommon::GetMatrix24(GEMatrixType type, u32_le *result, u32 cmdbits) {
	GeWorker::Barrier("GetMatrix24");  // DavPSP GE thread
	switch (type) {
	case GE_MTX_BONE0:
	case GE_MTX_BONE1:
	case GE_MTX_BONE2:
	case GE_MTX_BONE3:
	case GE_MTX_BONE4:
	case GE_MTX_BONE5:
	case GE_MTX_BONE6:
	case GE_MTX_BONE7:
		CopyMatrix24(result, gstate.boneMatrix + (type - GE_MTX_BONE0) * 12, 12, cmdbits);
		break;
	case GE_MTX_TEXGEN:
		CopyMatrix24(result, gstate.tgenMatrix, 12, cmdbits);
		break;
	case GE_MTX_WORLD:
		CopyMatrix24(result, gstate.worldMatrix, 12, cmdbits);
		break;
	case GE_MTX_VIEW:
		CopyMatrix24(result, gstate.viewMatrix, 12, cmdbits);
		break;
	case GE_MTX_PROJECTION:
		CopyMatrix24(result, gstate.projMatrix, 16, cmdbits);
		break;
	default:
		return false;
	}
	return true;
}

void GPUCommon::ResetMatrices() {
	GeWorker::Barrier("ResetMatrices");  // DavPSP GE thread
	// This means we restored a context, so update the visible matrix data.
	for (size_t i = 0; i < ARRAY_SIZE(gstate.boneMatrix); ++i)
		matrixVisible.bone[i] = toFloat24(gstate.boneMatrix[i]);
	for (size_t i = 0; i < ARRAY_SIZE(gstate.worldMatrix); ++i)
		matrixVisible.world[i] = toFloat24(gstate.worldMatrix[i]);
	for (size_t i = 0; i < ARRAY_SIZE(gstate.viewMatrix); ++i)
		matrixVisible.view[i] = toFloat24(gstate.viewMatrix[i]);
	for (size_t i = 0; i < ARRAY_SIZE(gstate.projMatrix); ++i)
		matrixVisible.proj[i] = toFloat24(gstate.projMatrix[i]);
	for (size_t i = 0; i < ARRAY_SIZE(gstate.tgenMatrix); ++i)
		matrixVisible.tgen[i] = toFloat24(gstate.tgenMatrix[i]);

	// Assume all the matrices changed, so dirty things related to them.
	gstate_c.Dirty(DIRTY_WORLDMATRIX | DIRTY_VIEWMATRIX | DIRTY_PROJMATRIX | DIRTY_TEXMATRIX | DIRTY_FRAGMENTSHADER_STATE | DIRTY_BONE_UNIFORMS);
}

u32 GPUCommon::EnqueueList(u32 listpc, u32 stall, int subIntrBase, PSPPointer<PspGeListArgs> args, bool head, bool *runList) {
	perf::OnOvlDisarm();  // TEMPORARY diagnostics (DAVPSP_OVLPROBE)
	GeWorker::Barrier("EnqueueList");  // DavPSP GE thread
	if (perf::hazardOn)
		perf::OnHazardCheck();  // TEMPORARY diagnostics
	*runList = false;

	// TODO Check the stack values in missing arg and ajust the stack depth

	// Check alignment
	// TODO Check the context and stack alignement too
	if (((listpc | stall) & 3) != 0 || !Memory::IsValidAddress(listpc)) {
		ERROR_LOG_REPORT(Log::G3D, "sceGeListEnqueue: invalid address %08x", listpc);
		return SCE_KERNEL_ERROR_INVALID_POINTER;
	}

	// If args->size is below 16, it's the old struct without stack info.
	if (args.IsValid() && args->size >= 16 && args->numStacks >= 256) {
		ERROR_LOG(Log::G3D, "invalid stack depth %d", args->numStacks);
		return SCE_KERNEL_ERROR_INVALID_SIZE;
	}

	int id = -1;
	u64 currentTicks = CoreTiming::GetTicks();
	u32 stackAddr = args.IsValid() && args->size >= 16 ? (u32)args->stackAddr : 0;
	// Check compatibility
	if (sceKernelGetCompiledSdkVersion() > 0x01FFFFFF) {
		//numStacks = 0;
		//stack = NULL;
		for (int i = 0; i < DisplayListMaxCount; ++i) {
			if (dls[i].state != PSP_GE_DL_STATE_NONE && dls[i].state != PSP_GE_DL_STATE_COMPLETED) {
				// Logically, if the CPU has not interrupted yet, it hasn't seen the latest pc either.
				// Exit enqueues right after an END, which fails without ignoring pendingInterrupt lists.
				if (dls[i].pc == listpc && !dls[i].pendingInterrupt) {
					ERROR_LOG(Log::G3D, "sceGeListEnqueue: can't enqueue, list address %08X already used", listpc);
					return 0x80000021;
				} else if (stackAddr != 0 && dls[i].stackAddr == stackAddr && !dls[i].pendingInterrupt) {
					ERROR_LOG(Log::G3D, "sceGeListEnqueue: can't enqueue, stack address %08X already used", stackAddr);
					if (!PSP_CoreParameter().compat.flags().IgnoreEnqueue) {
						return 0x80000021;
					}
				}
			}
		}
	}
	// TODO Check if list stack dls[i].stack already used then return 0x80000021 as above

	for (int i = 0; i < DisplayListMaxCount; ++i) {
		int possibleID = (i + nextListID) % DisplayListMaxCount;
		auto possibleList = dls[possibleID];
		if (possibleList.pendingInterrupt) {
			continue;
		}

		if (possibleList.state == PSP_GE_DL_STATE_NONE) {
			id = possibleID;
			break;
		}
		if (possibleList.state == PSP_GE_DL_STATE_COMPLETED && possibleList.waitUntilTicks < currentTicks) {
			id = possibleID;
		}
	}
	if (id < 0) {
		ERROR_LOG_REPORT(Log::G3D, "No DL ID available to enqueue");
		for (int i : dlQueue) {
			DisplayList &dl = dls[i];
			DEBUG_LOG(Log::G3D, "DisplayList %d status %d pc %08x stall %08x", i, dl.state, dl.pc, dl.stall);
		}
		return SCE_KERNEL_ERROR_OUT_OF_MEMORY;
	}
	nextListID = id + 1;

	DisplayList &dl = dls[id];
	dl.id = id;
	g_stallSegLast[id] = stall & 0x0FFFFFFF;  // TEMPORARY diagnostics (stallseg)
	dl.startpc = listpc & 0x0FFFFFFF;
	dl.pc = listpc & 0x0FFFFFFF;
	dl.stall = stall & 0x0FFFFFFF;
	dl.subIntrBase = std::max(subIntrBase, -1);
	dl.stackptr = 0;
	dl.signal = PSP_GE_SIGNAL_NONE;
	dl.interrupted = false;
	dl.waitUntilTicks = (u64)-1;
	dl.interruptsEnabled = interruptsEnabled_;
	dl.started = false;
	dl.offsetAddr = 0;
	dl.bboxResult = false;
	dl.stackAddr = stackAddr;

	if (args.IsValid() && args->context.IsValid())
		dl.context = args->context;
	else
		dl.context = 0;

	if (head) {
		if (currentList) {
			if (currentList->state != PSP_GE_DL_STATE_PAUSED)
				return SCE_KERNEL_ERROR_INVALID_VALUE;
			currentList->state = PSP_GE_DL_STATE_QUEUED;
			// Make sure we clear the signal so we don't try to pause it again.
			currentList->signal = PSP_GE_SIGNAL_NONE;
		}

		dl.state = PSP_GE_DL_STATE_PAUSED;

		currentList = &dl;
		dlQueue.push_front(id);
	} else if (currentList) {
		dl.state = PSP_GE_DL_STATE_QUEUED;
		dlQueue.push_back(id);
	} else {
		dl.state = PSP_GE_DL_STATE_RUNNING;
		currentList = &dl;
		dlQueue.push_front(id);

		drawCompleteTicks = (u64)-1;

		// TODO save context when starting the list if param is set
		// LATER: Wait, what? Please explain.
		*runList = true;
	}
	return id;
}

u32 GPUCommon::DequeueList(int listid) {
	GeWorker::Barrier("DequeueList");  // DavPSP GE thread
	if (listid < 0 || listid >= DisplayListMaxCount || dls[listid].state == PSP_GE_DL_STATE_NONE)
		return SCE_KERNEL_ERROR_INVALID_ID;

	auto &dl = dls[listid];
	if (dl.started)
		return SCE_KERNEL_ERROR_BUSY;

	dl.state = PSP_GE_DL_STATE_NONE;

	if (listid == dlQueue.front())
		PopDLQueue();
	else
		dlQueue.remove(listid);

	dl.waitUntilTicks = 0;
	__GeTriggerWait(GPU_SYNC_LIST, listid);

	CheckDrawSync();
	return 0;
}

u32 GPUCommon::UpdateStall(int listid, u32 newstall, bool *runList) {
	perf::OnOvlDisarm();  // TEMPORARY diagnostics (DAVPSP_OVLPROBE)
	// DavPSP GE thread, DAVPSP_STALLASYNC=1 or 2 only: no barrier. The new stall address is set on the GE thread, which
	// then continues the list, so the emulation thread does not wait for the list to reach the old stall (Crisis Core:
	// ~8300 calls/s, ~540 ms/s of waiting). Mode 1 crashed Crisis Core ~6 s in. Mode 2 also runs the GE interrupts the
	// worker already deferred before returning. Same conditions as ProcessDLQueue posting to the GE thread. The list
	// state is checked on the GE thread, so a list that already completed there returns 0 instead of
	// SCE_KERNEL_ERROR_ALREADY.
	// TEMPORARY diagnostics (stallseg, GE thread on): the segment this update releases, from the previous stall
	// address of the list to the new one. wrapped = the new stall is below the previous one.
	u32 segStart = 0, segBytes = 0;
	bool segWrapped = false;
	bool segKnown = false;  // segBytes is the size released by this update (not the list's first update, not wrapped)
	if (GeWorker::Enabled() && !GeWorker::OnWorker() && listid >= 0 && listid < DisplayListMaxCount) {
		const u32 prevStall = g_stallSegLast[listid];
		const u32 newStall = newstall & 0x0FFFFFFF;
		segWrapped = prevStall != 0 && newStall < prevStall;
		if (prevStall != 0 && newStall > prevStall && Memory::IsValidRange(prevStall, newStall - prevStall)) {
			segStart = prevStall;
			segBytes = newStall - prevStall;
			segKnown = true;
		} else if (prevStall != 0 && newStall == prevStall) {
			segKnown = true;
		}
		g_stallSegLast[listid] = newStall;
	}

	const int stallMode = GeWorker::StallAsyncMode();
	if (stallMode != 0 && !GeWorker::OnWorker() && !resumingFromDebugBreak_ && !ShouldSplitOverGe() && !recorder_.IsActive() && !dumpNextFrame_ && !dumpThisFrame_) {
		*runList = false;
		if (listid < 0 || listid >= DisplayListMaxCount)
			return SCE_KERNEL_ERROR_INVALID_ID;
		if (stallMode == 3) {
			// The waiting path's answers for a list the GE thread has already finished (read without a barrier: a stale
			// RUNNING only queues one more update, which the GE thread drops).
			const DisplayListState state = dls[listid].state;
			if (state == PSP_GE_DL_STATE_NONE)
				return SCE_KERNEL_ERROR_INVALID_ID;
			if (state == PSP_GE_DL_STATE_COMPLETED)
				return SCE_KERNEL_ERROR_ALREADY;
		}
		const u32 stall = newstall & 0x0FFFFFFF;
		const u64 ticks = CoreTiming::GetTicks();
		// TEMPORARY diagnostics (stallseg): hash the released segment now, again on the GE thread before it reads it.
		// A different hash = the CPU rewrote list memory the GE had not read yet. Segments over 64 KB are not hashed.
		const bool segHash = segBytes != 0 && segBytes <= 65536;
		const uint64_t segHashValue = segHash ? XXH3_64bits(Memory::GetPointerUnchecked(segStart), segBytes) : 0;
		GeWorker::OnStallSegment(segWrapped, segBytes, segHash);
		GeWorker::Queue([this, listid, stall, ticks, segHash, segStart, segBytes, segHashValue]() {
			if (segHash && XXH3_64bits(Memory::GetPointerUnchecked(segStart), segBytes) != segHashValue)
				GeWorker::OnStallRewrite();  // TEMPORARY diagnostics
			DisplayList &dl = dls[listid];
			if (dl.state == PSP_GE_DL_STATE_NONE || dl.state == PSP_GE_DL_STATE_COMPLETED)
				return;
			dl.stall = stall;
			ProcessDLQueueImpl(ticks);
		});
		const bool pending = GeWorker::HasDeferred();
		GeWorker::OnStallAsync(GeWorker::IsBusy(), pending);  // TEMPORARY diagnostics
		if (stallMode == 2)
			GeWorker::DrainDeferred();
		return 0;
	}

	if (GeWorker::Enabled() && !GeWorker::OnWorker())
		GeWorker::OnStallSegment(segWrapped, segBytes, false);  // TEMPORARY diagnostics
	GeWorker::Barrier("UpdateStall");  // DavPSP GE thread
	*runList = false;
	if (listid < 0 || listid >= DisplayListMaxCount || dls[listid].state == PSP_GE_DL_STATE_NONE)
		return SCE_KERNEL_ERROR_INVALID_ID;
	auto &dl = dls[listid];
	if (dl.state == PSP_GE_DL_STATE_COMPLETED)
		return SCE_KERNEL_ERROR_ALREADY;

	dl.stall = newstall & 0x0FFFFFFF;

	// DavPSP GE thread: the barrier above left the GE thread idle. The list continuation that follows
	// (sceGeListUpdateStallAddr -> ProcessDLQueue) runs on the emulation thread, as with the GE thread off: each one is
	// a few commands, and posting it to the GE thread cost more in wake-up and hand-back than the work (Crisis Core:
	// ~8500 calls/s, ~40 bytes each, ~540 ms/s waiting at this barrier). Only small releases run here: a large one
	// (Dante's Inferno: ~5900 bytes, ~5.5 ms each) goes to the GE thread so it does not load the emulation thread.
	// Unknown size (first update of a list, wrapped) goes to the GE thread. DAVPSP_STALLINL=0: never inline.
	if (GeWorker::Enabled() && !GeWorker::OnWorker()) {
		runStallInline_ = segKnown && segBytes <= GeWorker::StallInlineMaxBytes() && GeWorker::StallInlineMaxBytes() != 0;
		GeWorker::OnStallRoute(runStallInline_, segBytes);  // TEMPORARY diagnostics
	} else {
		runStallInline_ = false;
	}
	*runList = true;
	return 0;
}

u32 GPUCommon::Continue(bool *runList) {
	GeWorker::Barrier("Continue");  // DavPSP GE thread
	*runList = false;
	if (!currentList)
		return 0;

	if (currentList->state == PSP_GE_DL_STATE_PAUSED)
	{
		if (!isbreak) {
			// TODO: Supposedly this returns SCE_KERNEL_ERROR_BUSY in some case, previously it had
			// currentList->signal == PSP_GE_SIGNAL_HANDLER_PAUSE, but it doesn't reproduce.

			currentList->state = PSP_GE_DL_STATE_RUNNING;
			currentList->signal = PSP_GE_SIGNAL_NONE;

			// TODO Restore context of DL is necessary
			// TODO Restore BASE

			// We have a list now, so it's not complete.
			drawCompleteTicks = (u64)-1;
		} else {
			currentList->state = PSP_GE_DL_STATE_QUEUED;
			currentList->signal = PSP_GE_SIGNAL_NONE;
		}
	}
	else if (currentList->state == PSP_GE_DL_STATE_RUNNING)
	{
		if (sceKernelGetCompiledSdkVersion() >= 0x02000000)
			return 0x80000020;
		return -1;
	}
	else
	{
		if (sceKernelGetCompiledSdkVersion() >= 0x02000000)
			return 0x80000004;  // matches SCE_KERNEL_ERROR_BAD_ARGUMENT but doesn't really seem like it. Maybe that error code is more general.
		return -1;
	}

	*runList = true;
	return 0;
}

u32 GPUCommon::Break(int mode) {
	GeWorker::Barrier("Break");  // DavPSP GE thread
	if (mode < 0 || mode > 1)
		return SCE_KERNEL_ERROR_INVALID_MODE;

	if (!currentList)
		return SCE_KERNEL_ERROR_ALREADY;

	if (mode == 1)
	{
		// Clear the queue
		dlQueue.clear();
		for (int i = 0; i < DisplayListMaxCount; ++i)
		{
			dls[i].state = PSP_GE_DL_STATE_NONE;
			dls[i].signal = PSP_GE_SIGNAL_NONE;
		}

		nextListID = 0;
		currentList = NULL;
		return 0;
	}

	if (currentList->state == PSP_GE_DL_STATE_NONE || currentList->state == PSP_GE_DL_STATE_COMPLETED)
	{
		if (sceKernelGetCompiledSdkVersion() >= 0x02000000)
			return 0x80000004;
		return -1;
	}

	if (currentList->state == PSP_GE_DL_STATE_PAUSED)
	{
		if (sceKernelGetCompiledSdkVersion() > 0x02000010)
		{
			if (currentList->signal == PSP_GE_SIGNAL_HANDLER_PAUSE)
			{
				ERROR_LOG_REPORT(Log::G3D, "sceGeBreak: can't break signal-pausing list");
			}
			else
				return SCE_KERNEL_ERROR_ALREADY;
		}
		return SCE_KERNEL_ERROR_BUSY;
	}

	if (currentList->state == PSP_GE_DL_STATE_QUEUED)
	{
		currentList->state = PSP_GE_DL_STATE_PAUSED;
		return currentList->id;
	}

	// TODO Save BASE
	// TODO Adjust pc to be just before SIGNAL/END

	// TODO: Is this right?
	if (currentList->signal == PSP_GE_SIGNAL_SYNC)
		currentList->pc += 8;

	currentList->interrupted = true;
	currentList->state = PSP_GE_DL_STATE_PAUSED;
	currentList->signal = PSP_GE_SIGNAL_HANDLER_SUSPEND;
	isbreak = true;

	return currentList->id;
}

void GPUCommon::PSPFrame() {
	GeWorker::Barrier("PSPFrame");  // DavPSP GE thread
	immCount_ = 0;
	if (dumpNextFrame_) {
		NOTICE_LOG(Log::G3D, "DUMPING THIS FRAME");
		dumpThisFrame_ = true;
		dumpNextFrame_ = false;
	} else if (dumpThisFrame_) {
		dumpThisFrame_ = false;
	}

	if (breakNext_ == GPUDebug::BreakNext::VSYNC) {
		// Just start stepping as soon as we can once the vblank finishes.
		breakNext_ = GPUDebug::BreakNext::OP;
	}
	recorder_.NotifyBeginFrame();
}

// Returns false on breakpoint.
bool GPUCommon::SlowRunLoop(DisplayList &list) {
	const bool dumpThisFrame = dumpThisFrame_;
	while (downcount > 0) {
		GPUDebug::NotifyResult result = NotifyCommand(list.pc, &breakpoints_);
		if (result == GPUDebug::NotifyResult::Break) {
			return false;
		}

		recorder_.NotifyCommand(list.pc);
		u32 op = Memory::ReadUnchecked_U32(list.pc);
		u32 cmd = op >> 24;

		u32 diff = op ^ gstate.cmdmem[cmd];
		PreExecuteOp(op, diff);
		if (dumpThisFrame) {
			char temp[256];
			u32 prev;
			if (Memory::IsValidAddress(list.pc - 4)) {
				prev = Memory::ReadUnchecked_U32(list.pc - 4);
			} else {
				prev = 0;
			}
			GeDisassembleOp(list.pc, op, prev, temp, 256);
			NOTICE_LOG(Log::G3D, "%08x: %s", op, temp);
		}
		gstate.cmdmem[cmd] = op;

		ExecuteOp(op, diff);

		list.pc += 4;
		--downcount;
	}
	return true;
}

// The newPC parameter is used for jumps, we don't count cycles between.
void GPUCommon::UpdatePC(u32 currentPC, u32 newPC) {
	// Rough estimate, 2 CPU ticks (it's double the clock rate) per GPU instruction.
	u32 executed = (currentPC - cycleLastPC) / 4;
	cyclesExecuted += 2 * executed;
	cycleLastPC = newPC;

	// Exit the runloop and recalculate things.  This happens a lot in some games.
	if (currentList)
		downcount = currentList->stall == 0 ? 0x0FFFFFFF : (currentList->stall - newPC) / 4;
	else
		downcount = 0;
}

void GPUCommon::ReapplyGfxState() {
	GeWorker::Barrier("ReapplyGfxState");  // DavPSP GE thread
	// The commands are embedded in the command memory so we can just reexecute the words. Convenient.
	// To be safe we pass 0xFFFFFFFF as the diff.

	// TODO: Consider whether any of this should really be done. We might be able to get all the way
	// by simplying dirtying the appropriate gstate_c dirty flags.

	for (int i = GE_CMD_VERTEXTYPE; i < GE_CMD_BONEMATRIXNUMBER; i++) {
		if (i != GE_CMD_ORIGIN && i != GE_CMD_OFFSETADDR) {
			ExecuteOp(gstate.cmdmem[i], 0xFFFFFFFF);
		}
	}

	// Can't write to bonematrixnumber here

	for (int i = GE_CMD_MORPHWEIGHT0; i <= GE_CMD_PATCHFACING; i++) {
		ExecuteOp(gstate.cmdmem[i], 0xFFFFFFFF);
	}

	// There are a few here in the middle that we shouldn't execute...

	// 0x42 to 0xEA
	for (int i = GE_CMD_VIEWPORTXSCALE; i < GE_CMD_TRANSFERSTART; i++) {
		switch (i) {
		case GE_CMD_TEXSYNC:
		case GE_CMD_TEXFLUSH:
			break;
		default:
			ExecuteOp(gstate.cmdmem[i], 0xFFFFFFFF);
			break;
		}
	}

	// Let's just skip the transfer size stuff, it's just values.
}

uint32_t GPUCommon::SetAddrTranslation(uint32_t value) {
	GeWorker::Barrier("SetAddrTranslation");  // DavPSP GE thread
	std::swap(edramTranslation_, value);
	return value;
}

uint32_t GPUCommon::GetAddrTranslation() {
	GeWorker::Barrier("GetAddrTranslation");  // DavPSP GE thread
	return edramTranslation_;
}

inline void GPUCommon::UpdateState(GPURunState state) {
	gpuState = state;
	if (state != GPUSTATE_RUNNING)
		downcount = 0;
}

static void RunDLQueueOnGeThread(void *ctx, uint64_t ticks) {
	((GPUCommon *)ctx)->ProcessDLQueueImpl(ticks);
}

// This is now called when coreState == CORE_RUNNING_GE, in addition to from the various sceGe commands.
// DavPSP: with the GE thread on, the work is posted to it (see GPU/GeWorker.h), except while debugging or recording.
// ---- DAVPSP_OVERLAP: what the GE thread was given at the last post, and the scan of it ----
// The GE registers the scan needs (the rest cannot make the GE read memory).
struct OvlRegs {
	u32 base, vertType, vaddr, iaddr, offsetAddr;
	u32 texaddr[8], texbufw[8], texsize[8];
	u32 texmode, texformat, texEnable, clutaddr, clutaddrupper;
	u32 stack[32][2];  // pc, offsetAddr
	int stackptr;
	bool operator==(const OvlRegs &o) const { return memcmp(this, &o, sizeof(OvlRegs)) == 0; }
};
struct OvlList {
	int id;
	u32 pc, stall;
	OvlRegs regs;  // only the stack and offsetAddr are per list; the rest comes from the previous list in the queue
};
static std::vector<OvlList> g_ovlLists;  // emulation thread, set at each post (the worker is idle there)
static OvlRegs g_ovlStartRegs;
static std::vector<int> g_ovlPendingIds;  // lists the last early DrawSync let run on

void GPUCommon::OverlapCapture() {
	if (!GeWorker::OverlapEnabled())
		return;
	g_ovlLists.clear();
	OvlRegs &r = g_ovlStartRegs;
	memset(&r, 0, sizeof(r));
	r.base = gstate.base;
	r.vertType = gstate.vertType;
	r.vaddr = gstate_c.vertexAddr;
	r.iaddr = gstate_c.indexAddr;
	r.offsetAddr = gstate_c.offsetAddr;
	for (int i = 0; i < 8; i++) {
		r.texaddr[i] = gstate.texaddr[i];
		r.texbufw[i] = gstate.texbufwidth[i];
		r.texsize[i] = gstate.texsize[i];
	}
	r.texmode = gstate.texmode;
	r.texformat = gstate.texformat;
	r.texEnable = gstate.textureMapEnable & 1;
	r.clutaddr = gstate.clutaddr;
	r.clutaddrupper = gstate.clutaddrupper;
	for (int id : dlQueue) {
		const DisplayList &dl = dls[id];
		if (dl.state == PSP_GE_DL_STATE_NONE || dl.state == PSP_GE_DL_STATE_COMPLETED)
			continue;
		OvlList l{};
		l.id = id;
		l.pc = dl.pc;
		l.stall = dl.stall;
		l.regs.offsetAddr = dl.offsetAddr;
		l.regs.stackptr = std::min(dl.stackptr, 32);
		for (int i = 0; i < l.regs.stackptr; i++) {
			l.regs.stack[i][0] = dl.stack[i].pc;
			l.regs.stack[i][1] = dl.stack[i].offsetAddr;
		}
		g_ovlLists.push_back(l);
	}
}

static int OvlVertexSize(u32 vtype) {
	static const u8 tcsize[4] = { 0, 2, 4, 8 }, tcalign[4] = { 0, 1, 2, 4 };
	static const u8 colsize[8] = { 0, 0, 0, 0, 2, 2, 2, 4 }, colalign[8] = { 0, 0, 0, 0, 2, 2, 2, 4 };
	static const u8 nrmsize[4] = { 0, 3, 6, 12 }, nrmalign[4] = { 0, 1, 2, 4 };
	static const u8 possize[4] = { 3, 3, 6, 12 }, posalign[4] = { 1, 1, 2, 4 };
	static const u8 wtsize[4] = { 0, 1, 2, 4 }, wtalign[4] = { 0, 1, 2, 4 };
	const int tc = vtype & 3, col = (vtype >> 2) & 7, nrm = (vtype >> 5) & 3, pos = (vtype >> 7) & 3;
	const int wt = (vtype >> 9) & 3, nweights = ((vtype >> 14) & 7) + 1, morph = ((vtype >> 18) & 7) + 1;
	int size = 0, biggest = 0;
	auto alignTo = [](int v, int a) { return a > 1 ? (v + a - 1) & ~(a - 1) : v; };
	if (wt) {
		size += wtsize[wt] * nweights;
		biggest = std::max(biggest, (int)wtalign[wt]);
	}
	if (tc) {
		size = alignTo(size, tcalign[tc]) + tcsize[tc];
		biggest = std::max(biggest, (int)tcalign[tc]);
	}
	if (col) {
		size = alignTo(size, colalign[col]) + colsize[col];
		biggest = std::max(biggest, (int)colalign[col]);
	}
	if (nrm) {
		size = alignTo(size, nrmalign[nrm]) + nrmsize[nrm];
		biggest = std::max(biggest, (int)nrmalign[nrm]);
	}
	size = alignTo(size, posalign[pos]) + possize[pos];
	biggest = std::max(biggest, (int)posalign[pos]);
	return alignTo(size, biggest) * morph;
}

struct OvlScan {
	uint32_t bits[GeWorker::OVERLAP_WORDS];
	int commands = 0;
	int abort = GeWorker::OVA_ARMED;
	bool Mark(u32 addr, u32 size) {
		addr &= 0x3FFFFFFF;
		if (size == 0)
			return true;
		if (size > 0x00400000 || !Memory::IsValidRange(addr, size)) {
			abort = GeWorker::OVA_BADADDR;
			return false;
		}
		const u32 end = addr + size;
		for (u32 a = addr & ~0xFFFu; a < end; a += 0x1000) {
			const int idx = GeWorker::OverlapPageIndex(a);
			if (idx >= 0)
				bits[idx >> 5] |= 1u << (idx & 31);
		}
		return true;
	}
};

static inline u32 OvlRelAddr(const OvlRegs &r, u32 data) {
	return (r.offsetAddr + (((r.base & 0x000F0000) << 8) | data)) & 0x0FFFFFFF;
}

// One draw's memory: indices, vertices, and the bound texture levels.
static bool OvlMarkDraw(OvlScan &s, const OvlRegs &r, int count, bool textured) {
	if (count <= 0)
		return true;
	const int vsize = OvlVertexSize(r.vertType);
	const u32 idxType = (r.vertType >> 11) & 3;
	if (idxType != 0) {
		const int ishift = idxType - 1;
		if (!s.Mark(r.iaddr, (u32)count << ishift))
			return false;
		u16 lo = 0, hi = 0;
		GetIndexBounds(Memory::GetPointerUnchecked(r.iaddr), count, r.vertType, &lo, &hi);
		if (!s.Mark(r.vaddr + lo * vsize, (u32)(hi - lo + 1) * vsize))
			return false;
	} else if (!s.Mark(r.vaddr, (u32)count * vsize)) {
		return false;
	}
	if (textured && r.texEnable) {
		const int maxLevel = (r.texmode >> 16) & 7;
		const u32 bpp = TextureFormatBitsPerPixel((GETextureFormat)(r.texformat & 0xF));
		for (int l = 0; l <= maxLevel; l++) {
			const u32 addr = (r.texaddr[l] & 0xFFFFF0) | ((r.texbufw[l] << 8) & 0x0F000000);
			const u32 w = 1 << (r.texsize[l] & 0xF), h = 1 << ((r.texsize[l] >> 8) & 0xF);
			const u32 bufw = std::max((u32)(r.texbufw[l] & 0x7FF), w);
			if (!s.Mark(addr, (bufw * h * bpp + 7) / 8 + 64))
				return false;
		}
	}
	return true;
}

static void OvlAdvance(OvlRegs &r, int count) {
	const u32 idxType = (r.vertType >> 11) & 3;
	if (idxType != 0)
		r.iaddr += (u32)count << (idxType - 1);
	else
		r.vaddr += (u32)count * OvlVertexSize(r.vertType);
}

// Scans one list from pc to its stall or end, both sides of every conditional jump. end = the registers when it ends
// (all paths must agree when another list follows). Returns false on abort (s.abort says why).
static bool OvlScanList(OvlScan &s, const OvlList &list, const OvlRegs &start, OvlRegs *end, bool needEnd) {
	struct Path {
		u32 pc;
		OvlRegs r;
		u32 prev;
	};
	std::vector<Path> todo;
	todo.push_back(Path{ list.pc, start, 0 });
	std::map<u32, OvlRegs> visitedTargets;
	bool haveEnd = false;
	while (!todo.empty()) {
		Path p = todo.back();
		todo.pop_back();
		u32 lastPage = 0xFFFFFFFF;
		while (true) {
			if (list.stall != 0 && p.pc == list.stall)
				break;  // the GE stops here until the next sceGeListUpdateStallAddr, which barriers
			if (++s.commands > 300000) {
				s.abort = GeWorker::OVA_LIMIT;
				return false;
			}
			if (!Memory::IsValidAddress(p.pc)) {
				s.abort = GeWorker::OVA_BADADDR;
				return false;
			}
			if ((p.pc >> 12) != lastPage) {
				lastPage = p.pc >> 12;
				s.Mark(p.pc & ~0xFFFu, 0x1000);
			}
			const u32 op = Memory::ReadUnchecked_U32(p.pc);
			const u32 cmd = op >> 24, data = op & 0x00FFFFFF;
			OvlRegs &r = p.r;
			u32 next = p.pc + 4;
			bool stop = false;
			auto branchTo = [&](u32 target, bool &ok) -> bool {
				// false = already scanned from there with the same registers (skip)
				auto it = visitedTargets.find(target);
				if (it != visitedTargets.end()) {
					if (!(it->second == r)) {
						s.abort = GeWorker::OVA_DIVERGE;
						ok = false;
					}
					return false;
				}
				visitedTargets[target] = r;
				return true;
			};
			bool ok = true;
			switch (cmd) {
			case GE_CMD_VADDR: r.vaddr = OvlRelAddr(r, data); break;
			case GE_CMD_IADDR: r.iaddr = OvlRelAddr(r, data); break;
			case GE_CMD_BASE: r.base = op; break;
			case GE_CMD_VERTEXTYPE: r.vertType = data; break;
			case GE_CMD_OFFSETADDR: r.offsetAddr = op << 8; break;
			case GE_CMD_ORIGIN: r.offsetAddr = p.pc; break;
			case GE_CMD_TEXTUREMAPENABLE: r.texEnable = data & 1; break;
			case GE_CMD_TEXMODE: r.texmode = op; break;
			case GE_CMD_TEXFORMAT: r.texformat = op; break;
			case GE_CMD_CLUTADDR: r.clutaddr = op; break;
			case GE_CMD_CLUTADDRUPPER: r.clutaddrupper = op; break;
			case GE_CMD_LOADCLUT: {
				const u32 blocks = ((data & 0x7F) == 0x40) ? 0x40 : (data & 0x3F);
				if (!s.Mark((r.clutaddr & 0x00FFFFF0) | ((r.clutaddrupper << 8) & 0x0F000000), blocks * 32))
					return false;
				break;
			}
			case GE_CMD_PRIM:
				if (!OvlMarkDraw(s, r, data & 0xFFFF, true))
					return false;
				OvlAdvance(r, data & 0xFFFF);
				break;
			case GE_CMD_BEZIER:
			case GE_CMD_SPLINE: {
				const int count = (data & 0xFF) * ((data >> 8) & 0xFF);
				if (!OvlMarkDraw(s, r, count, true))
					return false;
				OvlAdvance(r, count);
				break;
			}
			case GE_CMD_BOUNDINGBOX:
				if (!OvlMarkDraw(s, r, data & 0xFFFF, false))
					return false;
				OvlAdvance(r, data & 0xFFFF);
				break;
			case GE_CMD_TRANSFERSTART:
				s.abort = GeWorker::OVA_TRANSFER;  // the GE writes memory: not covered
				return false;
			case GE_CMD_JUMP: {
				const u32 target = OvlRelAddr(r, data & 0x00FFFFFC);
				if (!branchTo(target, ok)) {
					if (!ok)
						return false;
					stop = true;
				}
				next = target;
				break;
			}
			case GE_CMD_BJUMP: {
				const u32 target = OvlRelAddr(r, data & 0x00FFFFFC);
				if (branchTo(target, ok))
					todo.push_back(Path{ target, r, op });
				else if (!ok)
					return false;
				break;
			}
			case GE_CMD_CALL: {
				const u32 target = OvlRelAddr(r, data & 0x00FFFFFC);
				if (r.stackptr >= 32) {
					s.abort = GeWorker::OVA_STACK;
					return false;
				}
				r.stack[r.stackptr][0] = p.pc + 4;
				r.stack[r.stackptr][1] = r.offsetAddr;
				r.stackptr++;
				next = target;
				break;
			}
			case GE_CMD_RET:
				if (r.stackptr > 0) {
					r.stackptr--;
					r.offsetAddr = r.stack[r.stackptr][1];
					next = r.stack[r.stackptr][0] & 0x0FFFFFFF;
				}
				break;
			case GE_CMD_END:
				if ((p.prev >> 24) == GE_CMD_SIGNAL) {
					if (((p.prev >> 16) & 0xFF) >= 0x10) {
						s.abort = GeWorker::OVA_SIGFLOW;  // signal jump/call/ret
						return false;
					}
				} else {
					stop = true;  // after FINISH (or alone): the list ends
				}
				break;
			default:
				if (cmd >= GE_CMD_TEXADDR0 && cmd < GE_CMD_TEXADDR0 + 8)
					r.texaddr[cmd - GE_CMD_TEXADDR0] = op;
				else if (cmd >= GE_CMD_TEXBUFWIDTH0 && cmd < GE_CMD_TEXBUFWIDTH0 + 8)
					r.texbufw[cmd - GE_CMD_TEXBUFWIDTH0] = op;
				else if (cmd >= GE_CMD_TEXSIZE0 && cmd < GE_CMD_TEXSIZE0 + 8)
					r.texsize[cmd - GE_CMD_TEXSIZE0] = op;
				break;
			}
			p.prev = op;
			if (stop)
				break;
			p.pc = next;
		}
		if (needEnd) {
			if (haveEnd && !(*end == p.r)) {
				s.abort = GeWorker::OVA_DIVERGE;
				return false;
			}
			*end = p.r;
			haveEnd = true;
		}
	}
	if (needEnd && !haveEnd)
		*end = start;
	return true;
}

void GPUCommon::DebugDumpLists(FILE *f) {
	fprintf(f, "GE lists (id state pc stall startpc stackptr interrupted pending):\n");
	for (int i = 0; i < DisplayListMaxCount; i++) {
		const DisplayList &dl = dls[i];
		if (dl.state == PSP_GE_DL_STATE_NONE && !dl.pc)
			continue;
		fprintf(f, "  %2d %d %08x %08x %08x %2d %d %d\n", i, (int)dl.state, dl.pc, dl.stall, dl.startpc, dl.stackptr, dl.interrupted ? 1 : 0, dl.pendingInterrupt ? 1 : 0);
	}
	fprintf(f, "queue:");
	for (int id : dlQueue)
		fprintf(f, " %d", id);
	fprintf(f, "\ncurrentList %d gpuState %d drawCompleteTicks %llu now %llu\n", currentList ? currentList->id : -1, (int)gpuState,
		(unsigned long long)drawCompleteTicks, (unsigned long long)CoreTiming::GetTicks());
}

static void OvlResetCompleted(void *ctx) {
	((GPUCommon *)ctx)->OverlapResetCompleted();
}

void GPUCommon::OverlapResetCompleted() {
	// What sceGeDrawSync does once nothing is left to wait for, for the lists the early return left running.
	for (int id : g_ovlPendingIds) {
		if (dls[id].state == PSP_GE_DL_STATE_COMPLETED)
			dls[id].state = PSP_GE_DL_STATE_NONE;
	}
	g_ovlPendingIds.clear();
}

bool GPUCommon::OverlapTryArm() {
	if (!GeWorker::OverlapEnabled())
		return false;
	const double start = time_now_d();
	if (!GeWorker::IsBusy()) {
		GeWorker::OnOverlapSync(GeWorker::OVA_IDLE, 0.0, 0);
		return false;
	}
	if (g_ovlLists.empty()) {
		GeWorker::OnOverlapSync(GeWorker::OVA_NOLISTS, 0.0, 0);
		return false;
	}
	static OvlScan s;
	memset(s.bits, 0, sizeof(s.bits));
	s.commands = 0;
	s.abort = GeWorker::OVA_ARMED;
	OvlRegs regs = g_ovlStartRegs;
	for (size_t i = 0; i < g_ovlLists.size(); i++) {
		const OvlList &l = g_ovlLists[i];
		regs.offsetAddr = l.regs.offsetAddr;
		regs.stackptr = l.regs.stackptr;
		memcpy(regs.stack, l.regs.stack, sizeof(regs.stack));
		OvlRegs end;
		if (!OvlScanList(s, l, regs, &end, i + 1 < g_ovlLists.size())) {
			GeWorker::OnOverlapSync(s.abort, (time_now_d() - start) * 1000.0, 0);
			return false;
		}
		regs = end;
	}
	int pages = 0;
	for (int w = 0; w < GeWorker::OVERLAP_WORDS; w++)
		pages += __builtin_popcount(s.bits[w]);
	g_ovlPendingIds.clear();
	for (const OvlList &l : g_ovlLists)
		g_ovlPendingIds.push_back(l.id);
	GeWorker::OverlapArm(s.bits, &OvlResetCompleted, this);
	GeWorker::OnOverlapSync(GeWorker::OVA_ARMED, (time_now_d() - start) * 1000.0, pages);
	return true;
}

DLResult GPUCommon::ProcessDLQueue() {
	if (GeWorker::Enabled() && !GeWorker::OnWorker()) {
		GeWorker::Barrier("ProcessDLQueue");
		if (runStallInline_) {
			// Continuation after sceGeListUpdateStallAddr (see UpdateStall): run here, the GE thread is idle.
			runStallInline_ = false;
			const double start = time_now_d();
			const DLResult result = ProcessDLQueueImpl(CoreTiming::GetTicks());
			GeWorker::OnStallInline((time_now_d() - start) * 1000.0);  // TEMPORARY diagnostics
			return result;
		}
		if (!resumingFromDebugBreak_ && !ShouldSplitOverGe() && !recorder_.IsActive() && !dumpNextFrame_ && !dumpThisFrame_) {
			OverlapCapture();
			GeWorker::Post(&RunDLQueueOnGeThread, this, CoreTiming::GetTicks());
			return DLResult::Done;
		}
		return ProcessDLQueueImpl(CoreTiming::GetTicks());
	}
	perf::GeSimScope geSimScope;  // TEMPORARY diagnostics
	return ProcessDLQueueImpl(CoreTiming::GetTicks());
}

DLResult GPUCommon::ProcessDLQueueImpl(u64 ticks) {
	if (!resumingFromDebugBreak_) {
		startingTicks = ticks;
		cyclesExecuted = 0;

		// ?? Seems to be correct behaviour to process the list anyway?
		if (startingTicks < busyTicks) {
			DEBUG_LOG(Log::G3D, "Can't execute a list yet, still busy for %lld ticks", busyTicks - startingTicks);
			//return;
		}
	}

	TimeCollector collectStat(&gpuStats.msProcessingDisplayLists, coreCollectDebugStats);

	auto GetNextListIndex = [&]() -> int {
		if (dlQueue.empty())
			return -1;
		return dlQueue.front();
	};

	for (int listIndex = GetNextListIndex(); listIndex != -1; listIndex = GetNextListIndex()) {
		DisplayList &list = dls[listIndex];

		if (list.state == PSP_GE_DL_STATE_PAUSED) {
			return DLResult::Done;
		}

		// Temporary workaround for Crazy Taxi, see #19894
		if (list.state == PSP_GE_DL_STATE_NONE) {
			WARN_LOG(Log::G3D, "Discarding display list with state NONE (pc=%08x). This is odd.", list.pc);
			dlQueue.erase(std::remove(dlQueue.begin(), dlQueue.end(), listIndex), dlQueue.end());
			return DLResult::Done;
		}

		DEBUG_LOG(Log::G3D, "%s DL execution at %08x - stall = %08x (startingTicks=%lld)",
			list.pc == list.startpc ? "Starting" : "Resuming", list.pc, list.stall, startingTicks);

		if (!resumingFromDebugBreak_) {
			// TODO: Need to be careful when *resuming* a list (when it wasn't from a stall...)
			currentList = &list;

			if (!list.started && list.context.IsValid()) {
				gstate.Save(list.context);
			}
			list.started = true;

			gstate_c.offsetAddr = list.offsetAddr;

			if (!Memory::IsValidAddress(list.pc)) {
				ERROR_LOG(Log::G3D, "DL PC = %08x WTF!!!!", list.pc);
				return DLResult::Done;
			}

			cycleLastPC = list.pc;
			cyclesExecuted += 60;
			downcount = list.stall == 0 ? 0x0FFFFFFF : (list.stall - list.pc) / 4;
			list.state = PSP_GE_DL_STATE_RUNNING;
			list.interrupted = false;

			gpuState = list.pc == list.stall ? GPUSTATE_STALL : GPUSTATE_RUNNING;

			// To enable breakpoints, we don't do fast matrix loads while debugger active.
			debugRecording_ = recorder_.IsActive();
			useFastRunLoop_ = !(dumpThisFrame_ || debugRecording_ || NeedsSlowInterpreter() || breakpoints_.HasBreakpoints());
		} else {
			resumingFromDebugBreak_ = false;
			// The bottom part of the gpuState loop below, that wasn't executed
			// when we bailed.
			downcount = list.stall == 0 ? 0x0FFFFFFF : (list.stall - list.pc) / 4;
			if (gpuState == GPUSTATE_STALL && list.pc != list.stall) {
				// Unstalled (Can this happen?)
				gpuState = GPUSTATE_RUNNING;
			}
			// Proceed...
		}

		const bool useFastRunLoop = useFastRunLoop_;
		const u32 hazardStartPc = list.pc;  // TEMPORARY diagnostics

		while (gpuState == GPUSTATE_RUNNING) {
			if (list.pc == list.stall) {
				gpuState = GPUSTATE_STALL;
				downcount = 0;
			}

			if (useFastRunLoop) {
				// When no Ge debugger is active, we go full speed.
				FastRunLoop(list);
			} else {
				// When a Ge debugger is active (or similar), we do more checking.
				if (!SlowRunLoop(list)) {
					// Hit a breakpoint, so we set the state and bail. We can resume later.
					// TODO: Cycle counting might need some more care?
					FinishDeferred();
					_dbg_assert_(!recorder_.IsActive());

					resumingFromDebugBreak_ = true;
					return DLResult::DebugBreak;
				}
			}

			downcount = list.stall == 0 ? 0x0FFFFFFF : (list.stall - list.pc) / 4;
			if (gpuState == GPUSTATE_STALL && list.pc != list.stall) {
				// Unstalled (Can this happen?)
				gpuState = GPUSTATE_RUNNING;
			}
		}

		if (gpuState == GPUSTATE_STALL)
			FinishDeferredAtStall();  // DavPSP: DAVPSP_STALLDECODE (Vulkan)
		else
			FinishDeferred();
		if (perf::geReadTrackOn && list.pc > hazardStartPc)
			perf::OnHazardRead(perf::HZ_LIST, hazardStartPc, list.pc - hazardStartPc);  // TEMPORARY diagnostics
		if (debugRecording_)
			recorder_.NotifyCPU();

		// We haven't run the op at list.pc, so it shouldn't count.
		if (cycleLastPC != list.pc) {
			UpdatePC(list.pc - 4, list.pc);
		}

		list.offsetAddr = gstate_c.offsetAddr;

		switch (gpuState) {
		case GPUSTATE_DONE:
		case GPUSTATE_ERROR:
			// don't do anything - though dunno about error...
			break;
		case GPUSTATE_STALL:
			// Resume work on this same display list later.
			return DLResult::Done;
		default:
			return DLResult::Error;
		}

		// Some other list could've taken the spot while we dilly-dallied around, so we need the check.
		// Yes, this does happen.
		if (list.state != PSP_GE_DL_STATE_QUEUED) {
			// At the end, we can remove it from the queue and continue.
			dlQueue.erase(std::remove(dlQueue.begin(), dlQueue.end(), listIndex), dlQueue.end());
		}
	}

	currentList = nullptr;

	if (coreCollectDebugStats) {
		gpuStats.otherGPUCycles += cyclesExecuted;
	}

	drawCompleteTicks = startingTicks + cyclesExecuted;
	busyTicks = std::max(busyTicks, drawCompleteTicks);

	__GeTriggerSync(GPU_SYNC_DRAW, 1, drawCompleteTicks);
	// Since the event is in CoreTiming, we're in sync.  Just set 0 now.
	return DLResult::Done;
}

bool GPUCommon::ShouldSplitOverGe() const {
	// Check for debugger active.
	// We only need to do this if we want to be able to step through Ge display lists using the Ge debuggers.
	return NeedsSlowInterpreter() || breakpoints_.HasBreakpoints();
}

void GPUCommon::Execute_OffsetAddr(u32 op, u32 diff) {
	gstate_c.offsetAddr = op << 8;
}

void GPUCommon::Execute_Vaddr(u32 op, u32 diff) {
	gstate_c.vertexAddr = gstate_c.getRelativeAddress(op & 0x00FFFFFF);
}

void GPUCommon::Execute_Iaddr(u32 op, u32 diff) {
	gstate_c.indexAddr = gstate_c.getRelativeAddress(op & 0x00FFFFFF);
}

void GPUCommon::Execute_Origin(u32 op, u32 diff) {
	if (currentList)
		gstate_c.offsetAddr = currentList->pc;
}

void GPUCommon::Execute_Jump(u32 op, u32 diff) {
	const u32 target = gstate_c.getRelativeAddress(op & 0x00FFFFFC);
	if (!Memory::IsValidAddress(target)) {
		ERROR_LOG(Log::G3D, "JUMP to illegal address %08x - ignoring! data=%06x", target, op & 0x00FFFFFF);
		UpdateState(GPUSTATE_ERROR);
		return;
	}
	UpdatePC(currentList->pc, target - 4);
	currentList->pc = target - 4; // pc will be increased after we return, counteract that
}

void GPUCommon::Execute_BJump(u32 op, u32 diff) {
	if (!currentList->bboxResult) {
		// bounding box jump.
		const u32 target = gstate_c.getRelativeAddress(op & 0x00FFFFFC);
		gpuStats.numBBOXJumps++;
		if (Memory::IsValidAddress(target)) {
			UpdatePC(currentList->pc, target - 4);
			currentList->pc = target - 4; // pc will be increased after we return, counteract that
		} else {
			ERROR_LOG(Log::G3D, "BJUMP to illegal address %08x - ignoring! data=%06x", target, op & 0x00FFFFFF);
			UpdateState(GPUSTATE_ERROR);
		}
	}
}

void GPUCommon::Execute_Call(u32 op, u32 diff) {
	PROFILE_THIS_SCOPE("gpu_call");

	const u32 target = gstate_c.getRelativeAddress(op & 0x00FFFFFC);
	if (!Memory::IsValidAddress(target)) {
		ERROR_LOG(Log::G3D, "CALL to illegal address %08x - ignoring! data=%06x", target, op & 0x00FFFFFF);
		if (g_Config.bIgnoreBadMemAccess) {
			return;
		}
		UpdateState(GPUSTATE_ERROR);
		return;
	}
	DoExecuteCall(target);
}

void GPUCommon::DoExecuteCall(u32 target) {
	// Local variable for better codegen
	DisplayList *currentList = this->currentList;

	// Bone matrix optimization - many games will CALL a bone matrix (!).
	// We don't optimize during recording or debugging - so the matrix data gets recorded.
	if (useFastRunLoop_ && Memory::IsValidRange(target, 13 * 4) && (Memory::ReadUnchecked_U32(target) >> 24) == GE_CMD_BONEMATRIXDATA) {
		// Check for the end
		if ((Memory::ReadUnchecked_U32(target + 11 * 4) >> 24) == GE_CMD_BONEMATRIXDATA &&
			(Memory::ReadUnchecked_U32(target + 12 * 4) >> 24) == GE_CMD_RET &&
			(gstate.boneMatrixNumber & 0x00FFFFFF) <= 96 - 12) {
			// Yep, pretty sure this is a bone matrix call.  Double check stall first.
			if (target > currentList->stall || target + 12 * 4 < currentList->stall) {
				FastLoadBoneMatrix(target);
				return;
			}
		}
	}

	if (currentList->stackptr == ARRAY_SIZE(currentList->stack)) {
		ERROR_LOG(Log::G3D, "CALL: Stack full!");
		// TODO: UpdateState(GPUSTATE_ERROR) ?
	} else {
		auto &stackEntry = currentList->stack[currentList->stackptr++];
		stackEntry.pc = currentList->pc + 4;
		stackEntry.offsetAddr = gstate_c.offsetAddr;
		// The base address is NOT saved/restored for a regular call.
		UpdatePC(currentList->pc, target - 4);
		currentList->pc = target - 4;	// pc will be increased after we return, counteract that
	}
}

void GPUCommon::Execute_Ret(u32 op, u32 diff) {
	// Local variable for better codegen
	DisplayList *currentList = this->currentList;
	if (currentList->stackptr == 0) {
		DEBUG_LOG(Log::G3D, "RET: Stack empty!");
	} else {
		auto &stackEntry = currentList->stack[--currentList->stackptr];
		gstate_c.offsetAddr = stackEntry.offsetAddr;
		// We always clear the top (uncached/etc.) bits
		const u32 target = stackEntry.pc & 0x0FFFFFFF;
		UpdatePC(currentList->pc, target - 4);
		currentList->pc = target - 4;
#ifdef _DEBUG
		if (!Memory::IsValidAddress(currentList->pc)) {
			ERROR_LOG_REPORT(Log::G3D, "Invalid DL PC %08x on return", currentList->pc);
			UpdateState(GPUSTATE_ERROR);
		}
#endif
	}
}

void GPUCommon::Execute_End(u32 op, u32 diff) {
	if (flushOnParams_) {
		drawEngineCommon_->FlushQueuedDepth();
		Flush();
	}

	const u32 prev = Memory::ReadUnchecked_U32(currentList->pc - 4);
	UpdatePC(currentList->pc, currentList->pc);
	// Count in a few extra cycles on END.
	cyclesExecuted += 60;

	switch (prev >> 24) {
	case GE_CMD_SIGNAL:
		{
			// TODO: see http://code.google.com/p/jpcsp/source/detail?r=2935#
			SignalBehavior behaviour = static_cast<SignalBehavior>((prev >> 16) & 0xFF);
			const int signal = prev & 0xFFFF;
			const int enddata = op & 0xFFFF;
			bool trigger = true;
			currentList->subIntrToken = signal;

			switch (behaviour) {
			case PSP_GE_SIGNAL_HANDLER_SUSPEND:
				// Suspend the list, and call the signal handler.  When it's done, resume.
				// Before sdkver 0x02000010, listsync should return paused.
				if (sceKernelGetCompiledSdkVersion() <= 0x02000010)
					currentList->state = PSP_GE_DL_STATE_PAUSED;
				currentList->signal = behaviour;
				DEBUG_LOG(Log::G3D, "Signal with wait. signal/end: %04x %04x", signal, enddata);
				break;
			case PSP_GE_SIGNAL_HANDLER_CONTINUE:
				// Resume the list right away, then call the handler.
				currentList->signal = behaviour;
				DEBUG_LOG(Log::G3D, "Signal without wait. signal/end: %04x %04x", signal, enddata);
				break;
			case PSP_GE_SIGNAL_HANDLER_PAUSE:
				// Pause the list instead of ending at the next FINISH.
				// Call the handler with the PAUSE signal value at that FINISH.
				// Technically, this ought to trigger an interrupt, but it won't do anything.
				// But right now, signal is always reset by interrupts, so that causes pause to not work.
				trigger = false;
				currentList->signal = behaviour;
				DEBUG_LOG(Log::G3D, "Signal with Pause. signal/end: %04x %04x", signal, enddata);
				break;
			case PSP_GE_SIGNAL_SYNC:
				// Acts as a memory barrier, never calls any user code.
				// Technically, this ought to trigger an interrupt, but it won't do anything.
				// Triggering here can cause incorrect rescheduling, which breaks 3rd Birthday.
				// However, this is likely a bug in how GE signal interrupts are handled.
				trigger = false;
				currentList->signal = behaviour;
				DEBUG_LOG(Log::G3D, "Signal with Sync. signal/end: %04x %04x", signal, enddata);
				break;
			case PSP_GE_SIGNAL_JUMP:
			case PSP_GE_SIGNAL_RJUMP:
			case PSP_GE_SIGNAL_OJUMP:
				{
					trigger = false;
					currentList->signal = behaviour;
					// pc will be increased after we return, counteract that.
					u32 target = (((signal << 16) | enddata) & 0xFFFFFFFC) - 4;
					const char *targetType = "absolute";
					if (behaviour == PSP_GE_SIGNAL_RJUMP) {
						target += currentList->pc - 4;
						targetType = "relative";
					} else if (behaviour == PSP_GE_SIGNAL_OJUMP) {
						target = gstate_c.getRelativeAddress(target);
						targetType = "origin";
					}

					if (!Memory::IsValidAddress(target)) {
						ERROR_LOG_REPORT(Log::G3D, "Signal with Jump (%s): bad address. signal/end: %04x %04x", targetType, signal, enddata);
						UpdateState(GPUSTATE_ERROR);
					} else {
						UpdatePC(currentList->pc, target);
						currentList->pc = target;
						DEBUG_LOG(Log::G3D, "Signal with Jump (%s). signal/end: %04x %04x", targetType, signal, enddata);
					}
				}
				break;
			case PSP_GE_SIGNAL_CALL:
			case PSP_GE_SIGNAL_RCALL:
			case PSP_GE_SIGNAL_OCALL:
				{
					trigger = false;
					currentList->signal = behaviour;
					// pc will be increased after we return, counteract that.
					u32 target = (((signal << 16) | enddata) & 0xFFFFFFFC) - 4;
					const char *targetType = "absolute";
					if (behaviour == PSP_GE_SIGNAL_RCALL) {
						target += currentList->pc - 4;
						targetType = "relative";
					} else if (behaviour == PSP_GE_SIGNAL_OCALL) {
						target = gstate_c.getRelativeAddress(target);
						targetType = "origin";
					}

					if (currentList->stackptr == ARRAY_SIZE(currentList->stack)) {
						ERROR_LOG_REPORT(Log::G3D, "Signal with Call (%s): stack full. signal/end: %04x %04x", targetType, signal, enddata);
					} else if (!Memory::IsValidAddress(target)) {
						ERROR_LOG_REPORT(Log::G3D, "Signal with Call (%s): bad address. signal/end: %04x %04x", targetType, signal, enddata);
						UpdateState(GPUSTATE_ERROR);
					} else {
						// TODO: This might save/restore other state...
						auto &stackEntry = currentList->stack[currentList->stackptr++];
						stackEntry.pc = currentList->pc;
						stackEntry.offsetAddr = gstate_c.offsetAddr;
						stackEntry.baseAddr = gstate.base;
						UpdatePC(currentList->pc, target);
						currentList->pc = target;
						DEBUG_LOG(Log::G3D, "Signal with Call (%s). signal/end: %04x %04x", targetType, signal, enddata);
					}
				}
				break;
			case PSP_GE_SIGNAL_RET:
				{
					trigger = false;
					currentList->signal = behaviour;
					if (currentList->stackptr == 0) {
						ERROR_LOG_REPORT(Log::G3D, "Signal with Return: stack empty. signal/end: %04x %04x", signal, enddata);
					} else {
						// TODO: This might save/restore other state...
						auto &stackEntry = currentList->stack[--currentList->stackptr];
						gstate_c.offsetAddr = stackEntry.offsetAddr;
						gstate.base = stackEntry.baseAddr;
						UpdatePC(currentList->pc, stackEntry.pc);
						currentList->pc = stackEntry.pc;
						DEBUG_LOG(Log::G3D, "Signal with Return. signal/end: %04x %04x", signal, enddata);
					}
				}
				break;
			default:
				ERROR_LOG_REPORT(Log::G3D, "UNKNOWN Signal UNIMPLEMENTED %i ! signal/end: %04x %04x", behaviour, signal, enddata);
				break;
			}
			// TODO: Technically, jump/call/ret should generate an interrupt, but before the pc change maybe?
			if (currentList->interruptsEnabled && trigger) {
				if (__GeTriggerInterrupt(currentList->id, currentList->pc, startingTicks + cyclesExecuted)) {
					currentList->pendingInterrupt = true;
					UpdateState(GPUSTATE_INTERRUPT);
				}
			}
		}
		break;
	case GE_CMD_FINISH:
		switch (currentList->signal) {
		case PSP_GE_SIGNAL_HANDLER_PAUSE:
			currentList->state = PSP_GE_DL_STATE_PAUSED;
			if (currentList->interruptsEnabled) {
				if (__GeTriggerInterrupt(currentList->id, currentList->pc, startingTicks + cyclesExecuted)) {
					currentList->pendingInterrupt = true;
					UpdateState(GPUSTATE_INTERRUPT);
				}
			}
			break;

		case PSP_GE_SIGNAL_SYNC:
			currentList->signal = PSP_GE_SIGNAL_NONE;
			// TODO: Technically this should still cause an interrupt.  Probably for memory sync.
			break;

		default:
			FlushImm();
			currentList->subIntrToken = prev & 0xFFFF;
			UpdateState(GPUSTATE_DONE);
			// Since we marked done, we have to restore the context now before the next list runs.
			if (currentList->started && currentList->context.IsValid()) {
				gstate.Restore(currentList->context);
				ReapplyGfxState();
				// Don't restore the context again.
				currentList->started = false;
			}

			if (currentList->interruptsEnabled && __GeTriggerInterrupt(currentList->id, currentList->pc, startingTicks + cyclesExecuted)) {
				currentList->pendingInterrupt = true;
			} else {
				currentList->state = PSP_GE_DL_STATE_COMPLETED;
				currentList->waitUntilTicks = startingTicks + cyclesExecuted;
				busyTicks = std::max(busyTicks, currentList->waitUntilTicks);
				__GeTriggerSync(GPU_SYNC_LIST, currentList->id, currentList->waitUntilTicks);
			}
			break;
		}
		break;
	default:
		DEBUG_LOG(Log::G3D, "END: Not finished: %06x", prev & 0xFFFFFF);
		break;
	}
}

void GPUCommon::Execute_BoundingBox(u32 op, u32 diff) {
	// Just resetting, nothing to check bounds for.
	const u32 count = op & 0xFFFF;
	if (count == 0) {
		currentList->bboxResult = false;
		return;
	}

	// Approximate based on timings of several counts on a PSP.
	cyclesExecuted += count * 22;

	const u32 vertType = gstate.vertType;

	const bool useInds = (vertType & GE_VTYPE_IDX_MASK) != 0;
	const VertexDecoder *dec = drawEngineCommon_->GetVertexDecoder(vertType);
	int bytesRead = (useInds ? 1 : dec->VertexSize()) * count;

	if (!Memory::IsValidRange(gstate_c.vertexAddr, bytesRead)) {
		ERROR_LOG_REPORT_ONCE(boundingbox, Log::G3D, "Bad bounding box data: %06x", count);
		// Data seems invalid. Let's assume the box test passed.
		currentList->bboxResult = true;
		return;
	}
	const void *control_points = Memory::GetPointerUnchecked(gstate_c.vertexAddr);  // we checked the range above.

	const void *inds = nullptr;
	if (useInds) {
		const int indexSizeShift = ((vertType & GE_VTYPE_IDX_MASK) >> GE_VTYPE_IDX_SHIFT) - 1;
		if (!Memory::IsValidRange(gstate_c.indexAddr, count << indexSizeShift)) {
			ERROR_LOG_REPORT_ONCE(boundingboxInds, Log::G3D, "Invalid inds in bounding box check");
			currentList->bboxResult = true;
			return;
		}
		inds = Memory::GetPointerUnchecked(gstate_c.indexAddr);
	}

	// Test if the bounding box is within the drawing region.
	// The PSP only seems to vary the result based on a single range of 0x100.
	if (count > 0x200) {
		// The second to last set of 0x100 is checked (even for odd counts.)
		size_t skipSize = (count - 0x200) * dec->VertexSize();
		currentList->bboxResult = drawEngineCommon_->TestBoundingBox((const uint8_t *)control_points + skipSize, inds, 0x100, dec, vertType);
	} else if (count > 0x100) {
		int checkSize = count - 0x100;
		currentList->bboxResult = drawEngineCommon_->TestBoundingBox(control_points, inds, checkSize, dec, vertType);
	} else {
		currentList->bboxResult = drawEngineCommon_->TestBoundingBox(control_points, inds, count, dec, vertType);
	}
	AdvanceVerts(gstate.vertType, count, bytesRead);
}

void GPUCommon::Execute_MorphWeight(u32 op, u32 diff) {
	gstate_c.morphWeights[(op >> 24) - GE_CMD_MORPHWEIGHT0] = getFloat24(op);
}

void GPUCommon::Execute_ImmVertexAlphaPrim(u32 op, u32 diff) {
	// Safety check.
	if (immCount_ >= MAX_IMMBUFFER_SIZE) {
		// Only print once for each overrun.
		if (immCount_ == MAX_IMMBUFFER_SIZE) {
			ERROR_LOG_REPORT_ONCE(exceed_imm_buffer, Log::G3D, "Exceeded immediate draw buffer size. gstate.imm_ap=%06x , prim=%d", gstate.imm_ap & 0xFFFFFF, (int)immPrim_);
		}
		if (immCount_ < 0x7fffffff)  // Paranoia :)
			immCount_++;
		return;
	}

	const int prim = (op >> 8) & 0x7;
	if (prim != GE_PRIM_KEEP_PREVIOUS) {
		// Flush before changing the prim type.  Only continue can be used to continue a prim.
		FlushImm();
	}

	TransformedVertex &v = immBuffer_[immCount_++];

	// ThrillVille does a clear with this, additional parameters found via tests.
	// The current vtype affects how the coordinate is processed.
	if (gstate.isModeThrough()) {
		v.x = ((int)(gstate.imm_vscx & 0xFFFF) - 0x8000) / 16.0f;
		v.y = ((int)(gstate.imm_vscy & 0xFFFF) - 0x8000) / 16.0f;
	} else {
		int offsetX = gstate.getOffsetX16();
		int offsetY = gstate.getOffsetY16();
		v.x = ((int)(gstate.imm_vscx & 0xFFFF) - offsetX) / 16.0f;
		v.y = ((int)(gstate.imm_vscy & 0xFFFF) - offsetY) / 16.0f;
	}
	v.z = gstate.imm_vscz & 0xFFFF;
	v.pos_w = 1.0f;
	v.u = getFloat24(gstate.imm_vtcs);
	v.v = getFloat24(gstate.imm_vtct);
	v.uv_w = getFloat24(gstate.imm_vtcq);
	v.color0_32 = (gstate.imm_cv & 0xFFFFFF) | (gstate.imm_ap << 24);
	// TODO: When !gstate.isModeThrough(), direct fog coefficient (0 = entirely fog), ignore fog flag (also GE_IMM_FOG.)
	v.fog = (gstate.imm_fc & 0xFF) / 255.0f;
	// TODO: Apply if gstate.isUsingSecondaryColor() && !gstate.isModeThrough(), ignore lighting flag.
	v.color1_32 = gstate.imm_scv & 0xFFFFFF;
	if (prim != GE_PRIM_KEEP_PREVIOUS) {
		immPrim_ = (GEPrimitiveType)prim;
		// Flags seem to only be respected from the first prim.
		immFlags_ = op & 0x00FFF800;
		immFirstSent_ = false;
	} else if (prim == GE_PRIM_KEEP_PREVIOUS && immPrim_ != GE_PRIM_INVALID) {
		static constexpr int flushPrimCount[] = { 1, 2, 0, 3, 0, 0, 2, 0 };
		// Instead of finding a proper point to flush, we just emit prims when we can.
		if (immCount_ == flushPrimCount[immPrim_ & 7])
			FlushImm();
	} else {
		ERROR_LOG_REPORT_ONCE(imm_draw_prim, Log::G3D, "Immediate draw: Unexpected primitive %d at count %d", prim, immCount_);
	}
}

void GPUCommon::FlushImm() {
	if (immCount_ == 0 || immPrim_ == GE_PRIM_INVALID)
		return;

	if (gstate_c.skipDrawReason & (SKIPDRAW_SKIPFRAME | SKIPDRAW_NON_DISPLAYED_FB)) {
		// No idea how many cycles to skip, heh.
		immCount_ = 0;
		return;
	}

	// Ignore immediate point primitives with a X/Y of 0.
	// These are accidentally created when games clear the graphics state.
	if (immCount_ == 1 && immPrim_ == GE_PRIM_POINTS && immBuffer_[0].x == 0 && immBuffer_[0].y == 0 && immBuffer_[0].z == 0 && immBuffer_[0].color0_32 == 0) {
		immCount_ = 0;
		return;
	}

	SetDrawType(DRAW_PRIM, immPrim_);

	gstate_c.UpdateUVScaleOffset();

	VirtualFramebuffer *vfb = nullptr;
	if (framebufferManager_) {
		bool changed;
		vfb = framebufferManager_->SetRenderFrameBuffer(gstate_c.IsDirty(DIRTY_FRAMEBUF), gstate_c.skipDrawReason, &changed);
	}
	if (vfb) {
		CheckDepthUsage(vfb);
	}

	bool antialias = (immFlags_ & GE_IMM_ANTIALIAS) != 0;
	bool prevAntialias = gstate.isAntiAliasEnabled();
	bool shading = (immFlags_ & GE_IMM_SHADING) != 0;
	bool prevShading = gstate.getShadeMode() == GE_SHADE_GOURAUD;
	bool cullEnable = (immFlags_ & GE_IMM_CULLENABLE) != 0;
	bool prevCullEnable = gstate.isCullEnabled();
	int cullMode = (immFlags_ & GE_IMM_CULLFACE) != 0 ? 1 : 0;
	bool texturing = (immFlags_ & GE_IMM_TEXTURE) != 0;
	bool prevTexturing = gstate.isTextureMapEnabled();
	bool fog = (immFlags_ & GE_IMM_FOG) != 0;
	bool prevFog = gstate.isFogEnabled();
	bool dither = (immFlags_ & GE_IMM_DITHER) != 0;
	bool prevDither = gstate.isDitherEnabled();

	if ((immFlags_ & GE_IMM_CLIPMASK) != 0) {
		WARN_LOG_REPORT_ONCE(geimmclipvalue, Log::G3D, "Imm vertex used clip value, flags=%06x", immFlags_);
	}

	bool changed = texturing != prevTexturing || cullEnable != prevCullEnable || dither != prevDither;
	changed = changed || prevShading != shading || prevFog != fog;
	if (changed) {
		Flush();
		gstate.antiAliasEnable = (GE_CMD_ANTIALIASENABLE << 24) | (int)antialias;
		gstate.shademodel = (GE_CMD_SHADEMODE << 24) | (int)shading;
		gstate.cullfaceEnable = (GE_CMD_CULLFACEENABLE << 24) | (int)cullEnable;
		gstate.textureMapEnable = (GE_CMD_TEXTUREMAPENABLE << 24) | (int)texturing;
		gstate.fogEnable = (GE_CMD_FOGENABLE << 24) | (int)fog;
		gstate.ditherEnable = (GE_CMD_DITHERENABLE << 24) | (int)dither;
		gstate_c.Dirty(DIRTY_VERTEXSHADER_STATE | DIRTY_FRAGMENTSHADER_STATE | DIRTY_RASTER_STATE | DIRTY_VIEWPORTSCISSOR_STATE | DIRTY_UVSCALEOFFSET | DIRTY_CULLRANGE);
	}

	drawEngineCommon_->DispatchSubmitImm(immPrim_, immBuffer_, immCount_, cullMode, immFirstSent_);
	immCount_ = 0;
	immFirstSent_ = true;

	if (changed) {
		Flush();
		gstate.antiAliasEnable = (GE_CMD_ANTIALIASENABLE << 24) | (int)prevAntialias;
		gstate.shademodel = (GE_CMD_SHADEMODE << 24) | (int)prevShading;
		gstate.cullfaceEnable = (GE_CMD_CULLFACEENABLE << 24) | (int)prevCullEnable;
		gstate.textureMapEnable = (GE_CMD_TEXTUREMAPENABLE << 24) | (int)prevTexturing;
		gstate.fogEnable = (GE_CMD_FOGENABLE << 24) | (int)prevFog;
		gstate.ditherEnable = (GE_CMD_DITHERENABLE << 24) | (int)prevDither;
		gstate_c.Dirty(DIRTY_VERTEXSHADER_STATE | DIRTY_FRAGMENTSHADER_STATE | DIRTY_RASTER_STATE | DIRTY_VIEWPORTSCISSOR_STATE | DIRTY_UVSCALEOFFSET | DIRTY_CULLRANGE);
	}
}

void GPUCommon::Execute_Unknown(u32 op, u32 diff) {
	// Do nothing. We used to report here, but we're confident we have them all so no need to report unknown.
}

void GPUCommon::FastLoadBoneMatrix(u32 target) {
	const u32 num = gstate.boneMatrixNumber & 0x7F;
	_dbg_assert_msg_(num + 12 <= 96, "FastLoadBoneMatrix would corrupt memory");
	const u32 mtxNum = num / 12;
	u32 uniformsToDirty = DIRTY_BONEMATRIX0 << mtxNum;
	if (num != 12 * mtxNum) {
		uniformsToDirty |= DIRTY_BONEMATRIX0 << ((mtxNum + 1) & 7);
	}

	if (!g_Config.bSoftwareSkinning) {
		if (flushOnParams_) {
			Flush();
		}
		gstate_c.Dirty(uniformsToDirty);
	} else {
		gstate_c.deferredVertTypeDirty |= uniformsToDirty;
	}
	gstate.FastLoadBoneMatrix(target);

	cyclesExecuted += 2 * 14;  // one to reset the counter, 12 to load the matrix, and a return.

	if (coreCollectDebugStats) {
		gpuStats.otherGPUCycles += 2 * 14;
	}
}

struct DisplayList_v1 {
	int id;
	u32 startpc;
	u32 pc;
	u32 stall;
	DisplayListState state;
	SignalBehavior signal;
	int subIntrBase;
	u16 subIntrToken;
	DisplayListStackEntry stack[32];
	int stackptr;
	bool interrupted;
	u64 waitUntilTicks;
	bool interruptsEnabled;
	bool pendingInterrupt;
	bool started;
	size_t contextPtr;
	u32 offsetAddr;
	bool bboxResult;
};

struct DisplayList_v2 {
	int id;
	u32 startpc;
	u32 pc;
	u32 stall;
	DisplayListState state;
	SignalBehavior signal;
	int subIntrBase;
	u16 subIntrToken;
	DisplayListStackEntry stack[32];
	int stackptr;
	bool interrupted;
	u64 waitUntilTicks;
	bool interruptsEnabled;
	bool pendingInterrupt;
	bool started;
	PSPPointer<u32_le> context;
	u32 offsetAddr;
	bool bboxResult;
};

void GPUCommon::DoState(PointerWrap &p) {
	auto s = p.Section("GPUCommon", 1, 6);
	if (!s)
		return;

	Do<int>(p, dlQueue);
	if (s >= 4) {
		DoArray(p, dls, ARRAY_SIZE(dls));
	} else if (s >= 3) {
		// This may have been saved with or without padding, depending on platform.
		// We need to upconvert it to our consistently-padded struct.
		static const size_t DisplayList_v3_size = 452;
		static const size_t DisplayList_v4_size = 456;
		static_assert(DisplayList_v4_size == sizeof(DisplayList), "Make sure to change here when updating DisplayList");

		p.DoVoid(&dls[0], DisplayList_v3_size);
		dls[0].padding = 0;

		const u8 *savedPtr = *p.GetPPtr();
		const u32 *savedPtr32 = (const u32 *)savedPtr;
		// Here's the trick: the first member (id) is always the same as the index.
		// The second member (startpc) is always an address, or 0, never 1.  So we can see the padding.
		const bool hasPadding = savedPtr32[1] == 1;
		if (hasPadding) {
			u32 padding;
			Do(p, padding);
		}

		for (size_t i = 1; i < ARRAY_SIZE(dls); ++i) {
			p.DoVoid(&dls[i], DisplayList_v3_size);
			dls[i].padding = 0;
			if (hasPadding) {
				u32 padding;
				Do(p, padding);
			}
		}
	} else if (s >= 2) {
		for (size_t i = 0; i < ARRAY_SIZE(dls); ++i) {
			DisplayList_v2 oldDL;
			Do(p, oldDL);
			// Copy over everything except the last, new member (stackAddr.)
			memcpy(&dls[i], &oldDL, sizeof(DisplayList_v2));
			dls[i].stackAddr = 0;
		}
	} else {
		// Can only be in read mode here.
		for (size_t i = 0; i < ARRAY_SIZE(dls); ++i) {
			DisplayList_v1 oldDL;
			Do(p, oldDL);
			// On 32-bit, they're the same, on 64-bit oldDL is bigger.
			memcpy(&dls[i], &oldDL, sizeof(DisplayList_v1));
			// Fix the other fields.  Let's hope context wasn't important, it was a pointer.
			dls[i].context = 0;
			dls[i].offsetAddr = oldDL.offsetAddr;
			dls[i].bboxResult = oldDL.bboxResult;
			dls[i].stackAddr = 0;
		}
	}
	int currentID = 0;
	if (currentList != nullptr) {
		currentID = (int)(currentList - &dls[0]);
	}
	Do(p, currentID);
	if (currentID == 0) {
		currentList = nullptr;
	} else {
		currentList = &dls[currentID];
	}
	Do(p, interruptRunning);
	Do(p, gpuState);
	Do(p, isbreak);
	Do(p, drawCompleteTicks);
	Do(p, busyTicks);

	if (s >= 5) {
		Do(p, matrixVisible.all);
	}
	if (s >= 6) {
		Do(p, edramTranslation_);
	}
}

void GPUCommon::InterruptStart(int listid) {
	GeWorker::Barrier("InterruptStart");  // DavPSP GE thread
	interruptRunning = true;
}

void GPUCommon::InterruptEnd(int listid) {
	GeWorker::Barrier("InterruptEnd");  // DavPSP GE thread
	interruptRunning = false;
	isbreak = false;

	DisplayList &dl = dls[listid];
	dl.pendingInterrupt = false;
	// TODO: Unless the signal handler could change it?
	if (dl.state == PSP_GE_DL_STATE_COMPLETED || dl.state == PSP_GE_DL_STATE_NONE) {
		if (dl.started && dl.context.IsValid()) {
			gstate.Restore(dl.context);
			ReapplyGfxState();
		}
		dl.waitUntilTicks = 0;
		__GeTriggerWait(GPU_SYNC_LIST, listid);

		// Make sure the list isn't still queued since it's now completed.
		if (!dlQueue.empty()) {
			if (listid == dlQueue.front())
				PopDLQueue();
			else
				dlQueue.remove(listid);
		}
	}
}

// TODO: Maybe cleaner to keep this in GE and trigger the clear directly?
void GPUCommon::SyncEnd(GPUSyncType waitType, int listid, bool wokeThreads) {
	GeWorker::Barrier("SyncEnd");  // DavPSP GE thread
	if (waitType == GPU_SYNC_DRAW && wokeThreads)
	{
		for (int i = 0; i < DisplayListMaxCount; ++i) {
			if (dls[i].state == PSP_GE_DL_STATE_COMPLETED) {
				dls[i].state = PSP_GE_DL_STATE_NONE;
			}
		}
	}
}

bool GPUCommon::GetCurrentDisplayList(DisplayList &list) {
	if (!currentList) {
		return false;
	}
	list = *currentList;
	return true;
}

int GPUCommon::GetCurrentPrimCount() {
	DisplayList list;
	if (GetCurrentDisplayList(list)) {
		u32 cmd = Memory::Read_U32(list.pc);
		if ((cmd >> 24) == GE_CMD_PRIM || (cmd >> 24) == GE_CMD_BOUNDINGBOX) {
			return cmd & 0xFFFF;
		} else if ((cmd >> 24) == GE_CMD_BEZIER || (cmd >> 24) == GE_CMD_SPLINE) {
			u32 u = (cmd & 0x00FF) >> 0;
			u32 v = (cmd & 0xFF00) >> 8;
			return u * v;
		}
		return true;
	} else {
		// Current prim value.
		return gstate.cmdmem[GE_CMD_PRIM] & 0xFFFF;
	}
}

std::vector<DisplayList> GPUCommon::ActiveDisplayLists() {
	std::vector<DisplayList> result;
	result.reserve(dlQueue.size());

	for (int it : dlQueue) {
		result.push_back(dls[it]);
	}

	return result;
}

void GPUCommon::ResetListPC(int listID, u32 pc) {
	if (listID < 0 || listID >= DisplayListMaxCount) {
		_dbg_assert_msg_(false, "listID out of range: %d", listID);
		return;
	}

	Reporting::NotifyDebugger();
	dls[listID].pc = pc;
	downcount = 0;
}

void GPUCommon::ResetListStall(int listID, u32 stall) {
	if (listID < 0 || listID >= DisplayListMaxCount) {
		_dbg_assert_msg_(false, "listID out of range: %d", listID);
		return;
	}

	Reporting::NotifyDebugger();
	dls[listID].stall = stall;
	downcount = 0;
}

void GPUCommon::ResetListState(int listID, DisplayListState state) {
	if (listID < 0 || listID >= DisplayListMaxCount) {
		_dbg_assert_msg_(false, "listID out of range: %d", listID);
		return;
	}

	Reporting::NotifyDebugger();
	dls[listID].state = state;
	downcount = 0;
}

GPUDebugOp GPUCommon::DisassembleOp(u32 pc, u32 op) {
	char buffer[1024];
	u32 prev = Memory::IsValidAddress(pc - 4) ? Memory::ReadUnchecked_U32(pc - 4) : 0;
	GeDisassembleOp(pc, op, prev, buffer, sizeof(buffer));

	GPUDebugOp info;
	info.pc = pc;
	info.cmd = op >> 24;
	info.op = op;
	info.desc = buffer;
	return info;
}

std::vector<GPUDebugOp> GPUCommon::DisassembleOpRange(u32 startpc, u32 endpc) {
	char buffer[1024];
	std::vector<GPUDebugOp> result;
	GPUDebugOp info;

	// Don't trigger a pause.
	u32 prev = Memory::IsValidAddress(startpc - 4) ? Memory::Read_U32(startpc - 4) : 0;
	result.reserve((endpc - startpc) / 4);
	for (u32 pc = startpc; pc < endpc; pc += 4) {
		u32 op = Memory::IsValidAddress(pc) ? Memory::Read_U32(pc) : 0;
		GeDisassembleOp(pc, op, prev, buffer, sizeof(buffer));
		prev = op;

		info.pc = pc;
		info.cmd = op >> 24;
		info.op = op;
		info.desc = buffer;
		result.push_back(info);
	}
	return result;
}

u32 GPUCommon::GetRelativeAddress(u32 data) {
	return gstate_c.getRelativeAddress(data);
}

u32 GPUCommon::GetVertexAddress() {
	return gstate_c.vertexAddr;
}

u32 GPUCommon::GetIndexAddress() {
	return gstate_c.indexAddr;
}

const GPUgstate &GPUCommon::GetGState() {
	return gstate;
}

void GPUCommon::SetCmdValue(u32 op) {
	u32 cmd = op >> 24;
	u32 diff = op ^ gstate.cmdmem[cmd];

	Reporting::NotifyDebugger();
	PreExecuteOp(op, diff);
	gstate.cmdmem[cmd] = op;
	ExecuteOp(op, diff);
	downcount = 0;
}

void GPUCommon::DoBlockTransfer(u32 skipDrawReason) {
	u32 srcBasePtr = gstate.getTransferSrcAddress();
	u32 srcStride = gstate.getTransferSrcStride();

	u32 dstBasePtr = gstate.getTransferDstAddress();
	u32 dstStride = gstate.getTransferDstStride();

	int srcX = gstate.getTransferSrcX();
	int srcY = gstate.getTransferSrcY();

	int dstX = gstate.getTransferDstX();
	int dstY = gstate.getTransferDstY();

	int width = gstate.getTransferWidth();
	int height = gstate.getTransferHeight();

	int bpp = gstate.getTransferBpp();

	DEBUG_LOG(Log::G3D, "Block transfer: %08x/%x -> %08x/%x, %ix%ix%i (%i,%i)->(%i,%i)", srcBasePtr, srcStride, dstBasePtr, dstStride, width, height, bpp, srcX, srcY, dstX, dstY);
	gpuStats.numBlockTransfers++;

	// For VRAM, we wrap around when outside valid memory (mirrors still work.)
	if ((srcBasePtr & 0x04800000) == 0x04800000)
		srcBasePtr &= ~0x00800000;
	if ((dstBasePtr & 0x04800000) == 0x04800000)
		dstBasePtr &= ~0x00800000;

	// Use height less one to account for width, which can be greater or less than stride, and then add it on for the last line.
	// NOTE: The sizes are only used for validity checks and memory info tracking.
	const uint32_t src = srcBasePtr + (srcY * srcStride + srcX) * bpp;
	const uint32_t dst = dstBasePtr + (dstY * dstStride + dstX) * bpp;
	const uint32_t srcSize = ((height - 1) * srcStride) + width * bpp;
	const uint32_t dstSize = ((height - 1) * dstStride) + width * bpp;

	bool srcDstOverlap = src + srcSize > dst && dst + dstSize > src;
	bool srcValid = Memory::IsValidRange(src, srcSize);
	bool dstValid = Memory::IsValidRange(dst, dstSize);
	bool srcWraps = Memory::IsVRAMAddress(srcBasePtr) && !srcValid;
	bool dstWraps = Memory::IsVRAMAddress(dstBasePtr) && !dstValid;

	char tag[128];
	size_t tagSize = 0;

	// Tell the framebuffer manager to take action if possible. If it does the entire thing, let's just return.
	if (!framebufferManager_ || !framebufferManager_->NotifyBlockTransferBefore(dstBasePtr, dstStride, dstX, dstY, srcBasePtr, srcStride, srcX, srcY, width, height, bpp, skipDrawReason)) {
		// Do the copy! (Hm, if we detect a drawn video frame (see below) then we could maybe skip this?)
		// Can use GetPointerUnchecked because we checked the addresses above. We could also avoid them
		// entirely by walking a couple of pointers...

		// Simple case: just a straight copy, no overlap or wrapping.
		if (srcStride == dstStride && (u32)width == srcStride && !srcDstOverlap && srcValid && dstValid) {
			u32 srcLineStartAddr = srcBasePtr + (srcY * srcStride + srcX) * bpp;
			u32 dstLineStartAddr = dstBasePtr + (dstY * dstStride + dstX) * bpp;
			u32 bytesToCopy = width * height * bpp;

			const u8 *srcp = Memory::GetPointer(srcLineStartAddr);
			u8 *dstp = Memory::GetPointerWrite(dstLineStartAddr);
			memcpy(dstp, srcp, bytesToCopy);

			if (MemBlockInfoDetailed(bytesToCopy)) {
				NotifyMemInfoCopy(dst, src, bytesToCopy, "GPUBlockTransfer/");
			}
		} else if ((srcDstOverlap || srcWraps || dstWraps) && (srcValid || srcWraps) && (dstValid || dstWraps)) {
			// This path means we have either src/dst overlap, OR one or both of src and dst wrap.
			// This should be uncommon so it's the slowest path.
			u32 bytesToCopy = width * bpp;
			bool notifyDetail = MemBlockInfoDetailed(srcWraps || dstWraps ? 64 : bytesToCopy);
			bool notifyAll = !notifyDetail && MemBlockInfoDetailed(srcSize, dstSize);
			if (notifyDetail || notifyAll) {
				tagSize = FormatMemWriteTagAt(tag, sizeof(tag), "GPUBlockTransfer/", src, srcSize);
			}

			auto notifyingMemmove = [&](u32 d, u32 s, u32 sz) {
				const u8 *srcp = Memory::GetPointer(s);
				u8 *dstp = Memory::GetPointerWrite(d);
				memmove(dstp, srcp, sz);

				if (notifyDetail) {
					NotifyMemInfo(MemBlockFlags::READ, s, sz, tag, tagSize);
					NotifyMemInfo(MemBlockFlags::WRITE, d, sz, tag, tagSize);
				}
			};

			for (int y = 0; y < height; y++) {
				u32 srcLineStartAddr = srcBasePtr + ((y + srcY) * srcStride + srcX) * bpp;
				u32 dstLineStartAddr = dstBasePtr + ((y + dstY) * dstStride + dstX) * bpp;
				// If we already passed a wrap, we can use the quicker path.
				if ((srcLineStartAddr & 0x04800000) == 0x04800000)
					srcLineStartAddr &= ~0x00800000;
				if ((dstLineStartAddr & 0x04800000) == 0x04800000)
					dstLineStartAddr &= ~0x00800000;
				// These flags mean there's a wrap inside this line.
				bool srcLineWrap = !Memory::IsValidRange(srcLineStartAddr, bytesToCopy);
				bool dstLineWrap = !Memory::IsValidRange(dstLineStartAddr, bytesToCopy);

				if (!srcLineWrap && !dstLineWrap) {
					const u8 *srcp = Memory::GetPointer(srcLineStartAddr);
					u8 *dstp = Memory::GetPointerWrite(dstLineStartAddr);
					for (u32 i = 0; i < bytesToCopy; i += 64) {
						u32 chunk = i + 64 > bytesToCopy ? bytesToCopy - i : 64;
						memmove(dstp + i, srcp + i, chunk);
					}

					// If we're tracking detail, it's useful to have the gaps illustrated properly.
					if (notifyDetail) {
						NotifyMemInfo(MemBlockFlags::READ, srcLineStartAddr, bytesToCopy, tag, tagSize);
						NotifyMemInfo(MemBlockFlags::WRITE, dstLineStartAddr, bytesToCopy, tag, tagSize);
					}
				} else {
					// We can wrap at any point, so along with overlap this gets a bit complicated.
					// We're just going to do this the slow and easy way.
					u32 srcLinePos = srcLineStartAddr;
					u32 dstLinePos = dstLineStartAddr;
					for (u32 i = 0; i < bytesToCopy; i += 64) {
						u32 chunk = i + 64 > bytesToCopy ? bytesToCopy - i : 64;
						u32 srcValid = Memory::ClampValidSizeAt(srcLinePos, chunk);
						u32 dstValid = Memory::ClampValidSizeAt(dstLinePos, chunk);

						// First chunk, for which both are valid.
						u32 bothSize = std::min(srcValid, dstValid);
						if (bothSize != 0)
							notifyingMemmove(dstLinePos, srcLinePos, bothSize);

						// Now, whichever side has more valid (or the rest, if only one side must wrap.)
						u32 exclusiveSize = std::max(srcValid, dstValid) - bothSize;
						if (exclusiveSize != 0 && srcValid >= dstValid) {
							notifyingMemmove(PSP_GetVidMemBase(), srcLineStartAddr + bothSize, exclusiveSize);
						} else if (exclusiveSize != 0 && srcValid < dstValid) {
							notifyingMemmove(dstLineStartAddr + bothSize, PSP_GetVidMemBase(), exclusiveSize);
						}

						// Finally, if both src and dst wrapped, that portion.
						u32 wrappedSize = chunk - bothSize - exclusiveSize;
						if (wrappedSize != 0 && srcValid >= dstValid) {
							notifyingMemmove(PSP_GetVidMemBase() + exclusiveSize, PSP_GetVidMemBase(), wrappedSize);
						} else if (wrappedSize != 0 && srcValid < dstValid) {
							notifyingMemmove(PSP_GetVidMemBase(), PSP_GetVidMemBase() + exclusiveSize, wrappedSize);
						}

						srcLinePos += chunk;
						dstLinePos += chunk;
						if ((srcLinePos & 0x04800000) == 0x04800000)
							srcLinePos &= ~0x00800000;
						if ((dstLinePos & 0x04800000) == 0x04800000)
							dstLinePos &= ~0x00800000;
					}
				}
			}

			if (notifyAll) {
				if (srcWraps) {
					u32 validSize = Memory::ClampValidSizeAt(src, srcSize);
					NotifyMemInfo(MemBlockFlags::READ, src, validSize, tag, tagSize);
					NotifyMemInfo(MemBlockFlags::READ, PSP_GetVidMemBase(), srcSize - validSize, tag, tagSize);
				} else {
					NotifyMemInfo(MemBlockFlags::READ, src, srcSize, tag, tagSize);
				}
				if (dstWraps) {
					u32 validSize = Memory::ClampValidSizeAt(dst, dstSize);
					NotifyMemInfo(MemBlockFlags::WRITE, dst, validSize, tag, tagSize);
					NotifyMemInfo(MemBlockFlags::WRITE, PSP_GetVidMemBase(), dstSize - validSize, tag, tagSize);
				} else {
					NotifyMemInfo(MemBlockFlags::WRITE, dst, dstSize, tag, tagSize);
				}
			}
		} else if (srcValid && dstValid) {
			u32 bytesToCopy = width * bpp;
			bool notifyDetail = MemBlockInfoDetailed(bytesToCopy);
			bool notifyAll = !notifyDetail && MemBlockInfoDetailed(srcSize, dstSize);
			if (notifyDetail || notifyAll) {
				tagSize = FormatMemWriteTagAt(tag, sizeof(tag), "GPUBlockTransfer/", src, srcSize);
			}

			for (int y = 0; y < height; y++) {
				u32 srcLineStartAddr = srcBasePtr + ((y + srcY) * srcStride + srcX) * bpp;
				u32 dstLineStartAddr = dstBasePtr + ((y + dstY) * dstStride + dstX) * bpp;

				const u8 *srcp = Memory::GetPointer(srcLineStartAddr);
				u8 *dstp = Memory::GetPointerWrite(dstLineStartAddr);
				memcpy(dstp, srcp, bytesToCopy);

				// If we're tracking detail, it's useful to have the gaps illustrated properly.
				if (notifyDetail) {
					NotifyMemInfo(MemBlockFlags::READ, srcLineStartAddr, bytesToCopy, tag, tagSize);
					NotifyMemInfo(MemBlockFlags::WRITE, dstLineStartAddr, bytesToCopy, tag, tagSize);
				}
			}

			if (notifyAll) {
				NotifyMemInfo(MemBlockFlags::READ, src, srcSize, tag, tagSize);
				NotifyMemInfo(MemBlockFlags::WRITE, dst, dstSize, tag, tagSize);
			}
		} else {
			// This seems to cause the GE to require a break/reset on a PSP.
			// TODO: Handle that and figure out which bytes are still copied?
			ERROR_LOG_REPORT_ONCE(invalidtransfer, Log::G3D, "Block transfer invalid: %08x/%x -> %08x/%x, %ix%ix%i (%i,%i)->(%i,%i)", srcBasePtr, srcStride, dstBasePtr, dstStride, width, height, bpp, srcX, srcY, dstX, dstY);
		}

		if (framebufferManager_) {
			// Fixes Gran Turismo's funky text issue, since it overwrites the current texture.
			{ perf::InvSourceScope diagInvSrc(perf::INV_SRC_BLOCKXFER); textureCache_->Invalidate(dstBasePtr + (dstY * dstStride + dstX) * bpp, height * dstStride * bpp, GPU_INVALIDATE_HINT); }
			framebufferManager_->NotifyBlockTransferAfter(dstBasePtr, dstStride, dstX, dstY, srcBasePtr, srcStride, srcX, srcY, width, height, bpp, skipDrawReason);
		}
	}

	// TODO: Correct timing appears to be 1.9, but erring a bit low since some of our other timing is inaccurate.
	cyclesExecuted += ((height * width * bpp) * 16) / 10;
}

bool GPUCommon::PerformMemoryCopy(u32 dest, u32 src, int size, GPUCopyFlag flags) {
	GeWorker::Barrier("PerformMemoryCopy");  // DavPSP GE thread
	if (size == 0) {
		_dbg_assert_msg_(false, "Zero-sized PerformMemoryCopy: %08x -> %08x, size %d (flag: %d)", src, dest, size, (int)flags);
		return false;
	}

	// If dest is not a valid address, just ignore.
	if (!Memory::IsValidAddress(dest)) {
		_dbg_assert_msg_(false, "Invalid address for PerformMemorySet: %08x, size %d", dest, size);
		return false;
	}

	// Check for invalid memory range. Should we reject? For now, let's clamp it.
	if (Memory::ClampValidSizeAt(dest, size) < (u32)size) {
		ERROR_LOG_REPORT_ONCE(invalidmemset, Log::G3D, "PerformMemorySet with invalid range: %08x, size %d", dest, size);
		size = Memory::ClampValidSizeAt(dest, size);
	}

	// Track stray copies of a framebuffer in RAM. MotoGP does this.
	if (framebufferManager_->MayIntersectFramebufferColor(src) || framebufferManager_->MayIntersectFramebufferColor(dest)) {
		if (!framebufferManager_->NotifyFramebufferCopy(src, dest, size, flags, gstate_c.skipDrawReason)) {
			// We use matching values in PerformReadbackToMemory/PerformWriteColorFromMemory.
			// Since they're identical we don't need to copy.
			if (dest != src) {
				if (Memory::IsValidRange(dest, size) && Memory::IsValidRange(src, size)) {
					memcpy(Memory::GetPointerWriteUnchecked(dest), Memory::GetPointerUnchecked(src), size);
				}
				if (MemBlockInfoDetailed(size)) {
					NotifyMemInfoCopy(dest, src, size, "GPUMemcpy/");
				}
			}
		}
		{ perf::InvSourceScope diagInvSrc(perf::INV_SRC_GECOPY); InvalidateCache(dest, size, GPU_INVALIDATE_HINT); }
		return true;
	}

	if (MemBlockInfoDetailed(size)) {
		NotifyMemInfoCopy(dest, src, size, "GPUMemcpy/");
	}
	{ perf::InvSourceScope diagInvSrc(perf::INV_SRC_GECOPY); InvalidateCache(dest, size, GPU_INVALIDATE_HINT); }
	if (!(flags & GPUCopyFlag::DEBUG_NOTIFIED))
		recorder_.NotifyMemcpy(dest, src, size);
	return false;
}

bool GPUCommon::PerformMemorySet(u32 dest, u8 v, int size) {
	GeWorker::Barrier("PerformMemorySet");  // DavPSP GE thread
	if (size == 0) {
		_dbg_assert_msg_(false, "Zero-sized PerformMemorySet: %08x, value %02x, size %d", dest, v, size);
		return false;
	}

	// If dest is not a valid address, just ignore.
	if (!Memory::IsValidAddress(dest)) {
		_dbg_assert_msg_(false, "Invalid address for PerformMemorySet: %08x, size %d", dest, size);
		return false;
	}

	// Check for invalid memory range. Should we reject? For now, let's clamp it.
	if (Memory::ClampValidSizeAt(dest, size) < (u32)size) {
		ERROR_LOG_REPORT_ONCE(invalidmemset, Log::G3D, "PerformMemorySet with invalid range: %08x, size %d", dest, size);
		size = Memory::ClampValidSizeAt(dest, size);
	}

	// This may indicate a memset, usually to 0, of a framebuffer.
	if (framebufferManager_->MayIntersectFramebufferColor(dest)) {
		Memory::Memset(dest, v, size, "GPUMemset");
		if (!framebufferManager_->NotifyFramebufferCopy(dest, dest, size, GPUCopyFlag::MEMSET, gstate_c.skipDrawReason)) {
			{ perf::InvSourceScope diagInvSrc(perf::INV_SRC_GECOPY); InvalidateCache(dest, size, GPU_INVALIDATE_HINT); }
		}
		return true;
	}

	NotifyMemInfo(MemBlockFlags::WRITE, dest, size, "GPUMemset");
	// Or perhaps a texture, let's invalidate.
	{ perf::InvSourceScope diagInvSrc(perf::INV_SRC_GECOPY); InvalidateCache(dest, size, GPU_INVALIDATE_HINT); }
	recorder_.NotifyMemset(dest, v, size);
	return false;
}

bool GPUCommon::PerformReadbackToMemory(u32 dest, int size) {
	GeWorker::Barrier("PerformReadbackToMemory");  // DavPSP GE thread
	if (Memory::IsVRAMAddress(dest)) {
		return PerformMemoryCopy(dest, dest, size, GPUCopyFlag::FORCE_DST_MATCH_MEM);
	}
	return false;
}

bool GPUCommon::PerformWriteColorFromMemory(u32 dest, int size) {
	GeWorker::Barrier("PerformWriteColorFromMemory");  // DavPSP GE thread
	if (Memory::IsVRAMAddress(dest)) {
		recorder_.NotifyUpload(dest, size);
		return PerformMemoryCopy(dest, dest, size, GPUCopyFlag::FORCE_SRC_MATCH_MEM | GPUCopyFlag::DEBUG_NOTIFIED);
	}
	return false;
}

void GPUCommon::PerformWriteFormattedFromMemory(u32 addr, int size, int frameWidth, GEBufferFormat format) {
	GeWorker::Barrier("PerformWriteFormattedFromMemory");  // DavPSP GE thread
	if (Memory::IsVRAMAddress(addr)) {
		framebufferManager_->PerformWriteFormattedFromMemory(addr, size, frameWidth, format);
	}
	textureCache_->NotifyWriteFormattedFromMemory(addr, size, frameWidth, format);
	{ perf::InvSourceScope diagInvSrc(perf::INV_SRC_GECOPY); InvalidateCache(addr, size, GPU_INVALIDATE_SAFE); }
}

bool GPUCommon::PerformWriteStencilFromMemory(u32 dest, int size, WriteStencil flags) {
	GeWorker::Barrier("PerformWriteStencilFromMemory");  // DavPSP GE thread
	if (framebufferManager_->MayIntersectFramebufferColor(dest)) {
		framebufferManager_->PerformWriteStencilFromMemory(dest, size, flags);
		return true;
	}
	return false;
}

bool GPUCommon::GetCurrentDrawAsDebugVertices(int count, std::vector<GPUDebugVertex> &vertices, std::vector<u16> &indices) {
	gstate_c.UpdateUVScaleOffset();
	return ::GetCurrentDrawAsDebugVertices(drawEngineCommon_, count, vertices, indices);
}

bool GPUCommon::DescribeCodePtr(const u8 *ptr, std::string &name) {
	// The only part of GPU emulation (other than software) that jits is the vertex decoder, currently,
	// which is owned by the drawengine.
	return drawEngineCommon_->DescribeCodePtr(ptr, name);
}

bool GPUCommon::NeedsSlowInterpreter() const {
	return breakNext_ != GPUDebug::BreakNext::NONE;
}

void GPUCommon::ClearBreakNext() {
	breakNext_ = GPUDebug::BreakNext::NONE;
	breakAtCount_ = -1;
	GPUStepping::ResumeFromStepping();
}

void GPUCommon::SetBreakNext(GPUDebug::BreakNext next) {
	breakNext_ = next;
	breakAtCount_ = -1;
	switch (next) {
	case GPUDebug::BreakNext::TEX:
		breakpoints_.AddTextureChangeTempBreakpoint();
		break;
	case GPUDebug::BreakNext::PRIM:
	case GPUDebug::BreakNext::COUNT:
		breakpoints_.AddCmdBreakpoint(GE_CMD_PRIM, true);
		breakpoints_.AddCmdBreakpoint(GE_CMD_BEZIER, true);
		breakpoints_.AddCmdBreakpoint(GE_CMD_SPLINE, true);
		breakpoints_.AddCmdBreakpoint(GE_CMD_VAP, true);
		breakpoints_.AddCmdBreakpoint(GE_CMD_TRANSFERSTART, true);  // We count block transfers as prims, too.
		break;
	case GPUDebug::BreakNext::CURVE:
		breakpoints_.AddCmdBreakpoint(GE_CMD_BEZIER, true);
		breakpoints_.AddCmdBreakpoint(GE_CMD_SPLINE, true);
		break;
	case GPUDebug::BreakNext::DRAW:
		// This is now handled by switching to BreakNext::PRIM when we encounter a flush.
		// This will take us to the following actual draw.
		primAfterDraw_ = true;
		break;
	case GPUDebug::BreakNext::BLOCK_TRANSFER:
		breakpoints_.AddCmdBreakpoint(GE_CMD_TRANSFERSTART, true);
		break;
	default:
		break;
	}

	if (GPUStepping::IsStepping()) {
		GPUStepping::ResumeFromStepping();
	}
}

void GPUCommon::SetBreakCount(int c, bool relative) {
	if (relative) {
		breakAtCount_ = primsThisFrame_ + c;
	} else {
		breakAtCount_ = c;
	}
}

GPUDebug::NotifyResult GPUCommon::NotifyCommand(u32 pc, GPUBreakpoints *breakpoints) {
	using namespace GPUDebug;

	u32 op = Memory::ReadUnchecked_U32(pc);
	u32 cmd = op >> 24;
	if (thisFlipNum_ != gpuStats.numFlips) {
		primsLastFrame_ = primsThisFrame_;
		primsThisFrame_ = 0;
		thisFlipNum_ = gpuStats.numFlips;
	}

	bool isPrim = false;

	bool process = true;  // Process is only for the restrictPrimRanges functionality
	if (cmd == GE_CMD_PRIM || cmd == GE_CMD_BEZIER || cmd == GE_CMD_SPLINE || cmd == GE_CMD_VAP || cmd == GE_CMD_TRANSFERSTART) {  // VAP is immediate mode prims.
		isPrim = true;
		primsThisFrame_++;

		// TODO: Should restricted prim ranges also avoid breakpoints?

		if (!restrictPrimRanges_.empty()) {
			process = false;
			for (const auto &range : restrictPrimRanges_) {
				if ((primsThisFrame_ + 1) >= range.first && (primsThisFrame_ + 1) <= range.second) {
					process = true;
					break;
				}
			}
		}
	}

	bool debugBreak = false;
	if (breakNext_ == BreakNext::OP) {
		debugBreak = true;
	} else if (breakNext_ == BreakNext::COUNT) {
		debugBreak = primsThisFrame_ == breakAtCount_;
	} else if (breakpoints->HasBreakpoints()) {
		debugBreak = breakpoints->IsBreakpoint(pc, op);
	}

	if (debugBreak && pc == skipPcOnce_) {
		INFO_LOG(Log::GeDebugger, "Skipping GE break at %08x (last break was here)", skipPcOnce_);
		skipPcOnce_ = 0;
		if (isPrim)
			primsThisFrame_--;  // Compensate for the wrong increment above - we didn't run anything.
		return process ? NotifyResult::Execute : NotifyResult::Skip;
	}
	skipPcOnce_ = 0;

	if (debugBreak) {
		breakpoints->ClearTempBreakpoints();

		u32 op = Memory::Read_U32(pc);
		auto info = DisassembleOp(pc, op);
		NOTICE_LOG(Log::GeDebugger, "Waiting at %08x, %s", pc, info.desc.c_str());

		skipPcOnce_ = pc;
		breakNext_ = BreakNext::NONE;
		// Not incrementing the prim counter!
		return NotifyResult::Break;  // caller will call GPUStepping::EnterStepping().
	}

	return process ? NotifyResult::Execute : NotifyResult::Skip;
}

void GPUCommon::NotifyFlush() {
	using namespace GPUDebug;
	if (breakNext_ == BreakNext::DRAW && !GPUStepping::IsStepping()) {
		// Break on the first PRIM after a flush.
		if (primAfterDraw_) {
			NOTICE_LOG(Log::GeDebugger, "Flush detected, breaking at next PRIM");
			primAfterDraw_ = false;

			// We've got one to rewind.
			primsThisFrame_--;

			// Switch to PRIM mode.
			SetBreakNext(BreakNext::PRIM);
		}
	}
}

void GPUCommon::NotifyDisplay(u32 framebuf, u32 stride, int format) {
	using namespace GPUDebug;
	if (breakNext_ == BreakNext::FRAME) {
		// Start stepping at the first op of the new frame.
		breakNext_ = BreakNext::OP;
	}
	recorder_.NotifyDisplay(framebuf, stride, format);
}

bool GPUCommon::SetRestrictPrims(std::string_view rule) {
	if (rule.empty() || rule == "*") {
		restrictPrimRanges_.clear();
		restrictPrimRule_.clear();
		return true;
	}

	if (GPUDebug::ParsePrimRanges(rule, &restrictPrimRanges_)) {
		restrictPrimRule_ = rule;
		return true;
	} else {
		return false;
	}
}
