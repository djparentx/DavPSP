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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <time.h>
#endif

#if defined(__linux__) && !defined(__ANDROID__) && (defined(__aarch64__) || defined(__x86_64__))
#include <pthread.h>
#include <signal.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <cxxabi.h>
#include <dlfcn.h>
#include <elf.h>
#include <map>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <sys/mman.h>
#include <execinfo.h>
#define DAVPSP_HOTPC_SUPPORTED 1
#endif

#include "Common/Data/Text/I18n.h"
#include "Common/Profiler/Profiler.h"
#include "Common/System/OSD.h"
#include "Common/System/PerfTimes.h"
#include "Common/TimeUtil.h"
#include "Core/Config.h"
#include "Core/CoreTiming.h"
#include "Core/Debugger/SymbolMap.h"
#include "Core/ELF/ParamSFO.h"
#include "Core/HLE/HLE.h"
#include "Core/MemMap.h"
#include "Common/ExceptionHandlerSetup.h"
#include "Core/MIPS/JitCommon/JitBlockCache.h"
#include "Core/MIPS/JitCommon/JitCommon.h"
#include "Core/MIPS/MIPS.h"
#include "Core/MIPS/MIPSTables.h"
#include "Core/MIPS/MIPSVFPUUtils.h"
#include "Core/PerfCounters.h"
#include "Core/System.h"
#include "GPU/GPU.h"
#include "GPU/GeWorker.h"
#include "GPU/GPUCommon.h"
#include "Core/HLE/sceKernelThread.h"
#include "Common/Thread/ThreadUtil.h"
#include "GPU/ge_constants.h"
#include "ext/xxhash.h"
#include "GPU/Debugger/GECommandTable.h"

namespace perf {

using Clock = std::chrono::steady_clock;

static constexpr double UPDATE_INTERVAL_MS = 1000.0;
static constexpr double PSP_VBLANKS_PER_SEC = 59.94;

// TEMPORARY diagnostics, remove after optimization
static constexpr const char *DIAG_LOG_PATH = "/opt/davpsp/davpsp_diag.log";
static constexpr const char *CPU_FREQ_PATH = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq";
static constexpr const char *GPU_FREQ_PATH = "/sys/class/devfreq/ff400000.gpu/cur_freq";
static constexpr const char *DMC_FREQ_PATH = "/sys/class/devfreq/dmc/cur_freq";
static constexpr const char *GPU_LOAD_PATH = "/sys/class/devfreq/ff400000.gpu/load";
static constexpr const char *DETAIL_LOG_PATH = "/opt/davpsp/davpsp_detail.log";
static constexpr const char *CRASH_PATH = "/opt/davpsp/davpsp_crash.txt";
static void InstallCrashReport();
static constexpr double HITCH_MS = 50.0;
// Host frame time of the last logged interval: a hitch must also be over twice this, so slow games don't log every frame.
static double lastIntervalHostFrameMs = 0.0;
static constexpr int DETAIL_TOP_N = 5;

// Interval accumulators
static bool started;
static Clock::time_point intervalStart;
static Clock::time_point lastFlip;
static bool haveLastFlip;
static unsigned int hostFrames, vblanks, actualFlips, skippedFrames;
static float minFrameAcc, avgFrameAcc, maxFrameAcc;
static unsigned int frameTimeCount;
static double emuCpuStartMs, rendCpuStartMs;
static int rendClockAtStart;

// Published values (read by the overlay on this same thread)
static float minFrameTime, avgFrameTime, maxFrameTime;
static float emuCpuUsage, emuCpuTime;
static float rendCpuUsage = -1.0f, rendCpuTime;

// TEMPORARY diagnostics: GPU statistics, summed per interval
enum GpuStat {
	GS_DRAWS, GS_FLUSHES, GS_VERTS, GS_TEXDECODE, GS_TEXHASH, GS_TEXINVAL,
	GS_UPLOADS, GS_READBACKS, GS_BLOCKREADBACKS, GS_FBOS, GS_COUNT
};
static double gpuStatAcc[GS_COUNT];
static unsigned int gpuStatFrames;

// TEMPORARY diagnostics: profiler categories shown as log columns, ms per host frame.
// "Flush" (Vulkan) and "flush" (GLES) share a column.
struct ProfColumn {
	const char *header;
	const char *names[2];
};
static const ProfColumn profColumns[] = {
	{ "jit",    { "jit", nullptr } },
	{ "jitc",   { "jitc", nullptr } },
	{ "jhash",  { "jithash", nullptr } },
	{ "syscl",  { "syscall", nullptr } },
	{ "timing", { "timing", nullptr } },
	{ "advnc",  { "advance", nullptr } },
	{ "gpucl",  { "gpu_call", nullptr } },
	{ "gloop",  { "gpuloop", nullptr } },
	{ "exprm",  { "execprim", nullptr } },
	{ "flush",  { "Flush", "flush" } },
	{ "block",  { "block", nullptr } },
	{ "texh",   { "texhash", nullptr } },
	{ "dectx",  { "decodetex", nullptr } },
	{ "shcmp",  { "shadercomp", nullptr } },
	{ "plbld",  { "pipelinebuild", nullptr } },
	{ "rmq",    { "renderman_q", nullptr } },
	{ "mixer",  { "mixer", nullptr } },
	{ "io_rw",  { "io_rw", nullptr } },
	// Parts of the Vulkan flush (hardware transform path), and the software transform path.
	{ "fdec",   { "fl_decode", nullptr } },
	{ "fpipe",  { "fl_pipeline", nullptr } },
	{ "ftex",   { "fl_tex", nullptr } },
	{ "fstate", { "fl_state", nullptr } },
	{ "fdraw",  { "fl_draw", nullptr } },
	{ "soft",   { "soft", nullptr } },
};
static constexpr int NUM_PROF_COLUMNS = (int)(sizeof(profColumns) / sizeof(profColumns[0]));

static FILE *diagLog;
static bool diagLogTried;
static Clock::time_point diagStart;
static std::string lastLoggedGame;

// ---------------------------------------------------------------------------
// TEMPORARY diagnostics: extra counters (everything below runs on the emulation thread
// unless noted; the hot PC signal handler only writes the sample ring).

// Per interval counters
static unsigned int jitBlocksCompiled, jitBlocksDestroyed, jitCacheClears;
static unsigned int jitClearGen;  // JIT cache clears since start (never reset).
static unsigned long long jitBlocksTotal, jitBlocksAtHostFrame;
static double invCount[INV_SRC_COUNT];
static double invMs[INV_SRC_COUNT];
static double invHashCount;
static thread_local InvSource invCurrent = INV_SRC_OTHER;  // per thread: the GE thread runs invalidations too
static double primSkin, primMorph;
static unsigned int vtypeChanges, decoderMisses;
static std::vector<uint32_t> vtypesSeen;
static uint32_t lastVtype = 0xFFFFFFFF;
static unsigned int f30Delays, vblankWaits;
static double f30DelayUs;
static int force30CheatState = 1;
static int markCount;

// Per interval HLE and interpreter fallback tallies
struct HleTally {
	unsigned int count;
	double seconds;
};
static std::unordered_map<const HLEFunction *, HleTally> hleTally;

static constexpr int INTERP_SLOTS = 512;
struct InterpSlot {
	const char *name;
	unsigned int count;
	unsigned int prefixed;  // executions with a non-default VFPU S/T/D prefix pending
	unsigned long long ticks;  // time spent in the interpreter function (counter ticks)
};
static InterpSlot interpSlots[INTERP_SLOTS];
static unsigned long long interpTotal;
static unsigned long long interpTotalTicks;
#if defined(__aarch64__) && defined(__linux__)
static inline unsigned long long InterpTicks() { unsigned long long v; asm volatile("mrs %0, cntvct_el0" : "=r"(v)); return v; }
static inline double InterpTickHz() { unsigned long long f; asm volatile("mrs %0, cntfrq_el0" : "=r"(f)); return f ? (double)f : 1e9; }
#else
static inline unsigned long long InterpTicks() { return (unsigned long long)(time_now_d() * 1e9); }
static inline double InterpTickHz() { return 1e9; }
#endif

// System readings
struct CpuTimes {
	unsigned long long busy, total;
};
static constexpr int MAX_CORES = 4;
static CpuTimes lastCpu[MAX_CORES];
static bool haveLastCpu;
static int socZone = -2, gpuZone = -2;

// Hitches
static Clock::time_point lastHostFrame;
static bool haveLastHostFrame;

// Detail log
static FILE *detailLog;
static bool detailLogTried;

// GPU time per Vulkan step, from the backend's timestamp queries (perf::g_gpuStepCallback).
struct GpuStepTally {
	unsigned int count = 0;
	unsigned long long draws = 0;
	// TEMPORARY diagnostics (gpupass depth columns)
	unsigned long long depthTest = 0, depthWrite = 0, stencil = 0;
	unsigned int clearFirst = 0, clearMask = 0, dsResolved = 0, dsRead = 0;
	double ms = 0.0;
};
static std::mutex gpuStepLock;
static std::unordered_map<std::string, GpuStepTally> gpuSteps;
static double gpuStepTotalMs;
static unsigned int gpuStepFrames;

// Removes "draws: N, " from a step description so passes group across frames; returns N (0 when absent).
static int SplitDraws(const char *desc, std::string &key) {
	const char *p = strstr(desc, "draws: ");
	if (!p) {
		key = desc;
		return 0;
	}
	const int draws = atoi(p + 7);
	const char *rest = strstr(p, ", ");
	key.assign(desc, p - desc);
	if (rest)
		key += rest + 2;
	return draws;
}

static void OnGpuStep(const char *description, double milliseconds) {
	std::string key;
	const int draws = SplitDraws(description, key);
	std::lock_guard<std::mutex> guard(gpuStepLock);
	if (key == "INIT")
		gpuStepFrames++;
	GpuStepTally &tally = gpuSteps[key];
	tally.count++;
	tally.draws += draws;
	tally.ms += milliseconds;
	gpuStepTotalMs += milliseconds;
}

static void OnGpuStepDepth(const char *description, const GpuStepDepth &d) {
	std::string key;
	SplitDraws(description, key);
	std::lock_guard<std::mutex> guard(gpuStepLock);
	GpuStepTally &tally = gpuSteps[key];
	tally.depthTest += d.depthTest;
	tally.depthWrite += d.depthWrite;
	tally.stencil += d.stencil;
	if (d.firstClear >= 0) {
		tally.clearFirst++;
		tally.clearMask |= (unsigned int)d.firstClear;
	}
}

static void OnGpuDepthRead(const char *storedByDescription, bool read) {
	std::string key;
	SplitDraws(storedByDescription, key);
	std::lock_guard<std::mutex> guard(gpuStepLock);
	GpuStepTally &tally = gpuSteps[key];
	tally.dsResolved++;
	if (read)
		tally.dsRead++;
}

// GE thread (DAVPSP_GE_THREAD=1): barriers by site, top 15 by ms waited; then posts and GE thread run time.
// TEMPORARY diagnostics: per-second totals of texture build parts (texbld line), summed per host frame in OnHostFrame.
static uint64_t secTexCount, secTexNs, secCreateNs, secPushNs, secDecodeNs, secVmaBytes, secVmaBlocks;
static void WriteGeBarriers(FILE *f, double t, double s) {
	if (!GeWorker::Enabled())
		return;
	struct Row {
		const char *who;
		unsigned int calls, busy;
		double waitMs;
	};
	std::vector<Row> rows;
	double totalWait = 0.0;
	GeWorker::TakeBarrierStats([&](const char *who, unsigned int calls, unsigned int busy, double waitMs) {
		rows.push_back({ who, calls, busy, waitMs });
		totalWait += waitMs;
	});
	std::sort(rows.begin(), rows.end(), [](const Row &a, const Row &b) { return a.waitMs != b.waitMs ? a.waitMs > b.waitMs : a.calls > b.calls; });
	for (int i = 0; i < (int)rows.size() && i < 15; i++) {
		fprintf(f, "%7.1f %-6s %4d %9.0f %9.2f %6.1f  busy/s=%.0f %s\n", t, "gebar", i + 1, rows[i].calls / s, rows[i].waitMs / s,
			totalWait > 0.0 ? rows[i].waitMs * 100.0 / totalWait : 0.0, rows[i].busy / s, rows[i].who);
	}
	unsigned int posts = 0, queued = 0;
	double workMs = 0.0;
	GeWorker::TakeWorkStats(&posts, &queued, &workMs);
	fprintf(f, "%7.1f %-6s %4s %9.0f %9.2f %6s  wait=%.2fms/s queued/s=%.0f work/job=%.3fms\n", t, "gework", "-", posts / s, workMs / s, "-",
		totalWait / s, queued / s, (posts + queued) ? workMs / (posts + queued) : 0.0);
	{
		unsigned int wakes = 0, spinHits = 0;
		double spinMs = 0.0;
		GeWorker::TakeSpinStats(&wakes, &spinHits, &spinMs);
		fprintf(f, "%7.1f %-6s %4s %9.0f %9.2f %6s  spin/s=%.0f spin_us=%d\n", t, "gespin", "-", wakes / s, spinMs / s, "-", spinHits / s, GeWorker::SpinUs());
	}
	// TEMPORARY diagnostics: texture builds per second (texbld): count = builds/s, ms = build ms/s, then the parts ms/s and new VMA blocks/s.
	const uint32_t vmaFrees = g_vmaFrees.exchange(0, std::memory_order_relaxed);
	fprintf(f, "%7.1f %-6s %4s %9.0f %9.2f %6s  create_ms=%.2f push_ms=%.2f dec_ms=%.2f vma/s=%.1f vma_mb/s=%.1f vma_free/s=%.1f\n", t, "texbld", "-", secTexCount / s, secTexNs / 1000000.0 / s, "-",
		secCreateNs / 1000000.0 / s, secPushNs / 1000000.0 / s, secDecodeNs / 1000000.0 / s, secVmaBlocks / s, secVmaBytes / 1048576.0 / s, vmaFrees / s);
	secTexCount = secTexNs = secCreateNs = secPushNs = secDecodeNs = secVmaBytes = secVmaBlocks = 0;
	{
		unsigned int segCalls = 0, segWrap = 0, segHashed = 0, segRewrite = 0;
		unsigned long long segBytes = 0;
		GeWorker::TakeStallSegStats(&segCalls, &segWrap, &segBytes, &segHashed, &segRewrite);
		if (segCalls) {
			fprintf(f, "%7.1f %-6s %4s %9.0f %9s %6s  wrap/s=%.0f avgbytes=%.0f hashed/s=%.0f rewrite/s=%.0f\n", t, "stallsg", "-", segCalls / s, "-", "-",
				segWrap / s, (double)segBytes / segCalls, segHashed / s, segRewrite / s);
		}
	}
	{
		unsigned int inlineCalls = 0;
		double inlineMs = 0.0;
		GeWorker::TakeStallInlineStats(&inlineCalls, &inlineMs);
		unsigned int routeInline = 0, routeWorker = 0;
		unsigned long long routeInlineBytes = 0, routeWorkerBytes = 0;
		GeWorker::TakeStallRouteStats(&routeInline, &routeInlineBytes, &routeWorker, &routeWorkerBytes);
		if (inlineCalls || routeWorker) {
			fprintf(f, "%7.1f %-6s %4s %9.0f %9.2f %6s  ms/run=%.3f inlbytes=%.0f worker/s=%.0f wrkbytes=%.0f max=%u\n", t, "stallinl", "-",
				inlineCalls / s, inlineMs / s, "-", inlineCalls ? inlineMs / inlineCalls : 0.0,
				routeInline ? (double)routeInlineBytes / routeInline : 0.0, routeWorker / s,
				routeWorker ? (double)routeWorkerBytes / routeWorker : 0.0, GeWorker::StallInlineMaxBytes());
		}
	}
	if (GeWorker::StallAsyncMode() != 0) {
		unsigned int stallCalls = 0, stallBusy = 0, stallPending = 0;
		GeWorker::TakeStallStats(&stallCalls, &stallBusy, &stallPending);
		const unsigned int deferred5 = GeWorker::TakeStall5Deferred();
		const unsigned int holds = GeWorker::TakeSuspendHolds();
		fprintf(f, "%7.1f %-6s %4s %9.0f %9s %6s  busy/s=%.0f pending/s=%.0f mode=%d deferred/s=%.0f held/s=%.0f\n", t, "stallq", "-", stallCalls / s, "-", "-",
			stallBusy / s, stallPending / s, GeWorker::StallAsyncMode(), deferred5 / s, holds / s);
		unsigned int idles = 0, idlesOut = 0, idleDrains = 0;
		double idleUs = 0.0, idleOutUs = 0.0;
		GeWorker::TakeIdleStats(&idles, &idlesOut, &idleUs, &idleOutUs, &idleDrains);
		fprintf(f, "%7.1f %-6s %4s %9.0f %9.2f %6s  ge_out/s=%.0f ge_out_ms=%.2f drains/s=%.0f idledrain=%d\n", t, "idlege", "-", idles / s, idleUs / 1000.0 / s, "-",
			idlesOut / s, idleOutUs / 1000.0 / s, idleDrains / s, GeWorker::IdleDrain() ? 1 : 0);
	}
	if (GeWorker::Enabled()) {
		unsigned int intrs = 0;
		double raiseUs = 0.0, runUs = 0.0, runMax = 0.0;
		GeWorker::TakeIntrLatency(&intrs, &raiseUs, &runUs, &runMax);
		fprintf(f, "%7.1f %-6s %4s %9.0f %9s %6s  raise_us=%.0f run_us=%.0f run_max_us=%.0f\n", t, "ivlat", "-", intrs / s, "-", "-",
			intrs ? raiseUs / intrs : 0.0, intrs ? runUs / intrs : 0.0, runMax);
	}
	if (GeWorker::StallAsyncMode() != 0) {
		if (GeWorker::StallAsyncMode() == 4) {
			unsigned int w[GeWorker::S4W_COUNT];
			GeWorker::TakeStall4Stats(w);
			fprintf(f, "%7.1f %-6s %4s %9.0f %9s %6s  segment/s=%.0f command/s=%.0f interrupt/s=%.0f list/s=%.0f posted/s=%.0f otherlist/s=%.0f\n",
				t, "stall4", "-", (w[0] + w[1] + w[2] + w[3] + w[4] + w[5]) / s, "-", "-",
				w[GeWorker::S4W_SEGMENT] / s, w[GeWorker::S4W_COMMAND] / s, w[GeWorker::S4W_INTERRUPT] / s, w[GeWorker::S4W_LIST] / s,
				w[GeWorker::S4W_POSTED] / s, w[GeWorker::S4W_OTHERLIST] / s);
		}
	}
}

static void WriteGpuSteps(FILE *f, double t, double s) {
	std::vector<std::pair<std::string, GpuStepTally>> steps;
	double total;
	unsigned int frames;
	{
		std::lock_guard<std::mutex> guard(gpuStepLock);
		steps.assign(gpuSteps.begin(), gpuSteps.end());
		total = gpuStepTotalMs;
		frames = gpuStepFrames;
		gpuSteps.clear();
		gpuStepTotalMs = 0.0;
		gpuStepFrames = 0;
	}
	if (steps.empty())
		return;
	std::sort(steps.begin(), steps.end(), [](const auto &a, const auto &b) { return a.second.ms > b.second.ms; });
	for (int i = 0; i < (int)steps.size() && i < 15; i++) {
		const GpuStepTally &g = steps[i].second;
		// Depth columns (TEMPORARY diagnostics): dt/dw/st = draws/s that compare depth, write depth, use stencil; clr1 = steps/s whose first
		// command is a clear, with the union of its aspects (c color, d depth, s stencil); dsread = of the depth/stencil stores of this step
		// that a later step replaced or read, how many were read first.
		char aspects[4] = "---";
		if (g.clearMask & 1) aspects[0] = 'c';
		if (g.clearMask & 2) aspects[1] = 'd';
		if (g.clearMask & 4) aspects[2] = 's';
		fprintf(f, "%7.1f %-6s %4d %9.0f %9.2f %6.1f  draws/s=%.0f dt/s=%.0f dw/s=%.0f st/s=%.0f clr1/s=%.0f:%s dsread=%u/%u %s\n", t, "gpupass", i + 1, g.count / s, g.ms / s,
			total > 0.0 ? g.ms * 100.0 / total : 0.0, g.draws / s, g.depthTest / s, g.depthWrite / s, g.stencil / s, g.clearFirst / s, aspects,
			g.dsRead, g.dsResolved, steps[i].first.c_str());
	}
	const unsigned int dsPossible = g_dsDiscardPossible.exchange(0, std::memory_order_relaxed);
	const unsigned int dsApplied = g_dsDiscardApplied.exchange(0, std::memory_order_relaxed);
	fprintf(f, "%7.1f %-6s %4s %9.0f %9.2f %6.1f  frames/s=%.1f ms/frame=%.2f passes=%u dsdiscard=%.0f/s applied=%.0f/s\n", t, "gpupass", "-", frames / s, total / s, 100.0,
		frames / s, frames ? total / frames : 0.0, (unsigned int)steps.size(), dsPossible / s, dsApplied / s);
}

static FILE *DetailLog() {
	if (!detailLogTried) {
		detailLogTried = true;
		detailLog = fopen(DETAIL_LOG_PATH, "w");
		if (detailLog) {
			unlink(CRASH_PATH);
			InstallCrashReport();
			g_gpuStepCallback = &OnGpuStep;
			g_gpuStepDepthCallback = &OnGpuStepDepth;
			g_gpuDepthReadCallback = &OnGpuDepthRead;
			fprintf(detailLog, "# gebar: GE thread barriers (only with DAVPSP_GE_THREAD=1), top 15 by wait: count = calls/s, ms = ms/s the emulation thread waited for the GE thread there, pct = %% of all waits, busy/s = calls that found the GE thread busy, site. gework: count = list runs posted to the GE thread per second, ms = GE thread busy ms/s, total wait ms/s, queued/s = jobs queued without waiting (InvalidateCache), ms per job. stallq (DAVPSP_STALLASYNC=1 to 4): count = stall updates that did not wait for the GE thread per second, busy/s = of those, the GE thread was still running earlier work, pending/s = of those, GE interrupts were still undelivered, mode. stall4 (mode 4): count = stall updates that waited instead per second, by reason: segment = first update, wrapped or over 64 KB; command = SIGNAL/FINISH/END/CALL/JUMP/BJUMP/RET/TRANSFERSTART released; interrupt = a GE interrupt not yet delivered; list = not waiting at the old stall; posted = GE thread busy with work queued after a barrier; otherlist = GE thread busy with another list. deferred/s (mode 5): continuations the GE thread handed back to the emulation thread because a GE interrupt or sync was still undelivered; held/s (modes 5, 6): queue runs that stopped at a list waiting for its HANDLER_SUSPEND signal handler. idlege (modes 1 to 6): count = idles/s (all PSP threads waiting), ms = emulated ms/s the idles skipped to the next CoreTiming event, ge_out/s and ge_out_ms = of those, idles that began with GE thread work or deferred calls pending, drains/s = barrier+drain rounds run before idling (DAVPSP_IDLEDRAIN=1). ivlat (GE thread on): count = GE interrupts/s, raise_us = avg emulated us from the GE reaching the signal to the interrupt being queued on the emulation thread, run_us = avg to its handler running, run_max_us. drawst: hardware-transform draws per render target (top 6 by draws), count = draws/s, fb = render target address, then per second: vertices, draws whose fragment shader discards for alpha test or color test, writes alpha 0 instead of discarding (d2z), blends, tests depth, writes depth, uses stencil. gespin: count = jobs/s that had to wake the sleeping GE thread, ms = GE thread ms/s spent spinning (DAVPSP_GESPIN=us), spin/s = times the spin caught a new job.\n");
			fprintf(detailLog, "# gpupass: GPU time per Vulkan step from timestamp queries, top 15 by GPU ms per second: count = steps/s, ms = GPU ms/s, pct = %% of GPU time, draws/s, step (type, tag, framebuffer, render area/size, L: load and S: store for color/depth/stencil, K keep C clear D don't care, S store). '-' line: frames/s, total GPU ms/s, ms per frame, distinct steps.\n");
			fprintf(detailLog, "# DavPSP detail log. hle: top syscalls by time per second. interp: instructions the JIT hands to the interpreter, per second; ms = time spent in the interpreter function per second (counter ticks, includes the timing overhead); pfx = how many of those ran with a VFPU S/T/D prefix set.\n");
			fprintf(detailLog, "# flush: draw flushes per second by the GE command that caused them. fsite: flushes outside the GE command loop per second by the native function that called Flush (pct = %% of those flushes). prim: prims per second by type. texhsh: top texture hash format/size by bytes. gesync: sceGeListSync/sceGeDrawSync calls and ms per second.\n");
			fprintf(detailLog, "# ovl (DAVPSP_OVLPROBE=1): windows from sceGeDrawSync (mode 0, GE finished) to the next sceGeListEnQueue/UpdateStallAddr, with the pages the GE read write-protected. count = windows/s, ms = avg window length, pct = %% of windows the CPU wrote into that type before the window ended, type (any = first of all types), safe = avg ms before the first write (window length if none), first = avg ms to the first write when there was one, pages = avg pages protected. '=' line: windows/s, ms to protect, runs = mprotect runs, faults = writes caught per window, histogram of 'any' safe ms over the interval.\n");
			fprintf(detailLog, "# jit: '=' line: count = blocks compiled/s, ms = ms/s in the JIT compiler, pct = %% of compiles of an address already compiled this run, addrs/s = distinct addresses, blocks_run = distinct addresses compiled this run. jitadr: top 6 compiled addresses this interval (count/s, run = times compiled this run, function). jitinv: top 6 InvalidateICache callers by blocks destroyed (count = calls/s, blocks/s, native caller). fasttrig in the config line = DAVPSP_FASTTRIG.\n");
			fprintf(detailLog, "# ovlsim (DAVPSP_OVLPROBE=1): overlap model per window: count = windows/s, ms = avg sceGeDrawSync wait (call to GE finished), pct = %% of that wait the model saves, delay = avg ms the CPU would wait for the GE to pass a page it writes, saved = avg ms saved per frame, waits = writes that had to wait, writes = pages first-written in the window, histogram of saved ms. Uses the GE read times of the serial run (GE thread not slowed by the CPU running alongside).\n");
			fprintf(detailLog, "# hang: with no frame for 2 s, /opt/davpsp/davpsp_hang.txt (last 64 syscalls with arguments and results, syscall counts over the last 2 s, GE lists, GE thread).\n");
			fprintf(detailLog, "# crash: a signal nobody handles (SIGSEGV/SIGBUS not handled by the fault handler, SIGILL, SIGABRT, SIGTRAP, SIGFPE) writes /opt/davpsp/davpsp_crash.txt: signal, address, thread, registers, frame-pointer backtrace with names, guest PC when in JIT code.\n");
			fprintf(detailLog, "# rtcspin (sceRtcGetCurrentTick): top 4 callers: count = calls/s, pct = %% of all calls, caller (return address), spin/s = calls that idled to the next event (DAVPSP_RTCSPIN, cap in us, default 20, 0 = off), gapcyc = avg PSP cycles from its previous call returning to this call (spin needs 4 in a row under 3000). '=' line: calls/s, pct = %% of calls that idled, idled_psp_ms/s = PSP time skipped per second. Guest code of the top callers and hot functions: /opt/davpsp/davpsp_guest.txt (written once, at 20 s).\n");
			fprintf(detailLog, "# hazard (DAVPSP_HAZARD=1): PSP memory the GE read since the last sceGeListEnQueue, re-hashed there. count = ranges checked/s, pct = %% of them the CPU changed after the GE read them, type, changed/s, vram/s = changed ranges in VRAM, kb/s checked, chkb/s changed. '=' line: checks/s, ms/s re-hashing (emulation thread), readms/s hashing at read time (GE thread), dropped/s = ranges not tracked (table full). list = linear span from where a run started to where it stopped.\n");
			fprintf(detailLog, "# gestat: count = draw flushes per second; texhash = texture hashes (same = data unchanged), bbox = Execute_Prim culling tests, soft = software-transform draws, decverts = vertices decoded by path.\n");
			fprintf(detailLog, "# fbbind: VulkanRenderManager::BindFramebufferAsRenderTarget calls per second; same = rebind of the framebuffer already being rendered (scans the step's commands), newstep = new render step; scanned = commands scanned by same-framebuffer rebinds. profth: profiler thread slots in use (max 16, the last one kept for the GE thread), threads that found no free slot (not profiled), then slot=thread name.\n");
			fprintf(detailLog, "# astr: audio time-stretch (AudioStretch=True): count = mix calls/s, ms = SoundTouch time per second on the audio thread, tempo avg/min (1.000 = full speed, lower = stretched), PSP frames in/s, device frames out/s, frames padded/s (gaps left after stretching).\n");
			fprintf(detailLog, "# lrnat/lrge: samples in libc on the emulation/GE thread by (libc function <- caller from the link register), %% of the thread's samples; the caller is exact for leaf functions such as memcpy.\n");
			fprintf(detailLog, "# swxf: software-transform draws per second by reason (first that holds): config = hardware transform off, through = through mode, rect = rectangles, points, lines = lines/line strip, flat = flat shading without provoking-vertex support; d = draws/s, v = vertices/s.\n");
			fprintf(detailLog, "# clutst: CLUT re-hashes per second, distinct palettes, palette formats (counts), average bytes hashed, CLUT texture binds per second and by format (counts). vfmt: vertex formats by vertices decoded (verts/s, calls/s, %% of decoded), GE vertex type, PSP vertex bytes, decoder path.\n");
			fprintf(detailLog, "# getsim: GE thread estimate. syncs/s and waits/s in the count columns; real = host time of the interval, cpu = time not processing display lists, ge = display list processing, wait = time the CPU would wait in sceGeDrawSync/ListSync if the GE ran on its own core, sim = max(cpu + wait, ge), speedup = real / sim, backlog = GE work still queued at the end. Upper estimate: other GE dependencies are not modeled.\n");
			fprintf(detailLog, "# gestat: skip = texture hashes skipped (already hashed this frame, not invalidated); verify/miss = skipped hashes checked with a real hash / of those, data had changed (count per second); clut = CLUT re-hashes, clutsame = identical to the previous CLUT.\n");
			fprintf(detailLog, "# hotge: native code where the GE thread spends its CPU time (DAVPSP_GE_THREAD=1 and DAVPSP_HOTPC=1), same columns as hotnat; anon = generated code with no module (vertex decoder JIT). '=' line: samples in the second, 1 per ms of GE thread CPU time.\n");
			fprintf(detailLog, "# hotnat: native code where the emulation thread spends its CPU time (only with DAVPSP_HOTPC=1): profiler category open at the sample, then for the davpsp binary @function start offset + function name (from the binary's own symbol table), for other modules @symbol offset from the module base + module:nearest exported symbol (a non-exported function shows as the export before it); libc memory/string functions as libc.so.6:name* = nearest start of the implementation libc chose for this CPU, within 0x800 bytes, or module + 64-byte block offset when there is none (bases on '# hotnat module' lines).\n");
			fprintf(detailLog, "# hotpc: guest code where the emulation thread spends its CPU time (only with DAVPSP_HOTPC=1). hitch: a host frame over %.0f ms and over twice the last interval's average host frame, with its largest profiler categories.\n", HITCH_MS);
			fprintf(detailLog, "# clutskp (DAVPSP_CLUTSKIP=1): count = LOADCLUT commands/s, pct = %% of them that loaded the same data and kept the draw batch (no flush). hwline (DAVPSP_HWLINES=1): hardware-transform line draws/s, vertices/s, device wideLines feature and max line width. gpupass '-' line: dsdiscard = render passes/s whose depth/stencil store is not needed (next pass on the framebuffer clears it), applied = set to don't-care (DAVPSP_DEPTHDISCARD=1).\n");
			fprintf(detailLog, "# bigdec: flushes/s whose vertex decode took over 5 ms; ms = the slowest one, vertms = its vertex part, decoded and drawn vertices, vertex type, prim. bigtex: ApplyTexture calls/s over 5 ms; ms = the slowest one, its texture size, GE format, max mip level.\n");
			fprintf(detailLog, "# dsync: count = list enqueues/s, ms = ms/s in sceGeDrawSync+sceGeListSync (mode 0); drawsync/listsync calls/s and ms/s; enq->sync = avg ms from the last enqueue to a waiting sync; sync->enq = avg ms from a sync returning to the next enqueue; lists = distinct list addresses; reuse/s = enqueues at the address of the list just synced.\n");
			fprintf(detailLog, "# stallsg (GE thread on): count = sceGeListUpdateStallAddr/s, wrap/s = new stall below the list's previous one, avgbytes = released segment size, hashed/s and rewrite/s = segments the CPU changed before the GE thread read them (DAVPSP_STALLASYNC=1 or 2). stallinl (GE thread on): count = list continuations after sceGeListUpdateStallAddr run on the emulation thread per second, ms = their ms/s, ms per run, inlbytes = avg released bytes of those, worker/s and wrkbytes = continuations sent to the GE thread (release over max bytes, or size unknown), max = inline limit in bytes (0 = DAVPSP_STALLINL=0). diag log own%%/oth%%: CPU of this process / of everything else, %% of one core.\n");
			fprintf(detailLog, "%7s %-6s %4s %9s %9s %6s  %s\n", "time_s", "kind", "rank", "count", "ms", "pct", "name");
		}
	}
	return detailLog;
}

static double LogTime() {
	return std::chrono::duration<double>(Clock::now() - diagStart).count();
}

// Hot PC sampler (DAVPSP_HOTPC=1): SIGPROF every 1 ms of emulation thread CPU time.
static constexpr uint32_t HOTPC_RING = 4096;
static constexpr int HOTNAT_TOP_N = 200;
static uintptr_t hotPcRing[HOTPC_RING];
static int16_t hotPcCatRing[HOTPC_RING];  // Profiler category open when the sample was taken.
static uintptr_t hotPcLrRing[HOTPC_RING];  // Link register at the sample: the caller, for leaf functions such as memcpy.
static std::atomic<uint32_t> hotPcWrite{ 0 };
static uint32_t hotPcRead;
static bool hotPcEnabled;
static bool hotPcTried;
// GE thread samples (DAVPSP_GE_THREAD=1): same sampler, own ring, every 1 ms of GE thread CPU time.
static constexpr int HOTGE_TOP_N = 100;
static uintptr_t hotGeRing[HOTPC_RING];
static int16_t hotGeCatRing[HOTPC_RING];
static uintptr_t hotGeLrRing[HOTPC_RING];
static std::atomic<uint32_t> hotGeWrite{ 0 };
static uint32_t hotGeRead;
static thread_local bool t_hotIsGe;

#ifdef DAVPSP_HOTPC_SUPPORTED
static timer_t hotPcTimer;
static std::mutex hotGeLock;
static bool geThreadLive;
static pthread_t geThreadHandle;
static pid_t geThreadTid;
static timer_t hotGeTimer;
static bool hotGeTimerOn;

static void HotPcSignal(int, siginfo_t *, void *ctx) {
	const ucontext_t *uc = (const ucontext_t *)ctx;
#if defined(__aarch64__)
	const uintptr_t pc = (uintptr_t)uc->uc_mcontext.pc;
	const uintptr_t lr = (uintptr_t)uc->uc_mcontext.regs[30];
#else
	const uintptr_t pc = (uintptr_t)uc->uc_mcontext.gregs[REG_RIP];
	const uintptr_t lr = 0;
#endif
	uintptr_t *ring = t_hotIsGe ? hotGeRing : hotPcRing;
	int16_t *catRing = t_hotIsGe ? hotGeCatRing : hotPcCatRing;
	uintptr_t *lrRing = t_hotIsGe ? hotGeLrRing : hotPcLrRing;
	std::atomic<uint32_t> &write = t_hotIsGe ? hotGeWrite : hotPcWrite;
	const uint32_t w = write.load(std::memory_order_relaxed);
	ring[w % HOTPC_RING] = pc;
	catRing[w % HOTPC_RING] = (int16_t)Profiler_GetCurrentCategory();
	lrRing[w % HOTPC_RING] = lr;
	write.store(w + 1, std::memory_order_release);
}

// A 1 ms CPU-time timer for a thread, delivering SIGPROF to that thread.
static bool CreateThreadTimer(pthread_t thread, pid_t tid, timer_t *timer) {
	clockid_t cid;
	if (pthread_getcpuclockid(thread, &cid) != 0)
		return false;
	struct sigevent sev{};
	sev.sigev_notify = SIGEV_THREAD_ID;
	sev.sigev_signo = SIGPROF;
	sev._sigev_un._tid = tid;
	if (timer_create(cid, &sev, timer) != 0)
		return false;
	struct itimerspec its{};
	its.it_value.tv_nsec = 1000000;
	its.it_interval.tv_nsec = 1000000;
	if (timer_settime(*timer, 0, &its, nullptr) != 0) {
		timer_delete(*timer);
		return false;
	}
	return true;
}

// hotGeLock held. Starts GE thread sampling once both the sampler and the GE thread are up.
static void StartGeTimerLocked() {
	if (!hotPcEnabled || !geThreadLive || hotGeTimerOn)
		return;
	hotGeRead = hotGeWrite.load(std::memory_order_acquire);
	hotGeTimerOn = CreateThreadTimer(geThreadHandle, geThreadTid, &hotGeTimer);
}
#endif

void OnGeThreadStart() {
	t_hotIsGe = true;
#ifdef USE_PROFILER
	Profiler_ClaimReservedSlot();
#endif
#ifdef DAVPSP_HOTPC_SUPPORTED
	std::lock_guard<std::mutex> guard(hotGeLock);
	geThreadLive = true;
	geThreadHandle = pthread_self();
	geThreadTid = (pid_t)syscall(SYS_gettid);
	StartGeTimerLocked();
#endif
}

void OnGeThreadEnd() {
#ifdef DAVPSP_HOTPC_SUPPORTED
	std::lock_guard<std::mutex> guard(hotGeLock);
	if (hotGeTimerOn)
		timer_delete(hotGeTimer);
	hotGeTimerOn = false;
	geThreadLive = false;
#endif
}

InvSource CurrentInvSource() {
	return invCurrent;
}

static void StartHotPc() {
	if (hotPcTried)
		return;
	hotPcTried = true;
	const char *env = getenv("DAVPSP_HOTPC");
	if (!env || strcmp(env, "1") != 0)
		return;
	const char *diagOff = getenv("DAVPSP_DIAGOFF");
	if (diagOff && strcmp(diagOff, "1") == 0)
		return;
#ifdef DAVPSP_HOTPC_SUPPORTED
	struct sigaction sa{};
	sa.sa_sigaction = &HotPcSignal;
	sa.sa_flags = SA_SIGINFO | SA_RESTART;
	sigemptyset(&sa.sa_mask);
	if (sigaction(SIGPROF, &sa, nullptr) != 0)
		return;
	if (!CreateThreadTimer(pthread_self(), (pid_t)syscall(SYS_gettid), &hotPcTimer))
		return;
	hotPcRead = hotPcWrite.load(std::memory_order_acquire);
	hotPcEnabled = true;
	std::lock_guard<std::mutex> guard(hotGeLock);
	StartGeTimerLocked();
#endif
}

#ifdef DAVPSP_HOTPC_SUPPORTED
// Function symbols of the davpsp binary, read from its own .symtab (diagnostics builds are not stripped).
struct NatSym {
	uintptr_t start;
	uintptr_t size;
	uint32_t name;
};
static std::vector<NatSym> natSyms;
static std::vector<char> natStr;
static bool natSymsTried;
static bool natSymsDyn;
static uintptr_t natExeBase;
static std::unordered_map<size_t, std::string> natDemangled;

static void LoadNatSyms() {
	if (natSymsTried)
		return;
	natSymsTried = true;
	Dl_info self{};
	if (dladdr((const void *)&LoadNatSyms, &self) == 0)
		return;
	natExeBase = (uintptr_t)self.dli_fbase;
	FILE *f = fopen("/proc/self/exe", "rb");
	if (!f)
		return;
	Elf64_Ehdr eh;
	if (fread(&eh, sizeof(eh), 1, f) != 1 || memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0 || eh.e_ident[EI_CLASS] != ELFCLASS64 ||
		eh.e_shentsize != sizeof(Elf64_Shdr) || eh.e_shnum == 0) {
		fclose(f);
		return;
	}
	natSymsDyn = eh.e_type == ET_DYN;
	std::vector<Elf64_Shdr> sh(eh.e_shnum);
	if (fseek(f, (long)eh.e_shoff, SEEK_SET) != 0 || fread(sh.data(), sizeof(Elf64_Shdr), sh.size(), f) != sh.size()) {
		fclose(f);
		return;
	}
	for (const Elf64_Shdr &s : sh) {
		if (s.sh_type != SHT_SYMTAB || s.sh_link >= sh.size() || s.sh_entsize != sizeof(Elf64_Sym))
			continue;
		const Elf64_Shdr &strSh = sh[s.sh_link];
		std::vector<Elf64_Sym> syms(s.sh_size / sizeof(Elf64_Sym));
		natStr.resize(strSh.sh_size + 1);
		if (fseek(f, (long)s.sh_offset, SEEK_SET) != 0 || fread(syms.data(), sizeof(Elf64_Sym), syms.size(), f) != syms.size() ||
			fseek(f, (long)strSh.sh_offset, SEEK_SET) != 0 || fread(natStr.data(), 1, strSh.sh_size, f) != strSh.sh_size) {
			natStr.clear();
			break;
		}
		natStr[strSh.sh_size] = 0;
		for (const Elf64_Sym &sym : syms) {
			if (ELF64_ST_TYPE(sym.st_info) == STT_FUNC && sym.st_value != 0 && sym.st_shndx != SHN_UNDEF && sym.st_name < strSh.sh_size)
				natSyms.push_back({ (uintptr_t)sym.st_value, (uintptr_t)sym.st_size, sym.st_name });
		}
		break;
	}
	fclose(f);
	std::sort(natSyms.begin(), natSyms.end(), [](const NatSym &a, const NatSym &b) { return a.start < b.start; });
}

// libc IFUNC implementations (memcpy, memset, strlen, ...) are local symbols in a stripped libc, so dladdr has no
// name for them. dlsym on the IFUNC name returns the implementation chosen for this CPU. A libc sample with no
// dladdr name gets the nearest implementation start at or below it, within IFUNC_REACH bytes, shown with "*".
struct IfuncImpl {
	uintptr_t start;
	std::string name;
};
static std::vector<IfuncImpl> ifuncImpls;
static uintptr_t ifuncLibcBase;
static bool ifuncLoaded;
static const uintptr_t IFUNC_REACH = 0x800;

static void LoadIfuncImpls() {
	if (ifuncLoaded)
		return;
	ifuncLoaded = true;
	void *h = dlopen("libc.so.6", RTLD_NOW | RTLD_NOLOAD);
	if (!h)
		return;
	static const char *const names[] = {
		"memcpy", "memmove", "memset", "memchr", "memrchr", "memcmp", "rawmemchr", "strlen", "strnlen",
		"strchr", "strchrnul", "strrchr", "strcpy", "stpcpy", "strcmp", "strncmp",
	};
	for (const char *n : names) {
		void *p = dlsym(h, n);
		Dl_info info{};
		if (!p || dladdr(p, &info) == 0 || !info.dli_fbase)
			continue;
		ifuncLibcBase = (uintptr_t)info.dli_fbase;
		bool merged = false;
		for (IfuncImpl &impl : ifuncImpls) {
			if (impl.start == (uintptr_t)p) {
				impl.name += "/";
				impl.name += n;
				merged = true;
				break;
			}
		}
		if (!merged)
			ifuncImpls.push_back({(uintptr_t)p, n});
	}
	dlclose(h);
	std::sort(ifuncImpls.begin(), ifuncImpls.end(), [](const IfuncImpl &a, const IfuncImpl &b) { return a.start < b.start; });
}

// Samples in other modules (libc and other libraries): the nearest exported symbol at or below the address, as
// "module:symbol", start = symbol offset from the module base. A non-exported function shows as the export before it.
// libc IFUNC implementations show as "libc.so.6:memcpy*" (see LoadIfuncImpls).
static bool DynSymName(const Dl_info &info, uintptr_t pc, std::string *name, uintptr_t *start) {
	if (!info.dli_fname)
		return false;
	const char *slash = strrchr(info.dli_fname, '/');
	const std::string module = slash ? slash + 1 : info.dli_fname;
	if (info.dli_sname && info.dli_saddr) {
		*name = module + ":" + info.dli_sname;
		*start = (uintptr_t)info.dli_saddr - (uintptr_t)info.dli_fbase;
		return true;
	}
	LoadIfuncImpls();
	if (ifuncImpls.empty() || (uintptr_t)info.dli_fbase != ifuncLibcBase)
		return false;
	auto it = std::upper_bound(ifuncImpls.begin(), ifuncImpls.end(), pc, [](uintptr_t v, const IfuncImpl &impl) { return v < impl.start; });
	if (it == ifuncImpls.begin())
		return false;
	--it;
	if (pc - it->start >= IFUNC_REACH)
		return false;
	*name = module + ":" + it->name + "*";
	*start = it->start - ifuncLibcBase;
	return true;
}

// Function containing a host address in the davpsp binary. Returns nullptr when not found.
static const char *NatSymLookup(uintptr_t pc, uintptr_t *start) {
	LoadNatSyms();
	if (natSyms.empty() || pc < natExeBase)
		return nullptr;
	const uintptr_t addr = natSymsDyn ? pc - natExeBase : pc;
	auto it = std::upper_bound(natSyms.begin(), natSyms.end(), addr, [](uintptr_t a, const NatSym &s) { return a < s.start; });
	if (it == natSyms.begin())
		return nullptr;
	--it;
	if (it->size != 0 && addr >= it->start + it->size)
		return nullptr;
	*start = it->start;
	const size_t index = it - natSyms.begin();
	auto cached = natDemangled.find(index);
	if (cached != natDemangled.end())
		return cached->second.c_str();
	const char *mangled = natStr.data() + it->name;
	int status = 0;
	char *demangled = abi::__cxa_demangle(mangled, nullptr, nullptr, &status);
	std::string name = (status == 0 && demangled) ? demangled : mangled;
	free(demangled);
	return natDemangled.emplace(index, std::move(name)).first->second.c_str();
}
#endif

// Name of a native address: davpsp function, module:symbol, or module+64-byte block offset (anon = no module, generated code).
// Names are cached by address; *isLibc is set when the address is in libc.
static std::string NativeName(uintptr_t addr, bool *isLibc) {
	struct Entry {
		std::string name;
		bool libc;
	};
	static std::unordered_map<uintptr_t, Entry> cache;
	auto it = cache.find(addr);
	if (it != cache.end()) {
		*isLibc = it->second.libc;
		return it->second.name;
	}
	Entry e{ "anon", false };
	Dl_info info{};
	if (dladdr((const void *)addr, &info) != 0 && info.dli_fname) {
		const char *slash = strrchr(info.dli_fname, '/');
		const char *module = slash ? slash + 1 : info.dli_fname;
		e.libc = strncmp(module, "libc.so", 7) == 0;
		uintptr_t symStart = 0;
		LoadNatSyms();
		const char *symName = (uintptr_t)info.dli_fbase == natExeBase ? NatSymLookup(addr, &symStart) : nullptr;
		std::string dynName;
		char buf[64];
		if (symName) {
			e.name = symName;
		} else if (DynSymName(info, addr, &dynName, &symStart)) {
			e.name = dynName;
		} else {
			snprintf(buf, sizeof(buf), "+0x%06lx", (unsigned long)((addr - (uintptr_t)info.dli_fbase) & ~(uintptr_t)0x3F));
			e.name = std::string(module) + buf;
		}
	} else {
		char buf[64];
		snprintf(buf, sizeof(buf), "anon+0x%lx", (unsigned long)(addr & ~(uintptr_t)0x3F));
		e.name = buf;
	}
	*isLibc = e.libc;
	cache[addr] = e;
	return e.name;
}

// Samples in libc, grouped by (libc function, caller from the link register), top LIBC_CALLERS_N, % of all the thread's samples.
// The caller is exact for leaf functions (memcpy, memset, strlen ...); for others it is the last call they made.
static constexpr int LIBC_CALLERS_N = 20;
static void WriteLibcCallers(FILE *f, double t, const char *kind, const uintptr_t *ring, const uintptr_t *lrRing, uint32_t from, uint32_t to) {
	if (to == from)
		return;
	std::map<std::pair<uintptr_t, uintptr_t>, unsigned int> byPair;
	for (uint32_t i = from; i != to; i++)
		byPair[{ ring[i % HOTPC_RING], lrRing[i % HOTPC_RING] }]++;
	std::map<std::pair<std::string, std::string>, unsigned int> byName;
	for (const auto &it : byPair) {
		bool libc = false;
		std::string callee = NativeName(it.first.first, &libc);
		if (!libc)
			continue;
		bool callerLibc = false;
		std::string caller = it.first.second ? NativeName(it.first.second, &callerLibc) : std::string("?");
		byName[{ callee, caller }] += it.second;
	}
	std::vector<std::pair<std::pair<std::string, std::string>, unsigned int>> sorted(byName.begin(), byName.end());
	std::sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
	const unsigned int samples = to - from;
	for (int i = 0; i < (int)sorted.size() && i < LIBC_CALLERS_N; i++) {
		fprintf(f, "%7.1f %-6s %4d %9u %9s %6.1f  %s <- %s\n", t, kind, i + 1, sorted[i].second, "-",
			sorted[i].second * 100.0 / samples, sorted[i].first.first.c_str(), sorted[i].first.second.c_str());
	}
}

static void DumpGuest(const std::vector<std::pair<uint32_t, unsigned int>> &hot);
static void WriteJit(FILE *f, double t, double s);

// Groups the samples of the last interval by guest function and writes the top ones.
static void WriteHotPc(FILE *f, double t) {
	if (!hotPcEnabled)
		return;
	const uint32_t w = hotPcWrite.load(std::memory_order_acquire);
	if (w - hotPcRead > HOTPC_RING)
		hotPcRead = w - HOTPC_RING;
	std::map<std::pair<uintptr_t, int>, unsigned int> byHost;
	for (uint32_t i = hotPcRead; i != w; i++)
		byHost[{ hotPcRing[i % HOTPC_RING], hotPcCatRing[i % HOTPC_RING] }]++;
	const uint32_t libcFrom = hotPcRead;
	hotPcRead = w;

	unsigned int samples = 0, native = 0, jitOther = 0;
	std::unordered_map<uint32_t, unsigned int> byGuest;
	// Native samples: (profiler category, module, 64-byte block offset from the module's load address, resolved).
	// Samples in the davpsp binary are grouped by function (resolved = true, offset = function start, name in the string).
	std::map<std::tuple<int, std::string, uintptr_t, bool>, unsigned int> byNative;
	static std::map<std::string, uintptr_t> modulesSeen;
	JitBlockCache *blocks = MIPSComp::jit ? MIPSComp::jit->GetBlockCache() : nullptr;
	struct BlockRange {
		uintptr_t start, end;
		u32 addr;
	};
	std::vector<BlockRange> blockRanges;
	bool blockRangesBuilt = false;
	for (const auto &it : byHost) {
		samples += it.second;
		const u8 *ptr = (const u8 *)it.first.first;
		if (!MIPSComp::jit || !blocks || !MIPSComp::jit->CodeInRange(ptr)) {
			native += it.second;
			Dl_info info{};
			std::string module = "?";
			uintptr_t offset = it.first.first;
			if (dladdr((const void *)it.first.first, &info) != 0 && info.dli_fname) {
				const char *slash = strrchr(info.dli_fname, '/');
				module = slash ? slash + 1 : info.dli_fname;
				offset = it.first.first - (uintptr_t)info.dli_fbase;
				if (modulesSeen.find(module) == modulesSeen.end()) {
					modulesSeen[module] = (uintptr_t)info.dli_fbase;
					fprintf(f, "# hotnat module %s base=0x%lx path=%s\n", module.c_str(), (unsigned long)(uintptr_t)info.dli_fbase, info.dli_fname);
				}
			}
			uintptr_t symStart = 0;
			LoadNatSyms();
			const char *symName = (info.dli_fname && (uintptr_t)info.dli_fbase == natExeBase) ? NatSymLookup(it.first.first, &symStart) : nullptr;
			std::string dynName;
			if (symName)
				byNative[std::make_tuple(it.first.second, std::string(symName), symStart, true)] += it.second;
			else if (DynSymName(info, it.first.first, &dynName, &symStart))
				byNative[std::make_tuple(it.first.second, dynName, symStart, true)] += it.second;
			else
				byNative[std::make_tuple(it.first.second, module, offset & ~(uintptr_t)0x3F, false)] += it.second;
			continue;
		}
		// Guest address lookups are cached across intervals, cleared when the JIT cache is cleared (blocks recompiled).
		static std::unordered_map<uintptr_t, u32> guestCache;
		static unsigned int guestCacheGen = 0;
		if (guestCacheGen != jitClearGen) {
			guestCache.clear();
			guestCacheGen = jitClearGen;
		}
		u32 addr;
		auto cached = guestCache.find(it.first.first);
		if (cached != guestCache.end()) {
			addr = cached->second;
		} else {
			// One sorted table of the live blocks' code ranges per interval, binary-searched per sample.
			// GetAddressFromBlockPtr scans every block per lookup (24% of MC3's emulation thread samples).
			if (!blockRangesBuilt) {
				blockRangesBuilt = true;
				const int n = blocks->GetNumBlocks();
				blockRanges.reserve(n);
				for (int i = 0; i < n; i++) {
					const JitBlock *b = blocks->GetBlock(i);
					if (b->invalid || !b->checkedEntry || !b->normalEntry)
						continue;
					blockRanges.push_back({ (uintptr_t)b->checkedEntry, (uintptr_t)(b->normalEntry + b->codeSize), b->originalAddress });
				}
				std::sort(blockRanges.begin(), blockRanges.end(), [](const BlockRange &a, const BlockRange &b) { return a.start < b.start; });
			}
			const uintptr_t v = it.first.first;
			auto br = std::upper_bound(blockRanges.begin(), blockRanges.end(), v, [](uintptr_t x, const BlockRange &r) { return x < r.start; });
			addr = 0;
			for (int back = 0; back < 8 && br != blockRanges.begin(); back++) {
				--br;
				if (v < br->end) {
					addr = br->addr;
					break;
				}
			}
			guestCache[it.first.first] = addr;
		}
		if (addr == 0 || addr == (u32)-1) {
			jitOther += it.second;
			continue;
		}
		u32 key = addr;
		if (g_symbolMap) {
			const u32 start = g_symbolMap->GetFunctionStart(addr);
			if (start != (u32)-1)
				key = start;
		}
		byGuest[key] += it.second;
	}
	if (samples == 0)
		return;
	std::vector<std::pair<uint32_t, unsigned int>> sorted(byGuest.begin(), byGuest.end());
	std::sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
	for (int i = 0; i < (int)sorted.size() && i < DETAIL_TOP_N; i++) {
		std::string name = g_symbolMap ? g_symbolMap->GetLabelString(sorted[i].first) : std::string();
		fprintf(f, "%7.1f %-6s %4d %9u %9s %6.1f  %08x %s\n", t, "hotpc", i + 1, sorted[i].second, "-",
			sorted[i].second * 100.0 / samples, sorted[i].first, name.c_str());
	}
	static bool guestDumped = false;
	if (!guestDumped && t >= 20.0) {
		guestDumped = true;
		DumpGuest(sorted);
	}
	fprintf(f, "%7.1f %-6s %4s %9u %9s %6.1f  %s\n", t, "hotpc", "-", jitOther, "-", jitOther * 100.0 / samples, "jit dispatcher/stubs");
	fprintf(f, "%7.1f %-6s %4s %9u %9s %6.1f  %s\n", t, "hotpc", "-", native, "-", native * 100.0 / samples, "native (HLE, GPU, other C++)");

	std::vector<std::pair<std::tuple<int, std::string, uintptr_t, bool>, unsigned int>> nat(byNative.begin(), byNative.end());
	std::sort(nat.begin(), nat.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
	unsigned int shown = 0;
	for (int i = 0; i < (int)nat.size() && i < HOTNAT_TOP_N; i++) {
		const int cat = std::get<0>(nat[i].first);
		const char *catName = cat >= 0 ? Profiler_GetCategoryName(cat) : "none";
		if (std::get<3>(nat[i].first))
			fprintf(f, "%7.1f %-6s %4d %9u %9s %6.1f  %-14s @0x%06lx %s\n", t, "hotnat", i + 1, nat[i].second, "-",
				nat[i].second * 100.0 / samples, catName ? catName : "?", (unsigned long)std::get<2>(nat[i].first), std::get<1>(nat[i].first).c_str());
		else
			fprintf(f, "%7.1f %-6s %4d %9u %9s %6.1f  %-14s %s+0x%06lx\n", t, "hotnat", i + 1, nat[i].second, "-",
				nat[i].second * 100.0 / samples, catName ? catName : "?", std::get<1>(nat[i].first).c_str(), (unsigned long)std::get<2>(nat[i].first));
		shown += nat[i].second;
	}
	if (native > shown)
		fprintf(f, "%7.1f %-6s %4s %9u %9s %6.1f  %-14s %s\n", t, "hotnat", "-", native - shown, "-", (native - shown) * 100.0 / samples, "-", "rest");
	WriteLibcCallers(f, t, "lrnat", hotPcRing, hotPcLrRing, libcFrom, w);
}

// GE thread samples of the last interval, grouped by (profiler category, function or module block), top HOTGE_TOP_N.
static void WriteHotGe(FILE *f, double t) {
#ifdef DAVPSP_HOTPC_SUPPORTED
	if (!hotPcEnabled)
		return;
	const uint32_t w = hotGeWrite.load(std::memory_order_acquire);
	if (w - hotGeRead > HOTPC_RING)
		hotGeRead = w - HOTPC_RING;
	std::map<std::pair<uintptr_t, int>, unsigned int> byHost;
	for (uint32_t i = hotGeRead; i != w; i++)
		byHost[{ hotGeRing[i % HOTPC_RING], hotGeCatRing[i % HOTPC_RING] }]++;
	const uint32_t libcFrom = hotGeRead;
	hotGeRead = w;
	if (byHost.empty())
		return;
	unsigned int samples = 0;
	std::map<std::tuple<int, std::string, uintptr_t, bool>, unsigned int> byFunc;
	LoadNatSyms();
	for (const auto &it : byHost) {
		samples += it.second;
		Dl_info info{};
		uintptr_t symStart = 0;
		const char *symName = nullptr;
		std::string module = "anon";  // no module: generated code (vertex decoder JIT)
		uintptr_t offset = it.first.first & ~(uintptr_t)0x3F;
		if (dladdr((const void *)it.first.first, &info) != 0 && info.dli_fname) {
			if ((uintptr_t)info.dli_fbase == natExeBase)
				symName = NatSymLookup(it.first.first, &symStart);
			const char *slash = strrchr(info.dli_fname, '/');
			module = slash ? slash + 1 : info.dli_fname;
			offset = (it.first.first - (uintptr_t)info.dli_fbase) & ~(uintptr_t)0x3F;
		}
		std::string dynName;
		if (symName)
			byFunc[std::make_tuple(it.first.second, std::string(symName), symStart, true)] += it.second;
		else if (DynSymName(info, it.first.first, &dynName, &symStart))
			byFunc[std::make_tuple(it.first.second, dynName, symStart, true)] += it.second;
		else
			byFunc[std::make_tuple(it.first.second, module, offset, false)] += it.second;
	}
	std::vector<std::pair<std::tuple<int, std::string, uintptr_t, bool>, unsigned int>> sorted(byFunc.begin(), byFunc.end());
	std::sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
	unsigned int shown = 0;
	for (int i = 0; i < (int)sorted.size() && i < HOTGE_TOP_N; i++) {
		const int cat = std::get<0>(sorted[i].first);
		const char *catName = cat >= 0 ? Profiler_GetCategoryName(cat) : "none";
		if (std::get<3>(sorted[i].first))
			fprintf(f, "%7.1f %-6s %4d %9u %9s %6.1f  %-14s @0x%06lx %s\n", t, "hotge", i + 1, sorted[i].second, "-",
				sorted[i].second * 100.0 / samples, catName ? catName : "?", (unsigned long)std::get<2>(sorted[i].first), std::get<1>(sorted[i].first).c_str());
		else
			fprintf(f, "%7.1f %-6s %4d %9u %9s %6.1f  %-14s %s+0x%06lx\n", t, "hotge", i + 1, sorted[i].second, "-",
				sorted[i].second * 100.0 / samples, catName ? catName : "?", std::get<1>(sorted[i].first).c_str(), (unsigned long)std::get<2>(sorted[i].first));
		shown += sorted[i].second;
	}
	fprintf(f, "%7.1f %-6s %4s %9u %9s %6.1f  %-14s %s\n", t, "hotge", "-", samples - shown, "-", (samples - shown) * 100.0 / samples, "-", "rest");
	fprintf(f, "%7.1f %-6s %4s %9u %9s %6.1f  %-14s %s\n", t, "hotge", "=", samples, "-", 100.0, "-", "total samples (1 per ms of GE thread CPU time)");
	WriteLibcCallers(f, t, "lrge", hotGeRing, hotGeLrRing, libcFrom, w);
#endif
}

// ---- GE diagnostics ----
int geCurrentCmd = -1;
static unsigned int flushByCmd[257];  // [256] = flush outside the GE command loop
static constexpr int FLUSHSITE_SLOTS = 128;
struct FlushSite {
	uintptr_t addr;
	unsigned int count;
};
static FlushSite flushSites[FLUSHSITE_SLOTS];  // callers of flushes outside the GE command loop
static unsigned int primTypes[8];
static unsigned int softDraws, softLines, softLight;
static unsigned int swxfDraws[SWXF_COUNT];
static unsigned long long swxfVerts[SWXF_COUNT];
static unsigned int texHashCalls, texHashSame;
static unsigned int texHashSkips, texHashVerifies, texHashMisses;
static unsigned int clutUpdates, clutSame;
static std::unordered_map<uint32_t, unsigned int> clutDistinct;
static unsigned int clutPalFormats[4];
static unsigned long long clutBytes;
static unsigned int clutTexBinds[4];  // CLUT4, CLUT8, CLUT16, CLUT32
static unsigned int clutLoads, clutLoadSkips;
static unsigned int hwLineDraws;
static unsigned long long hwLineVerts;
static int lineCapsWide = -1;
static float lineCapsMax;
struct BigDec {
	double ms, vertMs;
	int decodedVerts, drawVerts;
	uint32_t vtype;
	int prim;
};
static unsigned int bigDecCount;
static BigDec bigDecWorst{};
struct BigTex {
	double ms;
	int w, h, format, maxLevel;
};
static unsigned int bigTexCount;
static BigTex bigTexWorst{};
// dsync (emulation thread): list enqueues and syncs.
static unsigned int dsEnqueues, dsDrawSyncs, dsListSyncs, dsReuse, dsEnqToSyncN, dsSyncToEnqN;
static double dsDrawSyncMs, dsListSyncMs, dsEnqToSyncMs, dsSyncToEnqMs;
static std::unordered_map<uint32_t, unsigned int> dsDistinct;
static double dsLastEnqueue, dsLastSyncEnd, dsSyncStart;
static uint32_t dsLastEnqAddr, dsLastSyncedAddr;
static bool dsHaveEnqueue, dsHaveSyncEnd, dsSyncIsDraw, dsSyncWait;
struct VtxFmtTally {
	unsigned long long verts;
	unsigned int calls;
	int path;
	int size;
};
static std::unordered_map<uint32_t, VtxFmtTally> vtxFmts;

// GE thread estimate (seconds, host time).
static double geSimStart = -1.0, geSimWorkStart, geSimGeAccum, geSimWaitAccum, geSimGeFree;
static int geSimDepth;
static double geSimLastWall, geSimIntGe, geSimIntWait;
static unsigned int geSimIntSyncs, geSimIntWaits;
static unsigned long long texHashBytes;
struct TexHashKeyTally {
	unsigned int calls;
	unsigned long long bytes;
};
static std::unordered_map<uint32_t, TexHashKeyTally> texHashByKey;
static unsigned int bboxTests, bboxCulled;
static unsigned long long decodeVerts[3];

void OnDrawFlush(void *caller) {
	const bool outside = !(geCurrentCmd >= 0 && geCurrentCmd < 256);
	flushByCmd[outside ? 256 : geCurrentCmd]++;
	if (outside) {
		// Fixed open-addressing table, no allocation; counts may be slightly off if both threads flush at once.
		const uintptr_t a = (uintptr_t)caller;
		uint32_t slot = (uint32_t)((a >> 2) * 2654435761u) % FLUSHSITE_SLOTS;
		for (int probe = 0; probe < FLUSHSITE_SLOTS; probe++) {
			FlushSite &s = flushSites[slot];
			if (s.addr == a || !s.addr) {
				s.addr = a;
				s.count++;
				break;
			}
			slot = (slot + 1) % FLUSHSITE_SLOTS;
		}
	}
}

void OnSoftDraw(int prim, bool lighting) {
	softDraws++;
	if (prim == GE_PRIM_LINES || prim == GE_PRIM_LINE_STRIP)
		softLines++;
	if (lighting)
		softLight++;
}

void OnSoftXform(int reason, int verts) {
	if (reason < 0 || reason >= SWXF_COUNT)
		return;
	swxfDraws[reason]++;
	swxfVerts[reason] += verts > 0 ? verts : 0;
}

void OnPrimType(int prim) {
	if (prim >= 0 && prim < 8)
		primTypes[prim]++;
}

void OnTexHash(int format, int w, int h, uint32_t sizeBytes) {
	texHashCalls++;
	texHashBytes += sizeBytes;
	TexHashKeyTally &k = texHashByKey[((uint32_t)format << 24) | ((uint32_t)(w & 0xFFF) << 12) | (uint32_t)(h & 0xFFF)];
	k.calls++;
	k.bytes += sizeBytes;
}

void OnTexHashSame() {
	texHashSame++;
}

void OnTexHashSkip() {
	texHashSkips++;
}

void OnTexHashVerify(bool changed) {
	texHashVerifies++;
	if (changed)
		texHashMisses++;
}

void OnClutUpdate(bool same, uint32_t hash, int palFormat, uint32_t bytes) {
	clutUpdates++;
	if (same)
		clutSame++;
	clutDistinct[hash]++;
	if (palFormat >= 0 && palFormat < 4)
		clutPalFormats[palFormat]++;
	clutBytes += bytes;
}

void OnClutLoad(bool skipped) {
	clutLoads++;
	if (skipped)
		clutLoadSkips++;
}

void OnHwLineDraw(int verts) {
	hwLineDraws++;
	hwLineVerts += verts > 0 ? verts : 0;
}

void SetLineCaps(bool wideLines, float maxWidth) {
	lineCapsWide = wideLines ? 1 : 0;
	lineCapsMax = maxWidth;
}

void OnBigDecode(double ms, double vertMs, int decodedVerts, int drawVerts, uint32_t vtype, int prim) {
	bigDecCount++;
	if (ms > bigDecWorst.ms)
		bigDecWorst = { ms, vertMs, decodedVerts, drawVerts, vtype, prim };
}

void OnBigTex(double ms, int w, int h, int format, int maxLevel) {
	bigTexCount++;
	if (ms > bigTexWorst.ms)
		bigTexWorst = { ms, w, h, format, maxLevel };
}

void OnGeEnqueue(uint32_t listAddr) {
	const double now = time_now_d();
	dsEnqueues++;
	dsDistinct[listAddr]++;
	if (dsHaveSyncEnd) {
		// First enqueue after a sync returned: time the CPU spent building before it.
		dsSyncToEnqMs += (now - dsLastSyncEnd) * 1000.0;
		dsSyncToEnqN++;
		if (listAddr == dsLastSyncedAddr)
			dsReuse++;
		dsHaveSyncEnd = false;
	}
	dsLastEnqueue = now;
	dsLastEnqAddr = listAddr;
	dsHaveEnqueue = true;
}

void OnGeSyncBegin(bool drawSync, bool wait) {
	dsSyncStart = time_now_d();
	dsSyncIsDraw = drawSync;
	dsSyncWait = wait;
	if (wait && dsHaveEnqueue) {
		dsEnqToSyncMs += (dsSyncStart - dsLastEnqueue) * 1000.0;
		dsEnqToSyncN++;
	}
}

void OnGeSyncEnd() {
	const double now = time_now_d();
	if (!dsSyncWait)
		return;
	const double ms = (now - dsSyncStart) * 1000.0;
	if (dsSyncIsDraw) {
		dsDrawSyncs++;
		dsDrawSyncMs += ms;
	} else {
		dsListSyncs++;
		dsListSyncMs += ms;
	}
	dsLastSyncEnd = now;
	dsLastSyncedAddr = dsLastEnqAddr;
	dsHaveSyncEnd = true;
}

void OnClutTexture(int texFormat) {
	if (texFormat >= 4 && texFormat <= 7)
		clutTexBinds[texFormat - 4]++;
}

// TEMPORARY diagnostics (drawst lines): hardware-transform draws per render target (GE thread), written per second.
struct DrawStateTally {
	uint64_t draws = 0, verts = 0, alphaTest = 0, colorTest = 0, discardToZero = 0, blend = 0, depthTest = 0, depthWrite = 0, stencil = 0;
};
static std::mutex drawStateLock;
static std::map<uint32_t, DrawStateTally> drawStates;

void OnDrawState(uint32_t fbAddr, bool alphaTest, bool colorTest, bool discardToZero, bool blend, bool depthTest, bool depthWrite, bool stencil, int vertexCount) {
	std::lock_guard<std::mutex> guard(drawStateLock);
	DrawStateTally &d = drawStates[fbAddr & 0x0FFFFFFF];
	d.draws++;
	d.verts += vertexCount > 0 ? vertexCount : 0;
	d.alphaTest += alphaTest;
	d.colorTest += colorTest;
	d.discardToZero += discardToZero;
	d.blend += blend;
	d.depthTest += depthTest;
	d.depthWrite += depthWrite;
	d.stencil += stencil;
}

static void WriteDrawStates(FILE *f, double t, double s) {
	std::vector<std::pair<uint32_t, DrawStateTally>> v;
	{
		std::lock_guard<std::mutex> guard(drawStateLock);
		v.assign(drawStates.begin(), drawStates.end());
		drawStates.clear();
	}
	std::sort(v.begin(), v.end(), [](const auto &a, const auto &b) { return a.second.draws > b.second.draws; });
	for (size_t i = 0; i < v.size() && i < 6; i++) {
		const DrawStateTally &d = v[i].second;
		fprintf(f, "%7.1f %-6s %4d %9.0f %9s %6s  fb=%08x verts/s=%.0f alpha/s=%.0f color/s=%.0f d2z/s=%.0f blend/s=%.0f zt/s=%.0f zw/s=%.0f sten/s=%.0f\n",
			t, "drawst", (int)i + 1, d.draws / s, "-", "-", v[i].first, d.verts / s, d.alphaTest / s, d.colorTest / s, d.discardToZero / s,
			d.blend / s, d.depthTest / s, d.depthWrite / s, d.stencil / s);
	}
}

// TEMPORARY diagnostics (hitch columns): textures built since the last host frame (GE thread or emulation thread).
static std::atomic<uint32_t> texBuildCount{ 0 };
static std::atomic<uint64_t> texBuildPixels{ 0 };
static std::atomic<uint64_t> texBuildNs{ 0 };
static std::atomic<uint64_t> texBuildMaxNs{ 0 };
static std::atomic<uint32_t> texBuildFormats{ 0 };  // bit per GE texture format

void OnTexBuild(int texFormat, int w, int h, double ms) {
	const uint64_t ns = (uint64_t)(ms * 1000000.0);
	texBuildCount.fetch_add(1, std::memory_order_relaxed);
	texBuildPixels.fetch_add((uint64_t)w * h, std::memory_order_relaxed);
	texBuildNs.fetch_add(ns, std::memory_order_relaxed);
	uint64_t prev = texBuildMaxNs.load(std::memory_order_relaxed);
	while (ns > prev && !texBuildMaxNs.compare_exchange_weak(prev, ns, std::memory_order_relaxed)) {
	}
	if (texFormat >= 0 && texFormat < 32)
		texBuildFormats.fetch_or(1u << texFormat, std::memory_order_relaxed);
}

// "CPU" clock of the model: host time minus GE processing time, plus the waits the model added.
static inline double GeSimCpuNow(double now) {
	return now - geSimStart - geSimGeAccum + geSimWaitAccum;
}

void GeSimWorkBegin() {
	if (geSimDepth++ != 0)
		return;
	const double now = time_now_d();
	if (geSimStart < 0.0) {
		geSimStart = now;
		geSimLastWall = now;
	}
	geSimWorkStart = now;
}

void GeSimWorkEnd() {
	if (--geSimDepth != 0)
		return;
	const double now = time_now_d();
	const double d = now - geSimWorkStart;
	// The list is handed to the model GE at the CPU time it was submitted; the GE runs lists in order.
	const double submit = GeSimCpuNow(geSimWorkStart);
	geSimGeFree = std::max(geSimGeFree, submit) + d;
	geSimGeAccum += d;
	geSimIntGe += d;
}

void GeSimSync(bool wait) {
	if (geSimStart < 0.0 || geSimDepth != 0)
		return;
	geSimIntSyncs++;
	if (!wait)
		return;
	const double cpu = GeSimCpuNow(time_now_d());
	if (geSimGeFree > cpu) {
		const double w = geSimGeFree - cpu;
		geSimWaitAccum += w;
		geSimIntWait += w;
		geSimIntWaits++;
	}
}

void OnBBoxTest(bool passed) {
	bboxTests++;
	if (!passed)
		bboxCulled++;
}

void OnDecodeVerts(int path, int count, uint32_t vtype, int size) {
	if (path >= 0 && path < 3)
		decodeVerts[path] += count;
	VtxFmtTally &v = vtxFmts[vtype];
	v.verts += count;
	v.calls++;
	v.path = path;
	v.size = size;
}

// ---- DAVPSP_HAZARD ----
const bool hazardOn = [] { const char *e = getenv("DAVPSP_HAZARD"); return e && atoi(e) != 0; }();
struct HazardRec {
	uint64_t hash;
	uint8_t type;
};
struct HazardTally {
	unsigned int checked, changed, changedVram;
	unsigned long long bytes, changedBytes;
};
static constexpr size_t HZ_MAX_RANGES = 16384;
static constexpr uint32_t HZ_MAX_BYTES = 1024 * 1024;
static std::mutex hzLock;  // reads come from the GE thread, the check from the emulation thread
static std::unordered_map<uint64_t, HazardRec> hzReads;  // key = addr << 32 | size, hash of the last read
static HazardTally hzTally[HZ_COUNT];
static unsigned int hzChecks, hzDropped;
static double hzReadMs, hzCheckMs;

// ---- DAVPSP_OVLPROBE ----
// Page index: PSP RAM 0x08000000-0x09FFFFFF (8192 pages), then VRAM 0x04000000-0x041FFFFF (512 pages; its mirrors fold
// onto it). Every page is mapped in several views (cached, uncached, kernel; VRAM also its 4 mirrors), all protected.
const bool ovlProbeOn = [] { const char *e = getenv("DAVPSP_OVLPROBE"); return e && atoi(e) != 0 && sysconf(_SC_PAGESIZE) == 4096; }();
const bool geReadTrackOn = hazardOn || ovlProbeOn;
static constexpr int OVL_RAM_PAGES = 0x02000000 >> 12;
static constexpr int OVL_VRAM_PAGES = 0x00200000 >> 12;
static constexpr int OVL_PAGES = OVL_RAM_PAGES + OVL_VRAM_PAGES;
static constexpr int OVL_WORDS = OVL_PAGES / 32;
static uint32_t ovlAccum[HZ_COUNT][OVL_WORDS];      // pages the GE read since the last arm (hzLock)
static uint32_t ovlArmedType[HZ_COUNT][OVL_WORDS];  // per type, this window (written only while nothing is protected)
static std::atomic<uint32_t> ovlUnion[OVL_WORDS];   // protected this window; bits stay set until the next arm
static std::atomic<bool> ovlArmed{ false };
static std::atomic<int64_t> ovlFirstUs[HZ_COUNT];   // first write per type, us after arming, -1 = none
static std::atomic<unsigned int> ovlFaults{ 0 };
static double ovlArmTime;
static int ovlArmPages[HZ_COUNT + 1];
static int ovlArmRuns;
static double ovlArmMs;
struct OvlTally {
	unsigned int windows;
	double windowMs, armMs, runs, faults;
	unsigned int written[HZ_COUNT + 1];
	double firstMs[HZ_COUNT + 1], safeMs[HZ_COUNT + 1], pages[HZ_COUNT + 1];
	unsigned int hist[5];  // "any" safe ms: <1, 1-5, 5-10, 10-20, >=20
};
static OvlTally ovlTally;  // emulation thread

// Overlap simulation (ovlsim lines). For each page, when the GE last read it (host time, GE thread, hzLock); the first
// CPU write per page in the window (fault handler). At the end of a window, the model replays the window with the CPU
// resuming at the sceGeDrawSync call instead of after the GE finished: a write to a page the GE reads later waits until
// that read; everything else runs on. saved = DrawSync wait - total waiting in the model.
static double ovlLastRead[OVL_PAGES];       // hzLock
static double ovlLastReadArmed[OVL_PAGES];  // this window
static double ovlGeFirst, ovlGeLast;        // hzLock: first and last GE read since the last arm
static double ovlSyncCallTime;              // emulation thread: sceGeDrawSync (mode 0) entry
static double ovlSyncCallArmed;
struct OvlWrite {
	int page;
	int64_t us;
};
static constexpr int OVL_MAX_WRITES = 4096;
static OvlWrite ovlWrites[OVL_MAX_WRITES];
static std::atomic<int> ovlWriteCount{ 0 };
struct OvlSimTally {
	unsigned int windows, waits, writes;
	double syncWaitMs, delayMs, savedMs;
	unsigned int hist[5];  // saved ms: <1, 1-5, 5-10, 10-20, >=20
};
static OvlSimTally ovlSim;

static inline double OvlNow() {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline int OvlPageIndex(uint32_t addr) {
	addr &= 0x3FFFFFFF;
	if (addr >= 0x08000000 && addr < 0x0A000000)
		return (int)((addr - 0x08000000) >> 12);
	if (addr >= 0x04000000 && addr < 0x04800000)
		return OVL_RAM_PAGES + (int)((addr & 0x001FFFFF) >> 12);
	return -1;
}

static void OvlMarkLocked(int type, uint32_t addr, uint32_t size, double now) {
	const uint32_t end = addr + size;
	for (uint32_t a = addr & ~0xFFFu; a < end; a += 0x1000) {
		const int idx = OvlPageIndex(a);
		if (idx >= 0) {
			ovlAccum[type][idx >> 5] |= 1u << (idx & 31);
			ovlLastRead[idx] = now;
		}
	}
	if (ovlGeFirst == 0.0)
		ovlGeFirst = now;
	ovlGeLast = now;
}

void OnOvlSyncCall() {
	if (ovlProbeOn)
		ovlSyncCallTime = OvlNow();
}

// Pages [first, first + count) in every view: read-only (protect) or read-write. A run never crosses RAM/VRAM.
static void OvlProtectRun(int first, int count, bool protect) {
	const int prot = protect ? PROT_READ : (PROT_READ | PROT_WRITE);
	const size_t len = (size_t)count << 12;
	if (first < OVL_RAM_PAGES) {
		static const uintptr_t views[] = { 0x00000000, 0x40000000, 0x80000000, 0xC0000000 };
		const uintptr_t off = 0x08000000 + ((uintptr_t)first << 12);
		for (uintptr_t v : views)
			mprotect(Memory::base + v + off, len, prot);
	} else {
		static const uintptr_t views[] = { 0x04000000, 0x04200000, 0x04400000, 0x04600000, 0x44000000, 0x44200000, 0x44400000, 0x44600000 };
		const uintptr_t off = (uintptr_t)(first - OVL_RAM_PAGES) << 12;
		for (uintptr_t v : views)
			mprotect(Memory::base + v + off, len, prot);
	}
}

// Protects or unprotects every page set in ovlUnion, as runs. Returns the number of runs.
static int OvlProtectUnion(bool protect) {
	int runs = 0, runStart = -1;
	for (int i = 0; i <= OVL_PAGES; i++) {
		const bool set = i < OVL_PAGES && (ovlUnion[i >> 5].load(std::memory_order_relaxed) & (1u << (i & 31))) != 0;
		const bool boundary = i == OVL_RAM_PAGES;
		if (runStart >= 0 && (!set || boundary)) {
			OvlProtectRun(runStart, i - runStart, protect);
			runs++;
			runStart = -1;
		}
		if (set && runStart < 0)
			runStart = i;
	}
	return runs;
}

bool OnOvlFault(uintptr_t hostAddress) {
	if (!ovlProbeOn || !Memory::base)
		return false;
	const uintptr_t b = (uintptr_t)Memory::base;
	if (hostAddress < b || hostAddress - b >= 0x100000000ULL)
		return false;
	const int idx = OvlPageIndex((uint32_t)(hostAddress - b));
	if (idx < 0)
		return false;
	const uint32_t bit = 1u << (idx & 31);
	if (!(ovlUnion[idx >> 5].load(std::memory_order_acquire) & bit))
		return false;
	if (ovlArmed.load(std::memory_order_acquire)) {
		const int64_t us = (int64_t)((OvlNow() - ovlArmTime) * 1e6);
		for (int t = 0; t < HZ_COUNT; t++) {
			if (ovlArmedType[t][idx >> 5] & bit) {
				int64_t expected = -1;
				ovlFirstUs[t].compare_exchange_strong(expected, us);
			}
		}
		ovlFaults.fetch_add(1, std::memory_order_relaxed);
		const int w = ovlWriteCount.fetch_add(1, std::memory_order_relaxed);
		if (w < OVL_MAX_WRITES)
			ovlWrites[w] = OvlWrite{ idx, us };
	}
	OvlProtectRun(idx, 1, false);
	return true;
}

void OnOvlDisarm() {
	if (!ovlProbeOn || !ovlArmed.load(std::memory_order_acquire))
		return;
	const double end = OvlNow();
	OvlProtectUnion(false);
	ovlArmed.store(false, std::memory_order_release);
	const double windowMs = (end - ovlArmTime) * 1000.0;
	OvlTally &k = ovlTally;
	k.windows++;
	k.windowMs += windowMs;
	k.armMs += ovlArmMs;
	k.runs += ovlArmRuns;
	k.faults += ovlFaults.load(std::memory_order_relaxed);
	int64_t anyUs = -1;
	for (int t = 0; t <= HZ_COUNT; t++) {
		int64_t us;
		if (t < HZ_COUNT) {
			us = ovlArmPages[t] ? ovlFirstUs[t].load(std::memory_order_relaxed) : -1;
			if (us >= 0 && (anyUs < 0 || us < anyUs))
				anyUs = us;
		} else {
			us = anyUs;
		}
		k.pages[t] += ovlArmPages[t];
		const double firstMs = us >= 0 ? us / 1000.0 : windowMs;
		const double safeMs = std::min(firstMs, windowMs);
		if (us >= 0 && us / 1000.0 < windowMs) {
			k.written[t]++;
			k.firstMs[t] += firstMs;
		}
		k.safeMs[t] += safeMs;
		if (t == HZ_COUNT)
			k.hist[safeMs < 1.0 ? 0 : safeMs < 5.0 ? 1 : safeMs < 10.0 ? 2 : safeMs < 20.0 ? 3 : 4]++;
	}
	// Overlap simulation.
	const double syncWait = ovlArmTime - ovlSyncCallArmed;
	if (ovlSyncCallArmed > 0.0 && syncWait > 0.0) {
		const int n = std::min(ovlWriteCount.load(std::memory_order_relaxed), OVL_MAX_WRITES);
		std::sort(ovlWrites, ovlWrites + n, [](const OvlWrite &a, const OvlWrite &b) { return a.us < b.us; });
		double delay = 0.0;
		unsigned int waits = 0;
		for (int i = 0; i < n; i++) {
			const double t = ovlSyncCallArmed + ovlWrites[i].us / 1e6 + delay;
			const double readAt = ovlLastReadArmed[ovlWrites[i].page];
			if (readAt > t) {
				delay += readAt - t;
				waits++;
			}
		}
		const double savedMs = std::max(syncWait - delay, 0.0) * 1000.0;
		OvlSimTally &m = ovlSim;
		m.windows++;
		m.waits += waits;
		m.writes += n;
		m.syncWaitMs += syncWait * 1000.0;
		m.delayMs += delay * 1000.0;
		m.savedMs += savedMs;
		m.hist[savedMs < 1.0 ? 0 : savedMs < 5.0 ? 1 : savedMs < 10.0 ? 2 : savedMs < 20.0 ? 3 : 4]++;
	}
}

void OnOvlArm() {
	if (!ovlProbeOn)
		return;
	OnOvlDisarm();  // a window not ended by an enqueue ends at the next sync
	const double start = OvlNow();
	{
		std::lock_guard<std::mutex> guard(hzLock);
		memcpy(ovlArmedType, ovlAccum, sizeof(ovlAccum));
		memset(ovlAccum, 0, sizeof(ovlAccum));
		memcpy(ovlLastReadArmed, ovlLastRead, sizeof(ovlLastRead));
		ovlGeFirst = ovlGeLast = 0.0;
	}
	ovlSyncCallArmed = ovlSyncCallTime;
	ovlSyncCallTime = 0.0;
	ovlWriteCount.store(0, std::memory_order_relaxed);
	int total = 0;
	for (int t = 0; t < HZ_COUNT; t++)
		ovlArmPages[t] = 0;
	for (int w = 0; w < OVL_WORDS; w++) {
		uint32_t u = 0;
		for (int t = 0; t < HZ_COUNT; t++) {
			u |= ovlArmedType[t][w];
			ovlArmPages[t] += __builtin_popcount(ovlArmedType[t][w]);
		}
		ovlUnion[w].store(u, std::memory_order_relaxed);
		total += __builtin_popcount(u);
	}
	ovlArmPages[HZ_COUNT] = total;
	if (total == 0)
		return;
	for (int t = 0; t < HZ_COUNT; t++)
		ovlFirstUs[t].store(-1, std::memory_order_relaxed);
	ovlFaults.store(0, std::memory_order_relaxed);
	ovlArmTime = start;
	ovlArmed.store(true, std::memory_order_release);
	ovlArmRuns = OvlProtectUnion(true);
	ovlArmMs = (OvlNow() - start) * 1000.0;
}

static void WriteOvl(FILE *f, double t, double s) {
	if (!ovlProbeOn)
		return;
	static const char *const names[HZ_COUNT + 1] = { "verts", "texture", "clut", "list", "any" };
	OvlTally &k = ovlTally;
	const double w = k.windows ? (double)k.windows : 1.0;
	for (int i = 0; i <= HZ_COUNT; i++) {
		fprintf(f, "%7.1f %-6s %4s %9.1f %9.2f %6.1f  %-8s safe=%.2fms first=%.2fms pages=%.0f\n", t, "ovl", "-", k.windows / s,
			k.windowMs / w, k.windows ? k.written[i] * 100.0 / k.windows : 0.0, names[i], k.safeMs[i] / w,
			k.written[i] ? k.firstMs[i] / k.written[i] : 0.0, k.pages[i] / w);
	}
	fprintf(f, "%7.1f %-6s %4s %9.1f %9.3f %6s  %-8s runs=%.0f faults=%.0f safe<1ms=%u 1-5=%u 5-10=%u 10-20=%u >=20=%u\n", t, "ovl", "=",
		k.windows / s, k.armMs / w, "-", "arm", k.runs / w, k.faults / w, k.hist[0], k.hist[1], k.hist[2], k.hist[3], k.hist[4]);
	k = OvlTally{};
	OvlSimTally &m = ovlSim;
	const double mw = m.windows ? (double)m.windows : 1.0;
	fprintf(f, "%7.1f %-6s %4s %9.1f %9.2f %6.1f  %-8s delay=%.2fms saved=%.2fms waits=%.1f writes=%.0f saved<1ms=%u 1-5=%u 5-10=%u 10-20=%u >=20=%u\n",
		t, "ovlsim", "=", m.windows / s, m.syncWaitMs / mw, m.syncWaitMs > 0.0 ? m.savedMs * 100.0 / m.syncWaitMs : 0.0, "sim",
		m.delayMs / mw, m.savedMs / mw, m.waits / mw, m.writes / mw, m.hist[0], m.hist[1], m.hist[2], m.hist[3], m.hist[4]);
	m = OvlSimTally{};
}

// ---- Crash report (/opt/davpsp/davpsp_crash.txt, first crash only) ----
static void WriteCrashReport(int sig, void *infoPtr, void *ctxPtr) {
	static std::atomic<bool> written{ false };
	if (written.exchange(true))
		return;
	FILE *c = fopen(CRASH_PATH, "w");
	if (!c)
		return;
	setvbuf(c, nullptr, _IONBF, 0);  // a second fault while walking frames must not lose what was written
	const siginfo_t *info = (const siginfo_t *)infoPtr;
	char tname[32] = "?";
	pthread_getname_np(pthread_self(), tname, sizeof(tname));
	bool libc = false;
	fprintf(c, "signal %d (%s) code %d addr %p thread %s ge_worker=%d\n", sig, strsignal(sig), info ? info->si_code : 0,
		info ? info->si_addr : nullptr, tname, GeWorker::OnWorker() ? 1 : 0);
	if (currentMIPS)
		fprintf(c, "guest pc %08x ra %08x\n", currentMIPS->pc, currentMIPS->r[MIPS_REG_RA]);
#if defined(__aarch64__)
	const ucontext_t *uc = (const ucontext_t *)ctxPtr;
	if (uc) {
		const mcontext_t &m = uc->uc_mcontext;
		const bool inJit = MIPSComp::jit && MIPSComp::jit->CodeInRange((const u8 *)m.pc);
		fprintf(c, "pc %016llx %s%s\n", (unsigned long long)m.pc, inJit ? "(JIT code) " : "", inJit ? "" : NativeName((uintptr_t)m.pc, &libc).c_str());
		fprintf(c, "lr %016llx %s\n", (unsigned long long)m.regs[30], NativeName((uintptr_t)m.regs[30], &libc).c_str());
		fprintf(c, "sp %016llx fault_address %016llx\n", (unsigned long long)m.sp, (unsigned long long)m.fault_address);
		for (int i = 0; i < 30; i += 2)
			fprintf(c, "x%-2d %016llx  x%-2d %016llx\n", i, (unsigned long long)m.regs[i], i + 1, (unsigned long long)m.regs[i + 1]);
		fprintf(c, "backtrace (frame pointers):\n");
		uintptr_t fp = (uintptr_t)m.regs[29];
		const uintptr_t sp = (uintptr_t)m.sp;
		for (int i = 0; i < 40 && fp >= sp && fp < sp + 0x800000 && (fp & 7) == 0; i++) {
			const uintptr_t next = ((const uintptr_t *)fp)[0];
			const uintptr_t ret = ((const uintptr_t *)fp)[1];
			if (!ret)
				break;
			fprintf(c, "  #%-2d %016lx %s\n", i, (unsigned long)ret, NativeName(ret, &libc).c_str());
			if (next <= fp)
				break;
			fp = next;
		}
	}
#endif
	void *bt[48];
	const int n = backtrace(bt, 48);
	fprintf(c, "backtrace (unwinder):\n");
	for (int i = 0; i < n; i++)
		fprintf(c, "  #%-2d %p %s\n", i, bt[i], NativeName((uintptr_t)bt[i], &libc).c_str());
	fclose(c);
}

// ---- Hang report ----
struct SyscallTrace {
	double t;
	const char *name;
	uint32_t a0, a1, a2, v0, pc;
};
static constexpr int TRACE_SIZE = 4096;
static SyscallTrace traceRing[TRACE_SIZE];
static std::atomic<uint32_t> traceNext{ 0 };
static std::atomic<int64_t> lastFlipUs{ 0 };
static constexpr const char *HANG_PATH = "/opt/davpsp/davpsp_hang.txt";

void OnSyscallTrace(const char *name, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t v0, uint32_t pc) {
	const uint32_t i = traceNext.load(std::memory_order_relaxed);
	traceRing[i % TRACE_SIZE] = SyscallTrace{ time_now_d(), name, a0, a1, a2, v0, pc };
	traceNext.store(i + 1, std::memory_order_release);
}

static void WriteHangReport(double sinceFlip) {
	FILE *h = fopen(HANG_PATH, "w");
	if (!h)
		return;
	const double now = time_now_d();
	fprintf(h, "no frame for %.1f s\n", sinceFlip);
	if (currentMIPS)
		fprintf(h, "guest pc %08x ra %08x thread %d\n", currentMIPS->pc, currentMIPS->r[MIPS_REG_RA], __KernelGetCurThread());
	fprintf(h, "GE thread: enabled %d busy %d deferred %d stallasync %d\n", GeWorker::Enabled() ? 1 : 0, GeWorker::IsBusy() ? 1 : 0,
		GeWorker::HasDeferred() ? 1 : 0, GeWorker::StallAsyncMode());
	if (gpu)
		gpu->DebugDumpLists(h);
	GeWorker::DumpEvents(h);  // TEMPORARY diagnostics
	const uint32_t n = traceNext.load(std::memory_order_acquire);
	const uint32_t have = std::min<uint32_t>(n, TRACE_SIZE);
	std::map<std::string, unsigned int> counts;
	for (uint32_t k = 0; k < have; k++) {
		const SyscallTrace &e = traceRing[(n - 1 - k) % TRACE_SIZE];
		if (now - e.t > 2.0)
			break;
		counts[e.name ? e.name : "?"]++;
	}
	fprintf(h, "syscalls in the last 2 s (from the last %u calls):\n", have);
	for (const auto &it : counts)
		fprintf(h, "  %8u  %s\n", it.second, it.first.c_str());
	fprintf(h, "last 64 syscalls (s before the report, name, a0 a1 a2 -> v0, pc):\n");
	for (uint32_t k = std::min<uint32_t>(have, 64); k > 0; k--) {
		const SyscallTrace &e = traceRing[(n - k) % TRACE_SIZE];
		fprintf(h, "  %8.3f  %-32s %08x %08x %08x -> %08x  %08x\n", now - e.t, e.name ? e.name : "?", e.a0, e.a1, e.a2, e.v0, e.pc);
	}
	fclose(h);
}

static void HangWatchdog() {
	SetCurrentThreadName("DavPSP-hangwatch");
	bool written = false;
	while (!written) {
		usleep(250000);
		const int64_t last = lastFlipUs.load(std::memory_order_acquire);
		if (last == 0)
			continue;
		const double since = time_now_d() - last / 1e6;
		if (since > 2.0) {
			WriteHangReport(since);
			written = true;
		}
	}
}

static void CrashSignal(int sig, siginfo_t *info, void *ctx) {
	WriteCrashReport(sig, info, ctx);
	signal(sig, SIG_DFL);
	raise(sig);
}

static void InstallCrashReport() {
	unlink(HANG_PATH);
	std::thread(&HangWatchdog).detach();
	g_crashReportHook = &WriteCrashReport;  // SIGSEGV/SIGBUS the fault handler does not handle
	struct sigaction sa{};
	sa.sa_sigaction = &CrashSignal;
	sa.sa_flags = SA_SIGINFO;
	sigemptyset(&sa.sa_mask);
	for (int sig : { SIGILL, SIGABRT, SIGTRAP, SIGFPE })
		sigaction(sig, &sa, nullptr);
}

// ---- DAVPSP_RTCSPIN statistics (emulation thread) ----
struct RtcCaller {
	unsigned int calls, spins, gaps;
	int64_t gapSum;
};
static std::unordered_map<uint32_t, RtcCaller> rtcCallers;       // this interval
static std::unordered_map<uint32_t, unsigned int> rtcCallersRun;  // whole run, for the guest dump
static unsigned int rtcCalls, rtcSpins;
static int64_t rtcIdled;

void OnRtcTick(uint32_t ra, bool spin, int64_t idledCycles, int64_t gapCycles) {
	RtcCaller &c = rtcCallers[ra];
	c.calls++;
	if (gapCycles >= 0) {
		c.gaps++;
		c.gapSum += gapCycles;
	}
	rtcCalls++;
	rtcCallersRun[ra]++;
	if (spin) {
		c.spins++;
		rtcSpins++;
		rtcIdled += idledCycles;
	}
}

static void WriteRtc(FILE *f, double t, double s) {
	if (!rtcCalls)
		return;
	std::vector<std::pair<uint32_t, RtcCaller>> sorted(rtcCallers.begin(), rtcCallers.end());
	std::sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) { return a.second.calls > b.second.calls; });
	for (int i = 0; i < (int)sorted.size() && i < 4; i++) {
		const RtcCaller &c = sorted[i].second;
		fprintf(f, "%7.1f %-6s %4d %9.0f %9s %6.1f  %08x spin/s=%.0f gapcyc=%.0f\n", t, "rtcspin", i + 1, c.calls / s, "-",
			c.calls * 100.0 / rtcCalls, sorted[i].first, c.spins / s, c.gaps ? (double)c.gapSum / c.gaps : -1.0);
	}
	fprintf(f, "%7.1f %-6s %4s %9.0f %9.2f %6.1f  %-8s idled_psp_ms/s=%.2f\n", t, "rtcspin", "=", rtcCalls / s, 0.0,
		rtcSpins * 100.0 / rtcCalls, "calls", (double)cyclesToUs(rtcIdled) / 1000.0 / s);
	rtcCallers.clear();
	rtcCalls = rtcSpins = 0;
	rtcIdled = 0;
}

// Once per run (first interval at or after 20 s): disassembly of the top clock callers and the top hot guest functions.
static constexpr const char *GUEST_DUMP_PATH = "/opt/davpsp/davpsp_guest.txt";
static void DumpGuestRange(FILE *g, const char *what, u32 start, int count, u32 mark) {
	const std::string label = g_symbolMap ? g_symbolMap->GetLabelString(start) : std::string();
	fprintf(g, "# %s: %08x %s\n", what, start, label.c_str());
	for (int i = 0; i < count; i++) {
		const u32 pc = start + i * 4;
		if (!Memory::IsValidAddress(pc))
			break;
		const MIPSOpcode op = Memory::Read_Instruction(pc, true);
		char buf[128];
		MIPSDisAsm(op, pc, buf, sizeof(buf), true);
		fprintf(g, "%c %08x  %08x  %s\n", pc == mark ? '>' : ' ', pc, op.encoding, buf);
	}
	fprintf(g, "\n");
}

static void DumpGuest(const std::vector<std::pair<uint32_t, unsigned int>> &hot) {
	FILE *g = fopen(GUEST_DUMP_PATH, "w");
	if (!g)
		return;
	std::vector<std::pair<uint32_t, unsigned int>> callers(rtcCallersRun.begin(), rtcCallersRun.end());
	std::sort(callers.begin(), callers.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
	for (int i = 0; i < (int)callers.size() && i < 2; i++) {
		const u32 ra = callers[i].first;
		u32 start = g_symbolMap ? g_symbolMap->GetFunctionStart(ra - 8) : (u32)-1;
		if (start == (u32)-1 || ra - start > 0x400)
			start = (ra - 0x100) & ~3u;
		const int count = std::min(160, (int)((ra + 0x40 - start) / 4));
		char what[64];
		snprintf(what, sizeof(what), "sceRtcGetCurrentTick caller %d (%u calls, jal at %08x)", i + 1, callers[i].second, ra - 8);
		DumpGuestRange(g, what, start, count, ra - 8);
	}
	for (int i = 0; i < (int)hot.size() && i < 3; i++) {
		char what[64];
		snprintf(what, sizeof(what), "hotpc %d (%u samples)", i + 1, hot[i].second);
		DumpGuestRange(g, what, hot[i].first, 96, (u32)-1);
	}
	fclose(g);
}

void OnHazardRead(int type, uint32_t addr, uint32_t size) {
	if (type < 0 || type >= HZ_COUNT)
		return;
	addr &= 0x3FFFFFFF;
	if (size > HZ_MAX_BYTES)
		size = HZ_MAX_BYTES;
	size = Memory::ClampValidSizeAt(addr, size);
	if (!size)
		return;
	if (ovlProbeOn) {
		const double now = OvlNow();
		std::lock_guard<std::mutex> guard(hzLock);
		OvlMarkLocked(type, addr, size, now);
	}
	if (!hazardOn)
		return;
	const double start = time_now_d();
	const uint64_t hash = XXH3_64bits(Memory::GetPointerUnchecked(addr), size);
	const uint64_t key = ((uint64_t)addr << 32) | size;
	std::lock_guard<std::mutex> guard(hzLock);
	auto it = hzReads.find(key);
	if (it != hzReads.end()) {
		it->second.hash = hash;
		it->second.type = (uint8_t)type;
	} else if (hzReads.size() < HZ_MAX_RANGES) {
		hzReads.emplace(key, HazardRec{ hash, (uint8_t)type });
	} else {
		hzDropped++;
	}
	hzReadMs += (time_now_d() - start) * 1000.0;
}

void OnHazardCheck() {
	const double start = time_now_d();
	std::lock_guard<std::mutex> guard(hzLock);
	hzChecks++;
	for (const auto &kv : hzReads) {
		const uint32_t addr = (uint32_t)(kv.first >> 32);
		const uint32_t size = (uint32_t)kv.first;
		HazardTally &tally = hzTally[kv.second.type];
		tally.checked++;
		tally.bytes += size;
		if (XXH3_64bits(Memory::GetPointerUnchecked(addr), size) != kv.second.hash) {
			tally.changed++;
			tally.changedBytes += size;
			if (Memory::IsVRAMAddress(addr))
				tally.changedVram++;
		}
	}
	hzReads.clear();
	hzCheckMs += (time_now_d() - start) * 1000.0;
}

static void WriteHazard(FILE *f, double t, double s) {
	if (!hazardOn)
		return;
	static const char *const names[HZ_COUNT] = { "verts", "texture", "clut", "list" };
	std::lock_guard<std::mutex> guard(hzLock);
	for (int i = 0; i < HZ_COUNT; i++) {
		HazardTally &h = hzTally[i];
		fprintf(f, "%7.1f %-6s %4s %9.0f %9s %6.1f  %-8s changed/s=%.0f vram/s=%.0f kb/s=%.0f chkb/s=%.0f\n", t, "hazard", "-",
			h.checked / s, "-", h.checked ? h.changed * 100.0 / h.checked : 0.0, names[i], h.changed / s, h.changedVram / s,
			h.bytes / 1024.0 / s, h.changedBytes / 1024.0 / s);
		h = HazardTally{};
	}
	fprintf(f, "%7.1f %-6s %4s %9.0f %9.2f %6s  %-8s readms/s=%.2f dropped/s=%.0f\n", t, "hazard", "=", hzChecks / s, hzCheckMs / s, "-",
		"checks", hzReadMs / s, hzDropped / s);
	hzChecks = hzDropped = 0;
	hzReadMs = hzCheckMs = 0.0;
}

static const char *const primNames[8] = { "points", "lines", "line_strip", "triangles", "tri_strip", "tri_fan", "rectangles", "keep_prev" };

static void WriteGeStats(FILE *f, double t, double s) {
	// Draw flushes by the GE command that caused them.
	std::vector<std::pair<int, unsigned int>> reasons;
	unsigned int flushTotal = 0;
	const unsigned int outsideTotal = flushByCmd[256];
	for (int i = 0; i < 257; i++) {
		if (flushByCmd[i])
			reasons.emplace_back(i, flushByCmd[i]);
		flushTotal += flushByCmd[i];
		flushByCmd[i] = 0;
	}
	std::sort(reasons.begin(), reasons.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
	for (int i = 0; i < (int)reasons.size() && i < 8; i++) {
		const char *name = reasons[i].first == 256 ? "outside_ge_loop" : GECmdInfoByCmd((GECommand)reasons[i].first).name;
		fprintf(f, "%7.1f %-6s %4d %9.0f %9s %6.1f  %s\n", t, "flush", i + 1, reasons[i].second / s, "-",
			flushTotal ? reasons[i].second * 100.0 / flushTotal : 0.0, name ? name : "?");
	}
	// Flushes outside the GE command loop by caller (function containing the call), top 8.
	std::vector<FlushSite> sites;
	for (FlushSite &s : flushSites) {
		if (s.addr && s.count)
			sites.push_back(s);
		s.addr = 0;
		s.count = 0;
	}
	std::sort(sites.begin(), sites.end(), [](const FlushSite &a, const FlushSite &b) { return a.count > b.count; });
	for (int i = 0; i < (int)sites.size() && i < 8; i++) {
#ifdef DAVPSP_HOTPC_SUPPORTED
		bool isLibc = false;
		const std::string site = NativeName(sites[i].addr, &isLibc);
#else
		char hex[32];
		snprintf(hex, sizeof(hex), "0x%lx", (unsigned long)sites[i].addr);
		const std::string site = hex;
#endif
		fprintf(f, "%7.1f %-6s %4d %9.0f %9s %6.1f  %s\n", t, "fsite", i + 1, sites[i].count / s, "-",
			outsideTotal ? sites[i].count * 100.0 / outsideTotal : 0.0, site.c_str());
	}

	unsigned int primTotal = 0;
	for (unsigned int c : primTypes)
		primTotal += c;
	for (int i = 0; i < 8; i++) {
		if (primTypes[i])
			fprintf(f, "%7.1f %-6s %4d %9.0f %9s %6.1f  %s\n", t, "prim", i, primTypes[i] / s, "-", primTypes[i] * 100.0 / primTotal, primNames[i]);
		primTypes[i] = 0;
	}

	// Texture hashing: top 5 format/size keys by bytes.
	std::vector<std::pair<uint32_t, TexHashKeyTally>> keys(texHashByKey.begin(), texHashByKey.end());
	std::sort(keys.begin(), keys.end(), [](const auto &a, const auto &b) { return a.second.bytes > b.second.bytes; });
	for (int i = 0; i < (int)keys.size() && i < 5; i++) {
		const uint32_t k = keys[i].first;
		fprintf(f, "%7.1f %-6s %4d %9.0f %9s %6.1f  fmt=%u %ux%u KB/s=%.0f\n", t, "texhsh", i + 1, keys[i].second.calls / s, "-",
			texHashBytes ? keys[i].second.bytes * 100.0 / texHashBytes : 0.0, k >> 24, (k >> 12) & 0xFFF, k & 0xFFF, keys[i].second.bytes / 1024.0 / s);
	}
	texHashByKey.clear();

	const unsigned long long decTotal = decodeVerts[0] + decodeVerts[1] + decodeVerts[2];
	fprintf(f, "%7.1f %-6s %4s %9.0f %9s %6s  texhash=%.0f/s KB/s=%.0f same=%.0f%% bbox=%.0f/s culled=%.0f%% soft=%.0f/s lines=%.0f light=%.0f decverts=%.0f/s hand=%.0f%% jit=%.0f%% c=%.0f%% skip=%.0f/s verify=%u miss=%u clut=%.0f/s clutsame=%.0f%%\n",
		t, "gestat", "-", flushTotal / s, "-", "-",
		texHashCalls / s, texHashBytes / 1024.0 / s, texHashCalls ? texHashSame * 100.0 / texHashCalls : 0.0,
		bboxTests / s, bboxTests ? bboxCulled * 100.0 / bboxTests : 0.0,
		softDraws / s, softLines / s, softLight / s,
		decTotal / s, decTotal ? decodeVerts[0] * 100.0 / decTotal : 0.0, decTotal ? decodeVerts[1] * 100.0 / decTotal : 0.0,
		decTotal ? decodeVerts[2] * 100.0 / decTotal : 0.0,
		texHashSkips / s, texHashVerifies, texHashMisses, clutUpdates / s, clutUpdates ? clutSame * 100.0 / clutUpdates : 0.0);
	fprintf(f, "%7.1f %-6s %4s %9.0f %9s %6s  config d=%.0f v=%.0f  through d=%.0f v=%.0f  rect d=%.0f v=%.0f  points d=%.0f v=%.0f  lines d=%.0f v=%.0f  flat d=%.0f v=%.0f\n",
		t, "swxf", "-", softDraws / s, "-", "-",
		swxfDraws[SWXF_CONFIG] / s, swxfVerts[SWXF_CONFIG] / s, swxfDraws[SWXF_THROUGH] / s, swxfVerts[SWXF_THROUGH] / s,
		swxfDraws[SWXF_RECT] / s, swxfVerts[SWXF_RECT] / s, swxfDraws[SWXF_POINTS] / s, swxfVerts[SWXF_POINTS] / s,
		swxfDraws[SWXF_LINES] / s, swxfVerts[SWXF_LINES] / s, swxfDraws[SWXF_FLAT] / s, swxfVerts[SWXF_FLAT] / s);
	const unsigned int fbSame = g_fbBindSame.exchange(0, std::memory_order_relaxed);
	const unsigned int fbNew = g_fbBindNewStep.exchange(0, std::memory_order_relaxed);
	const unsigned long long fbScanned = g_fbBindScanned.exchange(0, std::memory_order_relaxed);
	fprintf(f, "%7.1f %-6s %4s %9.0f %9s %6s  same=%.0f/s newstep=%.0f/s scanned=%.0f/s scanned/same=%.1f\n",
		t, "fbbind", "-", (fbSame + fbNew) / s, "-", "-", fbSame / s, fbNew / s, fbScanned / s,
		fbSame ? (double)fbScanned / fbSame : 0.0);
	{
		const uint64_t stNs = g_stretchNs.exchange(0, std::memory_order_relaxed);
		const uint32_t stCalls = g_stretchCalls.exchange(0, std::memory_order_relaxed);
		const uint64_t stTempo = g_stretchTempoSum.exchange(0, std::memory_order_relaxed);
		const uint32_t stMin = g_stretchTempoMin.exchange(100000, std::memory_order_relaxed);
		const uint64_t stIn = g_stretchFramesIn.exchange(0, std::memory_order_relaxed);
		const uint64_t stOut = g_stretchFramesOut.exchange(0, std::memory_order_relaxed);
		const uint64_t stPad = g_stretchFramesPadded.exchange(0, std::memory_order_relaxed);
		fprintf(f, "%7.1f %-6s %4s %9u %9s %6s  ms=%.2f tempo_avg=%.3f tempo_min=%.3f in=%.0f/s out=%.0f/s padded=%.0f/s\n",
			t, "astr", "-", stCalls, "-", "-", stNs / 1e6 / s, stCalls ? stTempo / 1000.0 / stCalls : 0.0,
			stCalls ? stMin / 1000.0 : 0.0, stIn / s, stOut / s, stPad / s);
	}
	int profThreads = 0;
	unsigned int profOverflows = 0;
	Profiler_GetThreadStats(&profThreads, &profOverflows);
	fprintf(f, "%7.1f %-6s %4s %9d %9s %6s  overflow=%u", t, "profth", "-", profThreads, "-", "-", profOverflows);
	for (int slot = 0; slot < 16; slot++) {
		const char *name = Profiler_GetThreadName(slot);
		if (name[0])
			fprintf(f, " %d=%s", slot, name);
	}
	fprintf(f, "\n");
	// CLUT data for batching draws across palette changes.
	unsigned int clutBindTotal = clutTexBinds[0] + clutTexBinds[1] + clutTexBinds[2] + clutTexBinds[3];
	fprintf(f, "%7.1f %-6s %4s %9.0f %9s %6s  distinct=%u pal565=%u pal5551=%u pal4444=%u pal8888=%u avgbytes=%.0f binds=%.0f/s clut4=%u clut8=%u clut16=%u clut32=%u\n",
		t, "clutst", "-", clutUpdates / s, "-", "-", (unsigned int)clutDistinct.size(),
		clutPalFormats[0], clutPalFormats[1], clutPalFormats[2], clutPalFormats[3],
		clutUpdates ? (double)clutBytes / clutUpdates : 0.0, clutBindTotal / s,
		clutTexBinds[0], clutTexBinds[1], clutTexBinds[2], clutTexBinds[3]);
	clutDistinct.clear();
	for (int i = 0; i < 4; i++) {
		clutPalFormats[i] = 0;
		clutTexBinds[i] = 0;
	}
	clutBytes = 0;
	// DAVPSP_CLUTSKIP=1: LOADCLUT commands and those that kept the batch (same data).
	if (clutLoads) {
		fprintf(f, "%7.1f %-6s %4s %9.0f %9s %6.1f  loads=%.0f/s flushskip=%.0f/s\n", t, "clutskp", "-", clutLoads / s, "-",
			clutLoadSkips * 100.0 / clutLoads, clutLoads / s, clutLoadSkips / s);
	}
	clutLoads = clutLoadSkips = 0;
	// DAVPSP_HWLINES=1: hardware-transform line draws; device line caps.
	if (hwLineDraws || lineCapsWide >= 0) {
		fprintf(f, "%7.1f %-6s %4s %9.0f %9s %6s  verts=%.0f/s wideLines=%d maxWidth=%.1f\n", t, "hwline", "-", hwLineDraws / s, "-", "-",
			hwLineVerts / s, lineCapsWide, lineCapsMax);
	}
	hwLineDraws = 0;
	hwLineVerts = 0;
	// Slowest single decode / ApplyTexture over 5 ms in the second.
	if (bigDecCount) {
		fprintf(f, "%7.1f %-6s %4s %9u %9.2f %6s  vertms=%.2f decverts=%d drawverts=%d vtype=%08x prim=%s\n", t, "bigdec", "-", bigDecCount, bigDecWorst.ms, "-",
			bigDecWorst.vertMs, bigDecWorst.decodedVerts, bigDecWorst.drawVerts, bigDecWorst.vtype,
			bigDecWorst.prim >= 0 && bigDecWorst.prim < 8 ? primNames[bigDecWorst.prim] : "?");
	}
	bigDecCount = 0;
	bigDecWorst = {};
	if (bigTexCount) {
		fprintf(f, "%7.1f %-6s %4s %9u %9.2f %6s  %dx%d fmt=%d maxlevel=%d\n", t, "bigtex", "-", bigTexCount, bigTexWorst.ms, "-",
			bigTexWorst.w, bigTexWorst.h, bigTexWorst.format, bigTexWorst.maxLevel);
	}
	bigTexCount = 0;
	bigTexWorst = {};
	// List enqueues and syncs (emulation thread).
	if (dsEnqueues || dsDrawSyncs || dsListSyncs) {
		fprintf(f, "%7.1f %-6s %4s %9.0f %9.2f %6s  drawsync=%.0f/s %.2fms/s listsync=%.0f/s %.2fms/s enq->sync=%.2fms sync->enq=%.2fms lists=%u reuse=%.0f/s\n",
			t, "dsync", "-", dsEnqueues / s, (dsDrawSyncMs + dsListSyncMs) / s, "-",
			dsDrawSyncs / s, dsDrawSyncMs / s, dsListSyncs / s, dsListSyncMs / s,
			dsEnqToSyncN ? dsEnqToSyncMs / dsEnqToSyncN : 0.0, dsSyncToEnqN ? dsSyncToEnqMs / dsSyncToEnqN : 0.0,
			(unsigned int)dsDistinct.size(), dsReuse / s);
	}
	dsEnqueues = dsDrawSyncs = dsListSyncs = dsReuse = dsEnqToSyncN = dsSyncToEnqN = 0;
	dsDrawSyncMs = dsListSyncMs = dsEnqToSyncMs = dsSyncToEnqMs = 0.0;
	dsDistinct.clear();

	// Vertex formats: top 10 by vertices decoded.
	std::vector<std::pair<uint32_t, VtxFmtTally>> vf(vtxFmts.begin(), vtxFmts.end());
	std::sort(vf.begin(), vf.end(), [](const auto &a, const auto &b) { return a.second.verts > b.second.verts; });
	for (int i = 0; i < (int)vf.size() && i < 10; i++) {
		static const char *const pathNames[3] = { "hand", "jit", "c" };
		const VtxFmtTally &v = vf[i].second;
		fprintf(f, "%7.1f %-6s %4d %9.0f %9.0f %6.1f  vtype=%08x size=%d path=%s verts/call=%.1f\n", t, "vfmt", i + 1,
			v.verts / s, v.calls / s, decTotal ? v.verts * 100.0 / decTotal : 0.0, vf[i].first, v.size,
			v.path >= 0 && v.path < 3 ? pathNames[v.path] : "?", v.calls ? (double)v.verts / v.calls : 0.0);
	}
	vtxFmts.clear();

	// GE thread estimate for this interval.
	if (geSimStart >= 0.0) {
		const double now = time_now_d();
		const double wall = now - geSimLastWall;
		const double cpuSide = wall - geSimIntGe;
		const double sim = std::max(cpuSide + geSimIntWait, geSimIntGe);
		const double backlog = geSimGeFree - GeSimCpuNow(now);
		fprintf(f, "%7.1f %-6s %4s %9.0f %9.0f %6s  real=%.0fms cpu=%.0fms ge=%.0fms wait=%.0fms sim=%.0fms speedup=%.2fx backlog=%.1fms\n",
			t, "getsim", "-", geSimIntSyncs / s, geSimIntWaits / s, "-",
			wall * 1000.0, cpuSide * 1000.0, geSimIntGe * 1000.0, geSimIntWait * 1000.0, sim * 1000.0,
			sim > 0.0 ? wall / sim : 0.0, backlog * 1000.0);
		geSimLastWall = now;
		geSimIntGe = geSimIntWait = 0.0;
		geSimIntSyncs = geSimIntWaits = 0;
	}

	texHashCalls = texHashSame = 0;
	texHashSkips = texHashVerifies = texHashMisses = 0;
	clutUpdates = clutSame = 0;
	texHashBytes = 0;
	bboxTests = bboxCulled = 0;
	softDraws = softLines = softLight = 0;
	for (int i = 0; i < SWXF_COUNT; i++) {
		swxfDraws[i] = 0;
		swxfVerts[i] = 0;
	}
	decodeVerts[0] = decodeVerts[1] = decodeVerts[2] = 0;
}

static void WriteHleAndInterp(FILE *f, double t, double intervalSec) {
	// HLE: top by time
	std::vector<std::pair<const HLEFunction *, HleTally>> hle(hleTally.begin(), hleTally.end());
	std::sort(hle.begin(), hle.end(), [](const auto &a, const auto &b) { return a.second.seconds > b.second.seconds; });
	for (int i = 0; i < (int)hle.size() && i < DETAIL_TOP_N; i++) {
		const char *name = hle[i].first && hle[i].first->name ? hle[i].first->name : "?";
		fprintf(f, "%7.1f %-6s %4d %9.0f %9.2f %6s  %s\n", t, "hle", i + 1,
			hle[i].second.count / intervalSec, hle[i].second.seconds * 1000.0 / intervalSec, "-", name);
	}
	// GE sync calls (how often the CPU waits on the GE), whatever their rank.
	for (const auto &h : hle) {
		const char *name = h.first && h.first->name ? h.first->name : nullptr;
		if (name && (!strcmp(name, "sceGeListSync") || !strcmp(name, "sceGeDrawSync")))
			fprintf(f, "%7.1f %-6s %4s %9.0f %9.2f %6s  %s\n", t, "gesync", "-", h.second.count / intervalSec, h.second.seconds * 1000.0 / intervalSec, "-", name);
	}
	hleTally.clear();

	// Interpreter fallbacks: top by count
	std::vector<InterpSlot> interp;
	for (InterpSlot &slot : interpSlots) {
		if (slot.name && slot.count)
			interp.push_back(slot);
		slot.count = 0;
		slot.prefixed = 0;
		slot.ticks = 0;
	}
	std::sort(interp.begin(), interp.end(), [](const InterpSlot &a, const InterpSlot &b) { return a.count > b.count; });
	for (int i = 0; i < (int)interp.size() && i < DETAIL_TOP_N; i++) {
		fprintf(f, "%7.1f %-6s %4d %9.0f %9.2f %6.1f  %-8s pfx=%.0f\n", t, "interp", i + 1,
			interp[i].count / intervalSec, interp[i].ticks * 1000.0 / InterpTickHz() / intervalSec, interpTotal ? interp[i].count * 100.0 / interpTotal : 0.0, interp[i].name,
			interp[i].prefixed / intervalSec);
	}
	if (interpTotal)
		fprintf(f, "%7.1f %-6s %4s %9.0f %9.2f %6.1f  %-8s\n", t, "interp", "=", interpTotal / intervalSec, interpTotalTicks * 1000.0 / InterpTickHz() / intervalSec, 100.0, "total");
	interpTotal = 0;
	interpTotalTicks = 0;
}

// TEMPORARY diagnostics (hitch columns): texture builds in the host frame that just ended (taken in OnHostFrame).
static uint32_t hitchTexCount, hitchTexFormats;
static uint64_t hitchTexPixels, hitchTexNs, hitchTexMaxNs;
static uint64_t hitchCreateNs, hitchPushNs, hitchDecodeNs, hitchVmaBytes;
static uint32_t hitchVmaBlocks;

// A host frame took longer than HITCH_MS: log its largest profiler categories.
static void WriteHitch(double frameMs, double barrierMs) {
	FILE *f = DetailLog();
	if (!f || !diagLog)
		return;
	std::string top;
#ifdef USE_PROFILER
	const int numCats = Profiler_GetNumCategories();
	const int numThreads = Profiler_GetNumThreads();
	std::vector<std::pair<float, const char *>> cats;
	for (int c = 0; c < numCats; c++) {
		const char *name = Profiler_GetCategoryName(c);
		if (!name)
			continue;
		float ms = 0.0f;
		for (int t = 0; t < numThreads; t++) {
			// The newest entry is the host frame that just finished (see ProfColumnMs).
			ms += Profiler_GetHistoryEntry(c, t, 0) * 1000.0f;
		}
		if (ms >= 0.5f)
			cats.push_back({ ms, name });
	}
	std::sort(cats.begin(), cats.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
	char buf[64];
	for (int i = 0; i < (int)cats.size() && i < 6; i++) {
		snprintf(buf, sizeof(buf), "%s%s=%.1f", i ? " " : "", cats[i].second, cats[i].first);
		top += buf;
	}
#endif
	char extra[64];
	snprintf(extra, sizeof(extra), " jitblocks=%llu", jitBlocksTotal - jitBlocksAtHostFrame);
	top += extra;
	// Textures built and emulation-thread barrier waits in this host frame (TEMPORARY diagnostics). The counters are
	// taken every host frame in OnHostFrame; these are the values for the frame that just ended.
	{
		char tex[256];
		std::string fmts;
		for (int i = 0; i < 32; i++) {
			if (hitchTexFormats & (1u << i)) {
				if (!fmts.empty())
					fmts += ",";
				fmts += std::to_string(i);
			}
		}
		snprintf(tex, sizeof(tex), " tex=%u kpx=%.0f tex_ms=%.1f tex_max=%.1f fmt=%s gebar_ms=%.1f create_ms=%.1f push_ms=%.1f dec_ms=%.1f vma=%u/%.0fMB", hitchTexCount, hitchTexPixels / 1000.0,
			hitchTexNs / 1000000.0, hitchTexMaxNs / 1000000.0, fmts.empty() ? "-" : fmts.c_str(), barrierMs, hitchCreateNs / 1000000.0, hitchPushNs / 1000000.0,
			hitchDecodeNs / 1000000.0, hitchVmaBlocks, hitchVmaBytes / 1048576.0);
		top += tex;
	}
	fprintf(f, "%7.1f %-6s %4s %9s %9.2f %6s  %s\n", LogTime(), "hitch", "-", "-", frameMs, "-", top.c_str());
	fflush(f);
}

// Busy % of each core since the last call, from /proc/stat.
// TEMPORARY diagnostics: this process's CPU time over the interval, in % of one core (0-400 on 4 cores).
static unsigned long long lastOwnTicks;
static bool haveOwnTicks;
static float ReadOwnCpu(double secs) {
	FILE *f = fopen("/proc/self/stat", "r");
	if (!f)
		return -1.0f;
	char buf[1024];
	const size_t n = fread(buf, 1, sizeof(buf) - 1, f);
	fclose(f);
	buf[n] = 0;
	// Fields after the command name (which can contain spaces): state is field 3, utime 14, stime 15.
	const char *p = strrchr(buf, ')');
	if (!p)
		return -1.0f;
	unsigned long long utime = 0, stime = 0;
	if (sscanf(p + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %llu %llu", &utime, &stime) != 2)
		return -1.0f;
	const unsigned long long ticks = utime + stime;
	float pct = -1.0f;
	const long hz = sysconf(_SC_CLK_TCK);
	if (haveOwnTicks && hz > 0 && secs > 0.0)
		pct = (float)((double)(ticks - lastOwnTicks) * 100.0 / ((double)hz * secs));
	lastOwnTicks = ticks;
	haveOwnTicks = true;
	return pct;
}

static void ReadCoreBusy(float out[MAX_CORES]) {
	for (int i = 0; i < MAX_CORES; i++)
		out[i] = -1.0f;
	FILE *f = fopen("/proc/stat", "r");
	if (!f)
		return;
	char line[256];
	CpuTimes now[MAX_CORES]{};
	bool have[MAX_CORES]{};
	while (fgets(line, sizeof(line), f)) {
		int core;
		unsigned long long v[8]{};
		if (sscanf(line, "cpu%d %llu %llu %llu %llu %llu %llu %llu %llu", &core, &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7]) == 9 && core >= 0 && core < MAX_CORES) {
			unsigned long long total = 0;
			for (unsigned long long x : v)
				total += x;
			now[core].total = total;
			now[core].busy = total - v[3] - v[4];  // minus idle and iowait
			have[core] = true;
		}
	}
	fclose(f);
	for (int i = 0; i < MAX_CORES; i++) {
		if (have[i] && haveLastCpu && now[i].total > lastCpu[i].total)
			out[i] = (float)((double)(now[i].busy - lastCpu[i].busy) * 100.0 / (double)(now[i].total - lastCpu[i].total));
		if (have[i])
			lastCpu[i] = now[i];
	}
	haveLastCpu = true;
}

static int FindThermalZone(const char *type) {
	char path[64];
	char buf[64];
	for (int i = 0; i < 16; i++) {
		snprintf(path, sizeof(path), "/sys/class/thermal/thermal_zone%d/type", i);
		FILE *f = fopen(path, "r");
		if (!f)
			continue;
		const bool ok = fgets(buf, sizeof(buf), f) != nullptr;
		fclose(f);
		if (ok && strncmp(buf, type, strlen(type)) == 0)
			return i;
	}
	return -1;
}

// Degrees C, or -1.
static float ReadZoneTemp(int zone) {
	if (zone < 0)
		return -1.0f;
	char path[64];
	snprintf(path, sizeof(path), "/sys/class/thermal/thermal_zone%d/temp", zone);
	FILE *f = fopen(path, "r");
	if (!f)
		return -1.0f;
	long v = 0;
	const bool ok = fscanf(f, "%ld", &v) == 1;
	fclose(f);
	return ok ? (float)v / 1000.0f : -1.0f;
}

// devfreq load, "8@520000000Hz" -> 8. -1 when unavailable.
static int ReadGpuLoad() {
	FILE *f = fopen(GPU_LOAD_PATH, "r");
	if (!f)
		return -1;
	int load = -1;
	if (fscanf(f, "%d", &load) != 1)
		load = -1;
	fclose(f);
	return load;
}

static const char *BackendName(int backend) {
	switch (backend) {
	case 0: return "OpenGL";
	case 1: return "D3D9";
	case 2: return "D3D11";
	case 3: return "Vulkan";
	default: return "?";
	}
}

static void ResetExtraCounters() {
	jitBlocksCompiled = jitBlocksDestroyed = jitCacheClears = 0;
	for (int i = 0; i < INV_SRC_COUNT; i++) {
		invCount[i] = 0.0;
		invMs[i] = 0.0;
	}
	invHashCount = 0.0;
	primSkin = primMorph = 0.0;
	vtypeChanges = decoderMisses = 0;
	vtypesSeen.clear();
	f30Delays = vblankWaits = 0;
	f30DelayUs = 0.0;
}

static double ThreadCpuMs(int clock) {
#ifndef _WIN32
	timespec ts;
	if (clock_gettime((clockid_t)clock, &ts) == 0)
		return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
#endif
	return -1.0;
}

static double EmuCpuMs() {
#ifndef _WIN32
	return ThreadCpuMs((int)CLOCK_THREAD_CPUTIME_ID);
#else
	return -1.0;
#endif
}

static double ElapsedMs(Clock::time_point from, Clock::time_point to) {
	return std::chrono::duration<double, std::milli>(to - from).count();
}

// Reads a frequency from sysfs and converts it to MHz
static unsigned int ReadFreqMHz(const char *path, unsigned int divider) {
	FILE *f = fopen(path, "r");
	if (!f)
		return 0;
	unsigned long long value = 0;
	if (fscanf(f, "%llu", &value) != 1)
		value = 0;
	fclose(f);
	return (unsigned int)(value / divider);
}

static void ResetBaseline(Clock::time_point now) {
	intervalStart = now;
	hostFrames = vblanks = actualFlips = skippedFrames = 0;
	minFrameAcc = avgFrameAcc = maxFrameAcc = 0.0f;
	frameTimeCount = 0;
	emuCpuStartMs = EmuCpuMs();
	rendClockAtStart = g_renderClock.load(std::memory_order_relaxed);
	rendCpuStartMs = rendClockAtStart != -1 ? ThreadCpuMs(rendClockAtStart) : -1.0;
	g_presentNs.store(0, std::memory_order_relaxed);
	g_presentMaxNs.store(0, std::memory_order_relaxed);
	g_presentCount.store(0, std::memory_order_relaxed);
	g_syncWaitNs.store(0, std::memory_order_relaxed);
	g_audioUnderruns.store(0, std::memory_order_relaxed);
	for (double &acc : gpuStatAcc)
		acc = 0.0;
	gpuStatFrames = 0;
	ResetExtraCounters();
}

// TEMPORARY diagnostics: average ms per host frame of one profiler column over the last frames.
static float ProfColumnMs(const ProfColumn &col, int frames) {
#ifdef USE_PROFILER
	const int numCats = Profiler_GetNumCategories();
	const int numThreads = Profiler_GetNumThreads();
	double sum = 0.0;
	for (int c = 0; c < numCats; c++) {
		const char *name = Profiler_GetCategoryName(c);
		if (!name)
			continue;
		bool match = false;
		for (const char *want : col.names) {
			if (want && strcmp(name, want) == 0)
				match = true;
		}
		if (!match)
			continue;
		for (int t = 0; t < numThreads; t++) {
			// Called at the start of NativeFrame, before PROFILE_END_FRAME: the newest entry (framesAgo 0)
			// is the host frame that just finished.
			for (int i = 0; i < frames; i++)
				sum += Profiler_GetHistoryEntry(c, t, i);
		}
	}
	return (float)(sum * 1000.0 / std::max(frames, 1));
#else
	return 0.0f;
#endif
}

// TEMPORARY diagnostics: all profiled time, ms per host frame.
static float ProfTotalMs(int frames) {
#ifdef USE_PROFILER
	const int numCats = Profiler_GetNumCategories();
	const int numThreads = Profiler_GetNumThreads();
	double sum = 0.0;
	for (int c = 0; c < numCats; c++) {
		for (int t = 0; t < numThreads; t++) {
			for (int i = 0; i < frames; i++)
				sum += Profiler_GetHistoryEntry(c, t, i);
		}
	}
	return (float)(sum * 1000.0 / std::max(frames, 1));
#else
	return 0.0f;
#endif
}

// TEMPORARY diagnostics: one line per second to DIAG_LOG_PATH.
static int EnvInt(const char *name) {
	const char *v = getenv(name);
	return v ? atoi(v) : 0;
}

static void WriteDiagLog(float fps, float speed, float presAvg, float presMax, float syncMs, double intervalSec) {
	if (!diagLogTried) {
		diagLogTried = true;
		diagLog = fopen(DIAG_LOG_PATH, "w");
		if (diagLog) {
			diagStart = Clock::now();
			fprintf(diagLog, "# DavPSP diagnostics. Times in ms. GPU stats, profiler columns, iv*, *ms, skin, morph are per host frame.\n");
			fprintf(diagLog, "# Per second: f30dly vbw jblk jinv jclr vdmiss. vfmt: vertex formats seen in the second. f30: 0 off, 1 flip cap only, 2 cheat from game ini, 3 cheat from cheat.db, 4 game's own 30 FPS mode (CPU clock 222 MHz).\n");
			fprintf(diagLog, "# fdec/fpipe/ftex/fstate/fdraw: parts of the Vulkan flush (decode, rest of texture+pipeline, ApplyTexture, state key+shaders+pipeline lookup, uniforms+draw); ftex and fstate include the software path; flush is what is left. Details: %s\n", DETAIL_LOG_PATH);
			fprintf(diagLog, "%7s %6s %6s %8s %8s %6s %7s %6s %7s %8s %8s %7s %5s %6s %6s %7s %6s %6s %6s %5s %5s %5s %4s %5s %6s %6s %6s",
				"time_s", "fps", "speed%", "frm_avg", "frm_max",
				"emu%", "emu_ms", "rend%", "rend_ms",
				"pres_avg", "pres_max", "sync_ms", "skip",
				"draws", "flush", "verts", "texdec", "texhsh", "texinv",
				"upld", "rdbk", "brdbk", "fbo", "undrn",
				"cpuMHz", "gpuMHz", "dmcMHz");
			for (const ProfColumn &col : profColumns)
				fprintf(diagLog, " %6s", col.header);
			fprintf(diagLog, " %6s %6s", "other", "prof");
			fprintf(diagLog, " %6s %3s %6s %6s %5s %5s %5s %5s %5s %5s %5s %5s %5s %5s %5s %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s %5s %6s %6s %6s %6s %6s\n",
				"pspMHz", "f30", "f30dly", "f30us", "vbw",
				"gpu%", "socC", "gpuC", "c0%", "c1%", "c2%", "c3%",
				"jblk", "jinv", "jclr",
				"ivdc", "ivrp", "ivbt", "ivcp", "ivpgf", "ivoth", "ivhash",
				"dcms", "rpms", "btms", "cpms",
				"vfmt", "skin", "morph", "vdmiss", "own%", "oth%");
		}
	}
	if (!diagLog)
		return;

	// Mark which game the following lines belong to.
	std::string game = g_paramSFO.GetValueString("DISC_ID") + " " + g_paramSFO.GetValueString("TITLE");
	if (game != lastLoggedGame) {
		lastLoggedGame = game;
		fprintf(diagLog, "# game: %s\n", game.c_str());
		fprintf(diagLog, "# config: build=%s backend=%s res=%dx cpucore=%d cpuclock=%d iotiming=%d force30=%d cheats=%d multithread=%d frameskip=%d autoframeskip=%d skipbuffer=%d depthraster=%d inflight=%d hotpc=%d backjump=%d fwdjump=%d diagoff=%d astretch=%d stallasync=%d bloomhack=%d uberfs=%d ubervs=%d clutskip=%d hwlines=%d depthdiscard=%d stallinl=%u sysdiag=%d hazard=%d stalldecode=%d rtcspin=%d ovlprobe=%d fasttrig=%d\n",
			PPSSPP_GIT_VERSION, BackendName(g_Config.iGPUBackend), g_Config.iInternalResolution, g_Config.iCpuCore, g_Config.iLockedCPUSpeed,
			g_Config.iIOTimingMethod, (int)g_Config.bForce30FPS, (int)g_Config.bEnableCheats, (int)g_Config.bRenderMultiThreading,
			g_Config.iFrameSkip, (int)g_Config.bAutoFrameSkip, (int)g_Config.bSkipBufferEffects, g_Config.iDepthRasterMode,
			g_Config.iInflightFrames, (int)hotPcEnabled,
			getenv("DAVPSP_JIT_BACKJUMP") ? atoi(getenv("DAVPSP_JIT_BACKJUMP")) : 0, getenv("DAVPSP_JIT_FWDJUMP") ? atoi(getenv("DAVPSP_JIT_FWDJUMP")) : 0,
			getenv("DAVPSP_DIAGOFF") ? atoi(getenv("DAVPSP_DIAGOFF")) : 0, g_Config.bAudioStretch ? 1 : 0, GeWorker::StallAsyncMode(),
			g_Config.iBloomHack, (int)g_Config.bUberShaderFragment, (int)g_Config.bUberShaderVertex,
			EnvInt("DAVPSP_CLUTSKIP"), (getenv("DAVPSP_HWLINES") && atoi(getenv("DAVPSP_HWLINES")) == 0) ? 0 : 1, EnvInt("DAVPSP_DEPTHDISCARD"), GeWorker::StallInlineMaxBytes(), (getenv("DAVPSP_SYSDIAG") && atoi(getenv("DAVPSP_SYSDIAG")) == 0) ? 0 : 1, hazardOn ? 1 : 0, EnvInt("DAVPSP_STALLDECODE"), getenv("DAVPSP_RTCSPIN") ? atoi(getenv("DAVPSP_RTCSPIN")) : 20, ovlProbeOn ? 1 : 0, VfpuFastTrigEnabled() ? 1 : 0);
		if (FILE *f = DetailLog())
			fprintf(f, "# game: %s\n", game.c_str());
	}

	const double t = std::chrono::duration<double>(Clock::now() - diagStart).count();
	const float gf = (float)std::max(gpuStatFrames, 1u);
	fprintf(diagLog, "%7.1f %6.1f %6.1f %8.2f %8.2f %6.1f %7.2f %6.1f %7.2f %8.2f %8.2f %7.2f %5u %6.0f %6.0f %7.0f %6.1f %6.1f %6.1f %5.1f %5.1f %5.1f %4.1f %5u %6u %6u %6u",
		t, fps, speed, avgFrameTime, maxFrameTime,
		emuCpuUsage, emuCpuTime, rendCpuUsage, rendCpuTime,
		presAvg, presMax, syncMs, skippedFrames,
		gpuStatAcc[GS_DRAWS] / gf, gpuStatAcc[GS_FLUSHES] / gf, gpuStatAcc[GS_VERTS] / gf,
		gpuStatAcc[GS_TEXDECODE] / gf, gpuStatAcc[GS_TEXHASH] / gf, gpuStatAcc[GS_TEXINVAL] / gf,
		gpuStatAcc[GS_UPLOADS] / gf, gpuStatAcc[GS_READBACKS] / gf, gpuStatAcc[GS_BLOCKREADBACKS] / gf,
		gpuStatAcc[GS_FBOS] / gf, g_audioUnderruns.load(std::memory_order_relaxed),
		ReadFreqMHz(CPU_FREQ_PATH, 1000), ReadFreqMHz(GPU_FREQ_PATH, 1000000), ReadFreqMHz(DMC_FREQ_PATH, 1000000));

	// The profiler keeps 128 frames of history; only the frames of this interval are summed.
	const int frames = std::min((int)hostFrames, 126);
	float listed = 0.0f;
	for (const ProfColumn &col : profColumns) {
		const float ms = ProfColumnMs(col, frames);
		listed += ms;
		fprintf(diagLog, " %6.2f", ms);
	}
	const float total = ProfTotalMs(frames);
	fprintf(diagLog, " %6.2f %6.2f", std::max(total - listed, 0.0f), total);

	// TEMPORARY diagnostics: extra columns
	const double secs = std::max(intervalSec, 0.001);
	if (socZone == -2)
		socZone = FindThermalZone("soc-thermal");
	if (gpuZone == -2)
		gpuZone = FindThermalZone("gpu-thermal");
	float coreBusy[MAX_CORES];
	ReadCoreBusy(coreBusy);
	const float ownCpu = ReadOwnCpu(secs);
	float coreSum = 0.0f;
	bool coreKnown = true;
	for (int i = 0; i < MAX_CORES; i++) {
		if (coreBusy[i] < 0.0f)
			coreKnown = false;
		coreSum += coreBusy[i];
	}
	const float otherCpu = (coreKnown && ownCpu >= 0.0f) ? std::max(coreSum - ownCpu, 0.0f) : -1.0f;
	const int f30 = g_Config.bForce30FPS ? force30CheatState : 0;
	fprintf(diagLog, " %6d %3d %6.1f %6.0f %5.1f %5d %5.1f %5.1f %5.1f %5.1f %5.1f %5.1f %5.0f %5.0f %5.0f %6.2f %6.2f %6.2f %6.2f %6.2f %6.2f %6.2f %6.2f %6.2f %6.2f %6.2f %5d %6.1f %6.1f %6.1f %6.1f %6.1f\n",
		CoreTiming::GetClockFrequencyHz() / 1000000, f30, f30Delays / secs, f30Delays ? f30DelayUs / f30Delays : 0.0, vblankWaits / secs,
		ReadGpuLoad(), ReadZoneTemp(socZone), ReadZoneTemp(gpuZone), coreBusy[0], coreBusy[1], coreBusy[2], coreBusy[3],
		jitBlocksCompiled / secs, jitBlocksDestroyed / secs, jitCacheClears / secs,
		invCount[INV_SRC_DCACHE] / gf, invCount[INV_SRC_REPLACE] / gf, invCount[INV_SRC_BLOCKXFER] / gf, invCount[INV_SRC_GECOPY] / gf,
		invCount[INV_SRC_PGF] / gf, invCount[INV_SRC_OTHER] / gf, invHashCount / gf,
		invMs[INV_SRC_DCACHE] / gf, invMs[INV_SRC_REPLACE] / gf, invMs[INV_SRC_BLOCKXFER] / gf, invMs[INV_SRC_GECOPY] / gf,
		(int)vtypesSeen.size(), primSkin / gf, primMorph / gf, decoderMisses / secs, ownCpu, otherCpu);
	fflush(diagLog);

	if (FILE *f = DetailLog()) {
		const double t = LogTime();
		GeWorker::Barrier("stats");  // the GE counters below are written by the GE thread
		WriteHleAndInterp(f, t, secs);
		WriteGeStats(f, t, secs);
		WriteHazard(f, t, secs);
		WriteOvl(f, t, secs);
		WriteRtc(f, t, secs);
		WriteJit(f, t, secs);
		WriteGpuSteps(f, t, secs);
		WriteGeBarriers(f, t, secs);
		WriteDrawStates(f, t, secs);  // TEMPORARY diagnostics (drawst lines)
		WriteHotPc(f, t);
		WriteHotGe(f, t);
		fflush(f);
	}
}

void OnVblank() {
	vblanks++;
}

// TEMPORARY diagnostics hooks
void OnSyscall(const HLEFunction *func, double seconds) {
	HleTally &tally = hleTally[func];
	tally.count++;
	tally.seconds += seconds;
}

void CountedInterpret(Memory::Opcode op) {
	const char *name = MIPSGetName(op);
	InterpSlot *curSlot = &interpSlots[0];  // replaced by the op's own slot below (a full table keeps timing in slot 0)
	// Open addressing on the (static) name pointer.
	uint32_t slot = (uint32_t)(((uintptr_t)name >> 3) * 2654435761u) % INTERP_SLOTS;
	for (int probe = 0; probe < INTERP_SLOTS; probe++) {
		InterpSlot &s = interpSlots[slot];
		if (s.name == name || !s.name) {
			s.name = name;
			s.count++;
			curSlot = &s;
			const u32 *ctrl = currentMIPS->vfpuCtrl;
			if (ctrl[VFPU_CTRL_SPREFIX] != 0xE4 || ctrl[VFPU_CTRL_TPREFIX] != 0xE4 || ctrl[VFPU_CTRL_DPREFIX] != 0)
				s.prefixed++;
			break;
		}
		slot = (slot + 1) % INTERP_SLOTS;
	}
	interpTotal++;
	MIPSInterpretFunc func = MIPSGetInterpretFunc(op);
	if (func) {
		const unsigned long long start = InterpTicks();
		func(op);
		const unsigned long long used = InterpTicks() - start;
		curSlot->ticks += used;
		interpTotalTicks += used;
	}
}

// ---- JIT compile / invalidation detail (jit lines) ----
static std::unordered_map<uint32_t, unsigned int> jitAddrInterval;  // guest address -> compiles this interval
static std::unordered_map<uint32_t, unsigned int> jitAddrRun;       // guest address -> compiles this run
static unsigned int jitRecompiles;                                   // compiles of an address already compiled this run
static double jitCompileMs;
struct JitInvCaller {
	unsigned int calls, blocks;
};
static std::unordered_map<uintptr_t, JitInvCaller> jitInvCallers;
static thread_local uintptr_t jitInvCaller = 0;

void OnJitBlockCompiled(uint32_t guestAddr) {
	jitBlocksCompiled++;
	jitBlocksTotal++;
	jitAddrInterval[guestAddr]++;
	if (jitAddrRun[guestAddr]++ > 0)
		jitRecompiles++;
}

void OnJitInvalidateBegin(uintptr_t caller) {
	jitInvCaller = caller;
	jitInvCallers[caller].calls++;
}

void OnJitInvalidateEnd() {
	jitInvCaller = 0;
}

void OnJitCompileTime(double ms) {
	jitCompileMs += ms;
}

static void WriteJit(FILE *f, double t, double s) {
	unsigned int compiles = 0;
	for (const auto &it : jitAddrInterval)
		compiles += it.second;
	fprintf(f, "%7.1f %-6s %4s %9.0f %9.2f %6.1f  %-8s addrs/s=%.0f blocks_run=%zu\n", t, "jit", "=", compiles / s, jitCompileMs / s,
		compiles ? jitRecompiles * 100.0 / compiles : 0.0, "compiles", jitAddrInterval.size() / s, jitAddrRun.size());
	std::vector<std::pair<uint32_t, unsigned int>> addrs(jitAddrInterval.begin(), jitAddrInterval.end());
	std::sort(addrs.begin(), addrs.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
	for (int i = 0; i < (int)addrs.size() && i < 6; i++) {
		const std::string name = g_symbolMap ? g_symbolMap->GetLabelString(g_symbolMap->GetFunctionStart(addrs[i].first)) : std::string();
		fprintf(f, "%7.1f %-6s %4d %9.0f %9s %6s  %08x run=%u %s\n", t, "jitadr", i + 1, addrs[i].second / s, "-", "-", addrs[i].first,
			jitAddrRun[addrs[i].first], name.c_str());
	}
	std::vector<std::pair<uintptr_t, JitInvCaller>> inv(jitInvCallers.begin(), jitInvCallers.end());
	std::sort(inv.begin(), inv.end(), [](const auto &a, const auto &b) { return a.second.blocks != b.second.blocks ? a.second.blocks > b.second.blocks : a.second.calls > b.second.calls; });
	for (int i = 0; i < (int)inv.size() && i < 6; i++) {
		bool libc = false;
		const std::string name = NativeName(inv[i].first, &libc);
		fprintf(f, "%7.1f %-6s %4d %9.0f %9s %6s  blocks/s=%.0f %s\n", t, "jitinv", i + 1, inv[i].second.calls / s, "-", "-",
			inv[i].second.blocks / s, name.c_str());
	}
	jitAddrInterval.clear();
	jitInvCallers.clear();
	jitRecompiles = 0;
	jitCompileMs = 0.0;
}

void OnJitBlockDestroyed() {
	jitBlocksDestroyed++;
	if (jitInvCaller)
		jitInvCallers[jitInvCaller].blocks++;
}

void OnJitCacheClear() {
	jitCacheClears++;
	jitClearGen++;
}

InvSourceScope::InvSourceScope(InvSource src) : prev_(invCurrent), start_(time_now_d()) {
	invCurrent = src;
}

InvSourceScope::~InvSourceScope() {
	invMs[invCurrent] += (time_now_d() - start_) * 1000.0;
	invCurrent = prev_;
}

void OnTexInvalidated() {
	invCount[invCurrent] += 1.0;
}

void OnTexContentChanged() {
	invHashCount += 1.0;
}

void OnPrimSubmitted(uint32_t vertType, bool skinInDecode) {
	if ((vertType & GE_VTYPE_WEIGHT_MASK) != 0 && skinInDecode)
		primSkin += 1.0;
	if ((vertType & GE_VTYPE_MORPHCOUNT_MASK) != 0)
		primMorph += 1.0;
	if (vertType != lastVtype) {
		lastVtype = vertType;
		vtypeChanges++;
		if (std::find(vtypesSeen.begin(), vtypesSeen.end(), vertType) == vtypesSeen.end())
			vtypesSeen.push_back(vertType);
	}
}

void OnVertexDecoderMiss() {
	decoderMisses++;
}

void OnForce30Delay(int64_t us) {
	f30Delays++;
	f30DelayUs += (double)us;
}

void OnVblankWait(int count) {
	vblankWaits += (unsigned int)std::max(count, 0);
}

void SetForce30CheatState(int state) {
	force30CheatState = state;
}

void Mark() {
	markCount++;
	if (diagLog) {
		fprintf(diagLog, "# mark %d at %.1f\n", markCount, LogTime());
		fflush(diagLog);
	}
	if (FILE *f = DetailLog()) {
		fprintf(f, "# mark %d at %.1f\n", markCount, diagLog ? LogTime() : 0.0);
		fflush(f);
	}
	char msg[32];
	snprintf(msg, sizeof(msg), "Scene mark %d", markCount);
	g_OSD.Show(OSDType::MESSAGE_INFO, msg, 1.0f);
}

void OnActualFlip() {
	lastFlipUs.store((int64_t)(time_now_d() * 1e6), std::memory_order_release);  // hang report
	const Clock::time_point now = Clock::now();
	actualFlips++;
	if (haveLastFlip) {
		const float ms = (float)ElapsedMs(lastFlip, now);
		minFrameAcc = frameTimeCount == 0 ? ms : std::min(minFrameAcc, ms);
		maxFrameAcc = std::max(maxFrameAcc, ms);
		avgFrameAcc += ms;
		frameTimeCount++;
	}
	lastFlip = now;
	haveLastFlip = true;
}

void OnSkippedFrame() {
	skippedFrames++;
}

void OnGpuStats(const GPUStatistics &stats) {
	gpuStatAcc[GS_DRAWS] += stats.numDrawCalls;
	gpuStatAcc[GS_FLUSHES] += stats.numFlushes;
	gpuStatAcc[GS_VERTS] += stats.numVertsSubmitted;
	gpuStatAcc[GS_TEXDECODE] += stats.numTexturesDecoded;
	gpuStatAcc[GS_TEXHASH] += stats.numTexturesHashed;
	gpuStatAcc[GS_TEXINVAL] += stats.numTextureInvalidations;
	gpuStatAcc[GS_UPLOADS] += stats.numUploads;
	gpuStatAcc[GS_READBACKS] += stats.numReadbacks;
	gpuStatAcc[GS_BLOCKREADBACKS] += stats.numBlockingReadbacks;
	gpuStatAcc[GS_FBOS] += stats.numFBOsCreated;
	gpuStatFrames++;
}

void OnHostFrame() {
	const Clock::time_point now = Clock::now();
	if (!PSP_IsInited()) {
		// Back in the menus: start fresh when the next game runs.
		started = false;
		haveLastFlip = false;
		return;
	}
	if (!started) {
		ResetBaseline(now);
		started = true;
		haveLastHostFrame = false;
		StartHotPc();
		return;
	}
	hostFrames++;

	// TEMPORARY diagnostics: hitch records
	if (haveLastHostFrame) {
		const double frameMs = ElapsedMs(lastHostFrame, now);
		hitchTexCount = texBuildCount.exchange(0, std::memory_order_relaxed);
		hitchTexPixels = texBuildPixels.exchange(0, std::memory_order_relaxed);
		hitchTexNs = texBuildNs.exchange(0, std::memory_order_relaxed);
		hitchTexMaxNs = texBuildMaxNs.exchange(0, std::memory_order_relaxed);
		hitchTexFormats = texBuildFormats.exchange(0, std::memory_order_relaxed);
		hitchCreateNs = g_texCreateNs.exchange(0, std::memory_order_relaxed);
		hitchPushNs = g_texPushNs.exchange(0, std::memory_order_relaxed);
		hitchDecodeNs = g_texDecodeNs.exchange(0, std::memory_order_relaxed);
		hitchVmaBlocks = g_vmaBlocks.exchange(0, std::memory_order_relaxed);
		hitchVmaBytes = g_vmaBlockBytes.exchange(0, std::memory_order_relaxed);
		secTexCount += hitchTexCount;
		secTexNs += hitchTexNs;
		secCreateNs += hitchCreateNs;
		secPushNs += hitchPushNs;
		secDecodeNs += hitchDecodeNs;
		secVmaBlocks += hitchVmaBlocks;
		secVmaBytes += hitchVmaBytes;
		const double barrierMs = GeWorker::TakeFrameBarrierMs();
		if (frameMs > HITCH_MS && frameMs > 2.0 * lastIntervalHostFrameMs)
			WriteHitch(frameMs, barrierMs);
	}
	lastHostFrame = now;
	haveLastHostFrame = true;
	jitBlocksAtHostFrame = jitBlocksTotal;

	const double intervalMs = ElapsedMs(intervalStart, now);
	if (intervalMs < UPDATE_INTERVAL_MS)
		return;
	lastIntervalHostFrameMs = intervalMs / std::max(hostFrames, 1u);

	const double emuNowMs = EmuCpuMs();
	const int rendClock = g_renderClock.load(std::memory_order_relaxed);
	// Emulation thread restarted (CPU time went backwards) or the render thread changed: start a new interval.
	if (emuNowMs < emuCpuStartMs || rendClock != rendClockAtStart) {
		ResetBaseline(now);
		return;
	}

	// Frame times between game frames sent to the screen
	if (frameTimeCount > 0) {
		minFrameTime = minFrameAcc;
		avgFrameTime = avgFrameAcc / (float)frameTimeCount;
		maxFrameTime = maxFrameAcc;
	} else {
		minFrameTime = avgFrameTime = maxFrameTime = 0.0f;
	}

	// Emulation thread CPU usage, time per emulated vblank
	const double emuDeltaMs = emuNowMs - emuCpuStartMs;
	emuCpuUsage = (float)(emuDeltaMs / intervalMs * 100.0);
	emuCpuTime = (float)(emuDeltaMs / std::max(vblanks, 1u));

	// Render thread CPU usage, time per presented frame
	const unsigned int presents = g_presentCount.load(std::memory_order_relaxed);
	const double rendNowMs = rendClock != -1 ? ThreadCpuMs(rendClock) : -1.0;
	if (rendClock != -1 && rendNowMs >= 0.0 && rendCpuStartMs >= 0.0 && rendNowMs >= rendCpuStartMs) {
		const double rendDeltaMs = rendNowMs - rendCpuStartMs;
		rendCpuUsage = (float)(rendDeltaMs / intervalMs * 100.0);
		rendCpuTime = (float)(rendDeltaMs / std::max(presents > 0 ? presents : hostFrames, 1u));
	} else {
		rendCpuUsage = -1.0f;
		rendCpuTime = 0.0f;
	}

	// TEMPORARY diagnostics
	const double intervalSec = intervalMs / 1000.0;
	const float fps = (float)(actualFlips / intervalSec);
	const float speed = (float)(vblanks / intervalSec / PSP_VBLANKS_PER_SEC * 100.0);
	const float presAvg = (float)((double)g_presentNs.load(std::memory_order_relaxed) / 1000000.0 / std::max(presents, 1u));
	const float presMax = (float)((double)g_presentMaxNs.load(std::memory_order_relaxed) / 1000000.0);
	const float syncMs = (float)((double)g_syncWaitNs.load(std::memory_order_relaxed) / 1000000.0 / std::max(hostFrames, 1u));
	WriteDiagLog(fps, speed, presAvg, presMax, syncMs, intervalSec);

	ResetBaseline(now);
}

float GetMinFrameTime() { return minFrameTime; }
float GetAvgFrameTime() { return avgFrameTime; }
float GetMaxFrameTime() { return maxFrameTime; }
float GetEmuCpuUsage() { return emuCpuUsage; }
float GetEmuCpuTime() { return emuCpuTime; }
float GetRendCpuUsage() { return rendCpuUsage; }
float GetRendCpuTime() { return rendCpuTime; }

}  // namespace perf
