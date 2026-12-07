// Ultra-lightweight category profiler with history.

#include <mutex>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <atomic>
#if defined(__linux__)
#include <pthread.h>
#endif

#include "ppsspp_config.h"

#include "Common/Render/DrawBuffer.h"

#include "Common/TimeUtil.h"
#include "Common/Profiler/Profiler.h"
#include "Common/Log.h"

#define MAX_CATEGORIES 64 // Can be any number, represents max profiled names.
#define MAX_DEPTH 16      // Can be any number, represents max nesting depth of profiled names.
#if PPSSPP_PLATFORM(IOS) && defined(__IPHONE_OS_VERSION_MIN_REQUIRED) && __IPHONE_OS_VERSION_MIN_REQUIRED < __IPHONE_9_0
// iOS did not support C++ thread_local before iOS 9
#define MAX_THREADS 1     // Can be any number, represents concurrent threads calling the profiler.
#else
#define MAX_THREADS 16    // DavPSP: 16 (was 8). At 8, every GE thread sample had no profiler category; the profth log line shows slots in use.
#endif
#define HISTORY_SIZE 128 // Must be power of 2

#ifndef _DEBUG
// If the compiler can collapse identical strings, we don't even need the strcmp.
#define UNIFIED_CONST_STR
#endif

// DavPSP diagnostics: read the ARM64 generic timer directly instead of clock_gettime (time_now_d),
// which was a large part of the profiler's own cost on the R36S. Only differences are used.
#if defined(__aarch64__)
static double ReadProfilerInvFreq() {
	uint64_t freq;
	asm volatile("mrs %0, cntfrq_el0" : "=r"(freq));
	return freq ? 1.0 / (double)freq : 0.0;
}
static const double g_profilerInvFreq = ReadProfilerInvFreq();
static inline double profiler_now() {
	uint64_t ticks;
	asm volatile("mrs %0, cntvct_el0" : "=r"(ticks));
	return (double)ticks * g_profilerInvFreq;
}
#else
static inline double profiler_now() {
	return time_now_d();
}
#endif

struct Category {
	const char *name;
};

struct CategoryFrame {
	CategoryFrame() {
		memset(time_taken, 0, sizeof(time_taken));
		memset(count, 0, sizeof(count));
	}
	float time_taken[MAX_CATEGORIES];
	int count[MAX_CATEGORIES];
};

struct Profiler {
	int historyPos;
	int depth[MAX_THREADS];
	int parentCategory[MAX_THREADS][MAX_DEPTH];
	double eventStart[MAX_THREADS][MAX_CATEGORIES];
	double curFrameStart;
};

static Profiler profiler;
static Category categories[MAX_CATEGORIES];
static std::mutex categoriesLock;
static int threadIdAfterLast = 0;
static std::mutex threadsLock;
static CategoryFrame *history;
// DavPSP diagnostics: threads that found no free slot. They are not profiled (enter returns -1 at once, no lock).
static std::atomic<unsigned int> profilerThreadOverflows{ 0 };
// DavPSP diagnostics: name of the thread holding each slot, for the profth log line.
static char profilerThreadNames[MAX_THREADS][16];
// DavPSP: the last slot is kept for the GE thread (Profiler_ClaimReservedSlot); set once it has been claimed.
static bool profilerReservedClaimed;
// DavPSP diagnostics: DAVPSP_DIAGOFF=1 turns the profiler off (enter returns -1 at once), to measure speed without it.
static bool profilerOff;

#if MAX_THREADS > 1
thread_local int profilerThreadId = -1;
#else
static int profilerThreadId = 0;
#endif

void internal_profiler_init() {
	memset(&profiler, 0, sizeof(profiler));
#if MAX_THREADS == 1
	threadIdAfterLast = 1;
#endif
	for (int i = 0; i < MAX_THREADS; i++) {
		for (int j = 0; j < MAX_DEPTH; j++) {
			profiler.parentCategory[i][j] = -1;
		}
	}
	history = new CategoryFrame[HISTORY_SIZE * MAX_THREADS];
	const char *diagOff = getenv("DAVPSP_DIAGOFF");
	profilerOff = diagOff && strcmp(diagOff, "1") == 0;
}

void Profiler_GetThreadStats(int *used, unsigned int *overflows) {
	*used = threadIdAfterLast + (profilerReservedClaimed ? 1 : 0);
	*overflows = profilerThreadOverflows.load(std::memory_order_relaxed);
}

// DavPSP: names the slot after the calling thread. threadsLock held.
static void StoreThreadName(int thread_id) {
	char *name = profilerThreadNames[thread_id];
	name[0] = '\0';
#if defined(__linux__)
	pthread_getname_np(pthread_self(), name, sizeof(profilerThreadNames[0]));
#endif
	if (!name[0])
		strcpy(name, "?");
	for (char *c = name; *c; c++) {
		if (*c == ' ')
			*c = '_';
	}
}

// Returns the calling thread's slot, or -2 when it has none. DavPSP: a thread that finds no free slot is marked once
// and is then not profiled; it no longer takes the lock on every call or writes into another thread's slot.
static int internal_profiler_find_thread() {
	int thread_id = profilerThreadId;
	if (thread_id != -1) {
		return thread_id;
	}

	std::lock_guard<std::mutex> guard(threadsLock);
	if (threadIdAfterLast < MAX_THREADS - 1) {
		thread_id = threadIdAfterLast++;
		profilerThreadId = thread_id;
		StoreThreadName(thread_id);
		return thread_id;
	}

	profilerThreadId = -2;
	profilerThreadOverflows++;  // DavPSP diagnostics
	return -2;
}

void Profiler_ClaimReservedSlot() {
#if MAX_THREADS > 1
	if (profilerOff || profilerThreadId != -1)
		return;
	std::lock_guard<std::mutex> guard(threadsLock);
	const int thread_id = MAX_THREADS - 1;
	profiler.depth[thread_id] = 0;
	for (int j = 0; j < MAX_DEPTH; j++)
		profiler.parentCategory[thread_id][j] = -1;
	for (int c = 0; c < MAX_CATEGORIES; c++)
		profiler.eventStart[thread_id][c] = 0.0;
	profilerThreadId = thread_id;
	StoreThreadName(thread_id);
	profilerReservedClaimed = true;
#endif
}

const char *Profiler_GetThreadName(int thread_id) {
	if (thread_id < 0 || thread_id >= MAX_THREADS)
		return "";
	return profilerThreadNames[thread_id];
}

int Profiler_GetCurrentCategory() {
	const int thread_id = profilerThreadId;
	if (thread_id < 0 || thread_id >= MAX_THREADS)
		return -1;
	const int d = profiler.depth[thread_id];
	if (d <= 0 || d >= MAX_DEPTH)
		return -1;
	return profiler.parentCategory[thread_id][d];
}

int internal_profiler_find_cat(const char *category_name, bool create_missing) {
	int i;
	for (i = 0; i < MAX_CATEGORIES; i++) {
		const char *catname = categories[i].name;
		if (!catname)
			break;
#ifdef UNIFIED_CONST_STR
		if (catname == category_name) {
#else
		if (!strcmp(catname, category_name)) {
#endif
			return i;
		}
	}

	if (i < MAX_CATEGORIES && category_name && create_missing) {
		std::lock_guard<std::mutex> guard(categoriesLock);
		int race_check = internal_profiler_find_cat(category_name, false);
		if (race_check == -1)
			categories[i].name = category_name;
		return i;
	}

	return -1;
}

// Suspend, also used to prepare for leaving.
static void internal_profiler_suspend(int thread_id, int category, double now) {
	double diff = now - profiler.eventStart[thread_id][category];
	history[MAX_THREADS * profiler.historyPos + thread_id].time_taken[category] += (float)diff;
	profiler.eventStart[thread_id][category] = 0.0;
}

// Resume, also used as part of entering.
static void internal_profiler_resume(int thread_id, int category, double now) {
	profiler.eventStart[thread_id][category] = now;
}

int internal_profiler_enter(const char *category_name, int *out_thread_id) {
	return internal_profiler_enter_cat(internal_profiler_find_cat(category_name, true), out_thread_id);
}

int internal_profiler_enter_cat(int category, int *out_thread_id) {
	if (profilerOff) {
		*out_thread_id = 0;
		return -1;
	}
	int thread_id = internal_profiler_find_thread();
	if (thread_id < 0) {
		*out_thread_id = 0;
		return -1;
	}
	if (category == -1 || !history) {
		return category;
	}

	int &depth = profiler.depth[thread_id];
	if (profiler.eventStart[thread_id][category] == 0.0f) {
		double now = profiler_now();
		int parent = profiler.parentCategory[thread_id][depth];
		// Temporarily suspend the parent on entering a child.
		if (parent != -1) {
			internal_profiler_suspend(thread_id, parent, now);
		}
		internal_profiler_resume(thread_id, category, now);
	} else {
		DEBUG_LOG(Log::System, "profiler: recursive enter (%i - %s)", category, categories[category].name);
	}

	depth++;
	profiler.parentCategory[thread_id][depth] = category;

	*out_thread_id = thread_id;
	return category;
}

void internal_profiler_leave(int thread_id, int category) {
	if (category == -1 || !history) {
		return;
	}

	int &depth = profiler.depth[thread_id];
	if (category < 0 || category >= MAX_CATEGORIES) {
		ERROR_LOG(Log::System, "Bad category index %d", category);
		depth--;
		return;
	}

	double now = profiler_now();

	depth--;
	_assert_msg_(depth >= 0, "Profiler enter/leave mismatch!");

	int parent = profiler.parentCategory[thread_id][depth];
	// When there's recursion, we don't suspend or resume.
	if (parent != category) {
		internal_profiler_suspend(thread_id, category, now);
		history[MAX_THREADS * profiler.historyPos + thread_id].count[category]++;

		if (parent != -1) {
			// Resume tracking the parent.
			internal_profiler_resume(thread_id, parent, now);
		}
	}
}

void internal_profiler_end_frame() {
	int thread_id = internal_profiler_find_thread();
	if (thread_id >= 0)
		_assert_msg_(profiler.depth[thread_id] == 0, "Can't be inside a profiler scope at end of frame!");
	profiler.curFrameStart = profiler_now();
	profiler.historyPos++;
	profiler.historyPos &= (HISTORY_SIZE - 1);
	memset(&history[MAX_THREADS * profiler.historyPos], 0, sizeof(CategoryFrame) * MAX_THREADS);
}

const char *Profiler_GetCategoryName(int i) {
	return i >= 0 ? categories[i].name : "N/A";
}

int Profiler_GetHistoryLength() {
	return HISTORY_SIZE;
}

int Profiler_GetNumCategories() {
	for (int i = 0; i < MAX_CATEGORIES; i++) {
		if (!categories[i].name)
			return i;
	}
	return 0;
}

int Profiler_GetNumThreads() {
	return profilerReservedClaimed ? MAX_THREADS : threadIdAfterLast;
}

void Profiler_GetSlowestThreads(int *data, int count) {
	int numCategories = Profiler_GetNumCategories();
	for (int i = 0; i < HISTORY_SIZE; i++) {
		int x = i - count + profiler.historyPos + 1;
		while (x < 0)
			x += HISTORY_SIZE;
		while (x >= HISTORY_SIZE)
			x -= HISTORY_SIZE;

		float slowestTime = 0.0f;
		data[i] = 0;
		for (int thread = 0; thread < threadIdAfterLast; ++thread) {
			float sum = 0.0f;
			for (int c = 0; c < numCategories; ++c) {
				sum += history[MAX_THREADS * x + thread].time_taken[c];
			}
			if (sum > slowestTime) {
				slowestTime = sum;
				data[i] = thread;
			}
		}
	}
}

void Profiler_GetSlowestHistory(int category, int *slowestThreads, float *data, int count) {
	for (int i = 0; i < HISTORY_SIZE; i++) {
		int x = i - count + profiler.historyPos + 1;
		while (x < 0)
			x += HISTORY_SIZE;
		while (x >= HISTORY_SIZE)
			x -= HISTORY_SIZE;

		int thread = slowestThreads[i];
		data[i] = history[MAX_THREADS * x + thread].time_taken[category];
	}
}

float Profiler_GetHistoryEntry(int category, int thread, int framesAgo) {
	int x = profiler.historyPos - framesAgo;
	while (x < 0)
		x += HISTORY_SIZE;
	return history[MAX_THREADS * x + thread].time_taken[category];
}

void Profiler_GetHistory(int category, int thread, float *data, int count) {
	for (int i = 0; i < HISTORY_SIZE; i++) {
		int x = i - count + profiler.historyPos + 1;
		while (x < 0)
			x += HISTORY_SIZE;
		while (x >= HISTORY_SIZE)
			x -= HISTORY_SIZE;
		data[i] = history[MAX_THREADS * x + thread].time_taken[category];
	}
}
