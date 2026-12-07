#pragma once

#include <cstdint>

// DavPSP diagnostics branch: profiler on for the Frame profile overlay and the diag log.
#define USE_PROFILER

#ifdef USE_PROFILER

class DrawBuffer;

void internal_profiler_init();
void internal_profiler_end_frame();

int internal_profiler_enter(const char *category_name, int *thread_id);  // Returns the category number.
int internal_profiler_find_cat(const char *category_name, bool create_missing);
int internal_profiler_enter_cat(int category, int *thread_id);  // Same as internal_profiler_enter, category already looked up.
void internal_profiler_leave(int thread_id, int category);

const char *Profiler_GetCategoryName(int i);
int Profiler_GetNumCategories();
int Profiler_GetHistoryLength();
int Profiler_GetNumThreads();
void Profiler_GetSlowestThreads(int *data, int count);
void Profiler_GetSlowestHistory(int category, int *slowestThreads, float *data, int count);
void Profiler_GetHistory(int category, int thread, float *data, int count);
// One history value: framesAgo 0 is the newest entry (the same one Profiler_GetHistory puts at data[count - 1]).
float Profiler_GetHistoryEntry(int category, int thread, int framesAgo);
// DavPSP diagnostics: the category open on the calling thread right now, or -1. Safe in a signal handler on that thread.
int Profiler_GetCurrentCategory();
// DavPSP diagnostics: profiler thread slots in use, and threads that found no free slot (not profiled).
void Profiler_GetThreadStats(int *used, unsigned int *overflows);
// DavPSP: the calling thread takes the slot kept for it (the last one). Called by the GE thread at start.
void Profiler_ClaimReservedSlot();
// DavPSP diagnostics: name of the thread that took a slot ("" when unused).
const char *Profiler_GetThreadName(int thread_id);

class ProfileThis {
public:
	ProfileThis(const char *category) {
		cat_ = internal_profiler_enter(category, &thread_);
	}
	// Call site caches its category number, skipping the linear category search on every enter.
	// The name pointer is checked so a call site that passes different names still gets the right category.
	ProfileThis(const char *category, int *cache) {
		int cat = *cache;
		if (cat < 0 || Profiler_GetCategoryName(cat) != category) {
			cat = internal_profiler_find_cat(category, true);
			*cache = cat;
		}
		cat_ = internal_profiler_enter_cat(cat, &thread_);
	}
	~ProfileThis() {
		internal_profiler_leave(thread_, cat_);
	}
private:
	int cat_;
	int thread_;
};

#define PROFILE_INIT() internal_profiler_init();
#define PROFILE_THIS_SCOPE(cat) static int _profile_cat_cache = -1; ProfileThis _profile_scoped(cat, &_profile_cat_cache);
#define PROFILE_END_FRAME() internal_profiler_end_frame();

#else

#define PROFILE_INIT()
#define PROFILE_THIS_SCOPE(cat)
#define PROFILE_END_FRAME()

#endif
