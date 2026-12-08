# DavPSP Changelog

Changes since forking PPSSPP v1.20.4.

## Performance

- GE commands run on their own thread, in parallel with the CPU emulation (Vulkan, enabled with `DAVPSP_GE_THREAD=1`)
- Faster framebuffer rebinds when a pass returns to the same framebuffer
- Texture cache hashes unreliable textures at most once per frame unless invalidated
- Texture cache invalidation no longer walks every cached texture
- ARM64 JIT compiles more VFPU instructions instead of falling back to the interpreter:
  - vf2i variants, vsge/vslt, ll
  - svl.q/svr.q, vscmp, prefixed vsge/vslt
  - vsin, vcos, vexp2, vlog2, vasin called directly
  - vh2f/vf2h

## Display

- Vulkan output on rotated panels (portrait panels in landscape housings)
- Fixed clipping with 270° rotation
- Fixed window size on handhelds
- Fullscreen by default
- Mouse cursor hidden

## Audio

- Audio time-stretch: underruns stretch the audio instead of crackling
- Audio no longer muted on secondary instances

## Video

- Fixed FMV stutter

## Cheats

- Download cheats button (CWCheat-Database-Plus), with progress
- Downloaded cheats imported automatically
- Cheats imported from the database on first launch of a game with none
- HTTPS downloads on Linux

## Settings

- Force 30 FPS option, also applied by cheats named for 30 FPS
- Gran Turismo Force 30 FPS uses the game's own 222 MHz mode
- Defaults:
  - Vulkan
  - 1x resolution
  - Force 30 FPS on
  - Cheats on
  - Auto frameskip on
  - Depth rasterization off
  - IO timing: host
  - Anisotropic filtering off
  - Replace textures off
  - Spline quality: low
  - Skip GPU readback: mode 1
  - Nickname: DAVPSP

## Controls

- Built-in R36S controls:
  - Select + combos for pause, save state and load state
  - Unthrottle not mapped
- Built-in controller database for RK3326 handhelds

## Changes

- Renamed to DavPSP (binary, window title, file outputs), credited as based on PPSSPP
- Config folder: ~/.config/davpsp
- Save-state folder: PSP/DAVPSP_STATE
