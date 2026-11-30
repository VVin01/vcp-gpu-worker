# R2b baked-cache — owner push steps (prepared by Hammock, 2026-11-30)

The caches are harvested and the branch commit is prepared. Only the push
needs the owner's GitHub credentials (none exist on Hammock's VM).

## What's ready
- Caches: this folder — `inductor/` (415 files, 33.9 MB) + `triton/`
  (3,233 files, 20.7 MB), harvested from a live R3 worker on an RTX 4090
  pod (boot compile cold_start_s 107.9; synths noref/ref/refpt all ok).
- Code change: `r2b_dockerfile_readme.patch` (Dockerfile COPY lines +
  README note), applies cleanly on top of `opt/r3-timesteps-10` (7a5f17a).
- A fully prepared clone also sits at `~/workspace/gpu_worker/repo-r2b/`
  on Hammock's VM (branch `opt/r2b-baked-cache`, commit `4c8ad40`).

## On the owner's laptop (repo: C:\Users\awint\dev\vcp-gpu-worker)
```bat
git fetch origin
git checkout -b opt/r2b-baked-cache origin/opt/r3-timesteps-10
```
Then copy the `r2b_cache` folder (containing `inductor\` and `triton\`)
into the repo root, and:
```bat
git apply r2b_dockerfile_readme.patch
git add -A
git commit -m "perf(r2b): bake harvested Inductor/Triton compile caches into the image"
git push -u origin opt/r2b-baked-cache
```

## Build the image
GitHub → Actions → "Build GPU worker image" → Run workflow → branch
`opt/r2b-baked-cache`. The workflow tags the image
`ghcr.io/vvin01/vcp-gpu-worker:sha-<HEAD commit sha of that branch>`.

## Notes
- Do NOT promote production yet — gate-test the baked image on a test
  endpoint first (next phase): expect worker cold_start_s to drop from
  ~110 s toward ~25–35 s and FlashBoot restores to stop re-compiling.
- Cache keys are arch-scoped (sm_89 / RTX 4090). A40/A6000 workers miss
  the cache and compile as before — no breakage.
- Re-harvest if the torch or voxcpm pins ever change.
