# dynamic-lod

Level of detail within one mesh, as an experiment on
[game-toolkit](https://github.com/sunsided/game-toolkit): the parts of a Triceratops skeleton near
the camera are drawn in full detail, its far end from coarse triangles, and the transitions have
no cracks.

**[Try it in the browser](https://sunsided.github.io/dynamic-lod/)** (needs WebGPU, downloads 30 MB).

It follows [game-toolkit-vulkanizer](https://github.com/sunsided/game-toolkit-vulkanizer), which
picks a level of detail per object and culls on the GPU.

![The skull from close by](docs/skull.png)

From the side, with the detail held for a camera in front of the skull, then for one behind the
tail. Small triangles are yellow and red, large ones purple and blue:

![Triangle sizes for a camera at the skull](docs/sizes-skull.png)

![Triangle sizes for a camera at the tail](docs/sizes-tail.png)

## Running it

```sh
cargo run --release                                     # or: task run
cargo run --release -- --place tail --edges             # start somewhere else
cargo run --release -- --place whole --hold skull --sizes
trunk serve --release                                   # in the browser, or: task web
```

- **Mouse:** drag to turn, right-drag to move, scroll to zoom. Esc quits.
- **Allowed error:** how many pixels a simplified surface may be off. At large values the
  simplification becomes visible.
- **Each part / All like nearest:** detail by each part's own distance, or the detail of the
  nearest part everywhere, like a classic LOD chain.
- **Leave out:** the three kinds of culling, with the triangles that each drops. The overview shows
  them dark.
- **Hold detail while I move:** keeps the choice of triangles, so you can look at it from elsewhere.

## How it works

The inspiration is Aliens vs. Predator (2010), which tessellated its aliens on the GPU. WebGPU has no
tessellation stage, so this goes the other way, as Nanite does: start with all the detail and take
it away.

1. **Build** (`ClusterLod::build`, with meshopt's `clusterlod`): cut the mesh into clusters of up to
   128 triangles, merge neighbouring ones into groups, simplify each group with its border locked,
   cut the result into clusters again, and repeat until about a hundred triangles are left. This
   takes seconds, so `task bake` does it and the mesh file holds the result. The app loads it in
   0.2 s.
2. **Select** (`ClusterLod::select`, on the CPU, every frame): project each cluster's simplification
   error onto the screen. Draw the clusters whose own error is small enough while that of their next
   coarser version is not. Both sides of a transition test the same numbers, so they always agree and
   the surface stays closed. A test checks that for many cameras and thresholds.
3. **Cull** (`ClusterLod::cull`, on the CPU): drop clusters outside the view or facing away.
4. **Cull again** (`renderer/occlusion.rs`, on the GPU): draw the clusters that were visible in the
   last frame, build a depth pyramid from them, test all clusters against it, and draw the visible
   ones that are still missing. The test uses the depth of the current frame, so nothing pops up
   late. `task check-culling` checks that culling changes no pixel.
5. **Draw** (`shaders/clusters.wgsl`): one instance per cluster. The vertex shader fetches the
   triangles itself, so no optional GPU features are needed.

A switch between two versions of a group is instant. Below about 1 px you can't see it; with a larger
allowed error, parts pop.

## What culling saves

GPU time on an RTX 3050 Laptop at 1440 × 900, without the overview, measured once with timestamp
queries that are not part of the app:

| View | No culling | Outside and facing away | All three |
|---|---|---|---|
| Skull, 0.5 px | 4.8 ms, 591 k triangles | 4.6 ms, 557 k | 5.2 ms, 434 k |
| Tail, 0.5 px | 3.1 ms, 559 k | 2.4 ms, 189 k | 2.9 ms, 156 k |
| Horn, 0.5 px | 3.9 ms, 976 k | 2.0 ms, 82 k | 2.6 ms, 80 k |
| Skull, 0.1 px | 7.9 ms, 2.10 M | 7.6 ms, 1.92 M | 6.9 ms, 1.22 M |

Occlusion culling has a fixed cost, mostly for the depth pyramid. A skeleton hides little of itself,
so that cost pays off only with many triangles.

## The mesh

`assets/triceratops.mesh` comes from the Smithsonian's CC0 scan, see
[assets/README.md](assets/README.md). The skull got more than half of the 3 million triangles.
`task bake SKULL=3000000 REST=2000000` makes a finer one from the 0.9 GB original. The index buffer
of the hierarchy must fit the 128 MiB that WebGPU guarantees, which allows about 5 million triangles.

## Licence

EUPL-1.2 (see `LICENSE`) for the code, CC0 for the mesh. The depth pyramid is adapted from
[vulkanizer](https://github.com/milkru/vulkanizer) by way of
[game-toolkit-vulkanizer](https://github.com/sunsided/game-toolkit-vulkanizer), under the MIT licence (see `LICENSE-vulkanizer`).
