# Public registration components

The evaluations use local registration cores. Their outputs are not presented as results from complete published odometry systems.

| Implementation | Revision | Role |
|---|---|---|
| [small_gicp](https://github.com/koide3/small_gicp) | `2c6c7831bc1f5ada2ee5300027fe7d7aee66827d` | GICP and VGICP |
| [X-ICP](https://github.com/leggedrobotics/perfectlyconstrained) | `0fbe4175ea205a271f85287abfd8048e5f7dd32a` | Equality-constrained registration |
| [MAD-ICP](https://github.com/rvp-group/mad-icp) | `cb47d832164a9404b1ffa3a48e1777c579287c81` | Registration core with target/query trees |
| [GenZ-ICP](https://github.com/cocel-postech/genz-icp) | `b19b2455e9b1272a68990969271685af54126b0d` | Adaptive planar/nonplanar registration core |

Upstream source code and licenses remain with their respective repositories. Install the Python bindings from the listed revisions in the evaluation environment. MAD-ICP requires its constructor to initialize `num_threads_` from the `num_threads` argument, rather than from itself. GenZ-ICP requires `<cstdint>` in `Metrics.cpp` with GCC 13. Neither compatibility correction changes the registration objective.

## X-ICP standalone adapter

The adapter uses libpointmatcher built from the listed X-ICP revision. The supplied standalone patch removes ROS frontend dependencies from that build. Its dependencies include Ceres 2.1.0, libnabo `0ce6ecbf1d845b9e1238f8e845a74a50cec04432`, qpmad `11602ec9f87a62a97ba8318ebd81da6646f3c631`, and message_logger `1ea41e4829580848c005b437068d0a1f68f7bdcf`.

```bash
cmake -S third_party/perfectlyconstrained_wrapper \
  -B third_party/build/perfectlyconstrained-wrapper \
  -DPC_SOURCE_ROOT=/path/to/perfectlyconstrained/libpointmatcher \
  -DPC_INSTALL_ROOT="$PWD/third_party/install/perfectlyconstrained"
cmake --build third_party/build/perfectlyconstrained-wrapper -j2
```

The default layout places the executable at `third_party/build/perfectlyconstrained-wrapper/pair_register` and its shared libraries under `third_party/install/perfectlyconstrained/lib`. `LADREG_XICP_ROOT` may point to another directory with the same layout. The equality-constrained configuration is supplied under `perfectlyconstrained_wrapper/configs`.

The tested Python version list does not replace the pinned native source revisions above. Build those components from the specified commits when reproducing the comparisons. The supplied MAD-ICP and GenZ-ICP patches contain the stated compatibility corrections.
