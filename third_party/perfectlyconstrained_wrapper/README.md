# X-ICP source-target adapter

This adapter exposes the public `leggedrobotics/perfectlyconstrained`
implementation at commit `0fbe4175ea205a271f85287abfd8048e5f7dd32a` through
the common pairwise interface. It reads float64 XYZ arrays and a `4 x 4`
source-to-target initialization and writes the estimated transformation.
The accompanying configuration applies 20-neighbour normal estimation because
the pairwise protocol supplies raw XYZ measurements rather than normals from a
SLAM front end.

Build requirements are specified in [`../README.md`](../README.md). The upstream
software remains subject to its original license.
