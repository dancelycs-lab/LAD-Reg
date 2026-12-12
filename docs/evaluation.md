# Reproducing the evaluations

Run the commands from the repository root in a Python 3.11 environment.

~~~bash
python -m pip install -r requirements-tested.txt
python -m pip install -e .
~~~

Install the public comparison components and their compatibility patches as described in [third_party/README.md](../third_party/README.md). Keep datasets and upstream checkouts outside this repository. Use a fresh output directory for each configuration.

The experiments measure pairwise registration with a common supplied motion prediction. Covariance-aware controls receive the same full covariance. Fallback predictions remain included in the reported statistics.

## 3DMatch fragments

Use the eight standard test scenes, with each scene's cloud_bin_*.ply files and its sibling evaluation directory containing gt.log under the dataset root. The full protocol uses 1,623 reference pairs with 0.03 m input voxels. Motion disturbances use 0.5° and 0.0375 m component standard deviations in the nominal condition and 2° and 0.15 m in the strong condition. The covariance-understatement condition shares the strong perturbation and scales the covariance by 0.01.

~~~bash
python scripts/evaluate_3dmatch.py --data-root /path/to/3DMatch --output outputs/indoor
python scripts/summarize_indoor.py --results outputs/indoor --output outputs/indoor_summary
python scripts/analyze_indoor.py --trials outputs/indoor_summary/all_trials.csv \
  --data-root /path/to/3DMatch --output outputs/indoor_analysis
~~~

The analysis writes per-scene comparisons, scene-bootstrap intervals, and reference-pose conditioning strata. For the supplementary population excluding the 80 design pairs, repeat the evaluator with **--population non_design** and summarize it separately. Parallel processes may share an output directory if they have distinct shard indices and use the same shard count and configuration.

For the fixed 128-pair normal-filter and cross-region-stop factorial ablation:

~~~bash
python scripts/evaluate_3dmatch.py --data-root /path/to/3DMatch \
  --population factorial --output outputs/factorial
python scripts/summarize_indoor.py --results outputs/factorial --output outputs/factorial_summary
python scripts/analyze_indoor.py --trials outputs/factorial_summary/all_trials.csv \
  --factorial --output outputs/factorial_analysis
~~~

CSV method IDs **ladreg**, **unadjusted**, and **single_scale** denote LAD-Reg, the matched unadjusted estimator, and the single-scale spatial estimator. The **original** method ID denotes the spectral-fusion control. Successful indoor registration requires RTE below 0.10 m and RRE below 5°.

## TRaIL-Odom trajectories

Use BikeTunnel1, BikeTunnel2, Park1, Park2, Airfield1, and Airfield2. The sensor root contains the ROS 2 sequences. The reference root contains the matching ROS 1 reference bags and tf_static. The predictor derives relative motion and covariance from Doppler and gyroscope measurements.

~~~bash
python -m pip install -e '.[bags]'
for sequence in BikeTunnel1 BikeTunnel2 Park1 Park2 Airfield1 Airfield2; do
  python scripts/extract_robot_sequence.py --sequence "$sequence" \
    --sensor-root /path/to/TRaIL-Odom-ros2 --reference-root /path/to/TRaIL-Odom \
    --output "measurements/$sequence"
  python scripts/predict_doppler_motion.py --measurements "measurements/$sequence" \
    --output "outputs/robot/$sequence"
  python scripts/evaluate_robot_sequence.py --measurements "measurements/$sequence" \
    --output "outputs/robot/$sequence" --genz-config /path/to/genz-icp/python/genz_icp/config/pretuned/kitti.yaml
  python scripts/score_robot_sequence.py --measurements "measurements/$sequence" \
    --output "outputs/robot/$sequence"
done
python scripts/summarize_robot_sequences.py --results-root outputs/robot --output outputs/robot_summary
~~~

Registration uses common scan-start motion compensation, a 1–80 m range filter, and 0.2 m input voxels. The VGICP internal grid in the trajectory runs is 0.2 m. Reference positions enter scoring only. The estimated trajectories are transferred to the Leica prism, aligned by a single rigid transform without scale fitting, and evaluated at supported reference timestamps. The table uses equal-weight means over the six sequences.

## Isaac Sim warehouse route

Generate 45 acquisitions in the Isaac Sim 5.1 Python environment. The capture directory contains poses.csv and frames/000000.npz through frames/000044.npz. Evaluate the capture in the registration environment:

~~~bash
python scripts/generate_isaac_sequence.py --output /path/to/capture
~~~

In the registration environment, run both input resolutions.

~~~bash
for voxel in 0.2 0.4; do
  python scripts/evaluate_isaac_sequence.py --capture /path/to/capture \
    --voxel-size "$voxel" --output "outputs/isaac-$voxel" \
    --genz-config /path/to/genz-icp/python/genz_icp/config/pretuned/kitti.yaml
done
~~~

The main table uses common 0.2 m input voxelization. The 0.4 m condition appears in the supplementary comparison. VGICP uses a 0.4 m internal grid for both rendered comparisons. The 44 adjacent scan pairs are evaluated under isotropic disturbance, longitudinal slip, and covariance understatement. Success requires RTE below 0.20 m and RRE below 2°. The evaluator saves pairwise results, transforms, and a condition-by-method summary.

## Controlled registration and timing summaries

The two CSV files in `benchmarks/` contain the observations needed to recompute the controlled-registration and timing statistics.

~~~bash
python scripts/summarize_auxiliary.py --output outputs/auxiliary_summary
~~~

- **controlled.csv** contains translation error (m) and rotation error (degrees) for each scene, crop, noise level, prediction condition, and estimator. The script recomputes success using the indoor thresholds. The per-pair values also underlie the controlled error distributions.
- **timing.csv** contains three timings (s) for each case and method. The script computes the median per case before aggregating by dataset and estimator.

These summaries reproduce the reported statistics from recorded measurements. Regenerating the original cropped point clouds and measuring hardware latency are outside this entry point. For separate measurements, supply **--controlled-trials** or **--runtime-measurements** with the same CSV schema.
