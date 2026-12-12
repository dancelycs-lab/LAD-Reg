import numpy as np
import open3d as o3d


def preprocess(points, config):
    ranges = np.linalg.norm(points, axis=1)
    pcd = o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(
            points[(ranges >= config["min_range"]) & (ranges <= config["max_range"])]
        )
    )
    pcd = pcd.voxel_down_sample(config["voxel_size"])
    if len(pcd.points) < 20:
        raise ValueError("Too few points after preprocessing")
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(config["normal_knn"]))
    return pcd


