from plyfile import PlyData, PlyElement
import numpy as np

def storePly(path, xyz, rgb):
    """
    Save point cloud as PLY file
    
    Args:
        path: str - output file path
        xyz: (N, 3) numpy array - 3D coordinates
        rgb: (N, 3) numpy array - RGB colors (0-255 uint8)
    """
    # Define PLY structure
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
             ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
             ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    normals = np.zeros_like(xyz)
    # Convert RGB to 0-255 uint8 if needed
    if rgb.max() <= 1.0:
        rgb = (rgb * 255).astype(np.uint8)
    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))
    # Create and save
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)