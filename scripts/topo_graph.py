import json
import heapq
import numpy as np
import time
import os
from collections import deque
from typing import Dict

import faiss
import torch
from scipy.spatial.transform import Rotation
from skimage.io import imread, imsave
from opr.pipelines.registration import PointcloudRegistrationPipeline, RansacGlobalRegistrationPipeline, Feature2DGlobalRegistrationPipeline
from opr.datasets.augmentations import DefaultHM3DImageTransform
from local_grid import load_local_grid, load_legacy_grid_png
from utils import get_rel_pose, normalize, apply_pose_shift
from memory_profiler import profile

class TopologicalGraph():
    def __init__(self,
                 place_recognition_index,
                 inline_registration_model,
                 inline_registration_score_threshold=0.5,
                 grid_resolution=0.1,
                 grid_radius=18.0,
                 max_grid_range=8.0):
        self.vertices = []
        self.adj_lists = []
        self.index = place_recognition_index
        self.inline_registration_pipeline = inline_registration_model
        self.inline_registration_score_threshold = inline_registration_score_threshold
        self.grid_resolution = grid_resolution
        self.grid_radius = grid_radius
        self.max_grid_range = max_grid_range
        self.device = torch.device('cuda:0')
        self.metric_consistent_tracking = False
        self.metric_edge_max_residual = 2.0
        self.metric_edge_max_yaw = np.deg2rad(10.0)
        self.metric_edge_max_distance = None
        self.metric_edge_reject_count = 0
        self.metric_edge_accept_count = 0

    def normalize(self, angle):
        while angle < -np.pi:
            angle += 2 * np.pi
        while angle > np.pi:
            angle -= 2 * np.pi
        return angle

    def load_from_json(self, input_path):
        fin = open(os.path.join(input_path, 'graph.json'), 'r')
        j = json.load(fin)
        fin.close()
        self.vertices = j['vertices']
        self.adj_lists = j['edges']
        for i in range(len(self.vertices)):
            subdir_path = os.path.join(input_path, str(i))
            legacy_png_path = os.path.join(input_path, '{}_grid.png'.format(i))
            legacy_npz_path = os.path.join(input_path, '{}_grid.npz'.format(i))
            if os.path.isdir(subdir_path) and os.path.exists(os.path.join(subdir_path, 'metadata.yaml')):
                self.vertices[i]['grid'] = load_local_grid(subdir_path)
            elif os.path.exists(legacy_png_path):
                self.vertices[i]['grid'] = load_legacy_grid_png(
                    legacy_png_path,
                    resolution=self.grid_resolution,
                    radius=self.grid_radius,
                    max_range=self.max_grid_range,
                )
            elif os.path.exists(legacy_npz_path):
                occupancy = np.load(legacy_npz_path)['arr_0']
                import tempfile
                tmp_path = os.path.join(tempfile.gettempdir(), f'legacy_grid_{i}.png')
                imsave(tmp_path, occupancy.astype(np.uint8))
                self.vertices[i]['grid'] = load_legacy_grid_png(
                    tmp_path,
                    resolution=self.grid_resolution,
                    radius=self.grid_radius,
                    max_range=self.max_grid_range,
                )
            else:
                raise FileNotFoundError(
                    f'No grid found for vertex {i} in {input_path} '
                    f'(tried {subdir_path}, {legacy_png_path}, {legacy_npz_path})'
                )
            #img_front = imread(os.path.join(input_path, '{}_img_front.png'.format(i)))
            #self.vertices[i]['img_front'] = img_front
            #img_back = imread(os.path.join(input_path, '{}_img_back.png'.format(i)))
            #self.vertices[i]['img_back'] = img_back
            self.index.add(np.array(self.vertices[i]['descriptor'])[np.newaxis, :])

    #@profile
    def add_vertex(self, global_pose_for_visualization, descriptor=None, grid=None):
        x, y, theta = global_pose_for_visualization
        print('\n\n\n Add new vertex ({}, {}, {}) with idx {} \n\n\n'.format(x, y, theta, len(self.vertices)))
        if grid is not None:
            self.adj_lists.append([])
            vertex_dict = {
                'pose_for_visualization': [x, y, theta],
                'grid': grid.copy(),
                'descriptor': descriptor
            }
            self.vertices.append(vertex_dict)
            #print('Descriptor shape:', descriptor.shape)
            self.index.add(descriptor)
        return len(self.vertices) - 1

    def get_transform_to_vertex(self, vertex_id, grid):
        print('Trying to match to vertex {}'.format(vertex_id))
        cand_grid = self.vertices[vertex_id]['grid']
        cand_grid_tensor = torch.Tensor(cand_grid.layers['occupancy']).to(self.device)
        ref_grid_tensor = torch.Tensor(grid.layers['occupancy']).to(self.device)
        start_time = time.time()
        transform, score = self.inline_registration_pipeline.infer(
            ref_grid_tensor,
            grid.layers.get('semantic', []),
            cand_grid_tensor,
            cand_grid.layers.get('semantic', []),
            verbose=False)
        print('Transform:', transform)
        print('Matching time:', time.time() - start_time)
        print('Score:', score)
        if transform is not None and score is not None and score > self.inline_registration_score_threshold:
            tf_matrix = cand_grid.get_tf_matrix_xy(*transform)
            x = tf_matrix[0, 3]
            y = tf_matrix[1, 3]
            _, __, theta = Rotation.from_matrix(tf_matrix[:3, :3]).as_rotvec()
            return x, y, theta
        return None, None, None

    def inverse_transform(self, x, y, theta):
        x_inv = -x * np.cos(theta) - y * np.sin(theta)
        y_inv = x * np.sin(theta) - y * np.cos(theta)
        theta_inv = -theta
        return [x_inv, y_inv, theta_inv]

    def global_relative_pose(self, i, j):
        """Return vertex j in vertex i coordinates from their global poses."""
        return get_rel_pose(*self.vertices[i]['pose_for_visualization'],
                            *self.vertices[j]['pose_for_visualization'])

    def metric_edge_status(self, i, j, edge_pose):
        """Validate an edge against immutable map vertex poses.

        Returns (valid, canonical_pose, position_residual, yaw_residual,
        global_distance). The canonical pose is used after validation so small
        stored edge noise cannot accumulate over a sequence of transitions.
        """
        expected = self.global_relative_pose(i, j)
        pos_residual = float(np.hypot(edge_pose[0] - expected[0],
                                      edge_pose[1] - expected[1]))
        yaw_residual = abs(normalize(float(edge_pose[2] - expected[2])))
        pi = self.vertices[i]['pose_for_visualization']
        pj = self.vertices[j]['pose_for_visualization']
        global_distance = float(np.hypot(pj[0] - pi[0], pj[1] - pi[1]))
        distance_limit = self.metric_edge_max_distance
        valid = (pos_residual <= self.metric_edge_max_residual and
                 yaw_residual <= self.metric_edge_max_yaw and
                 (distance_limit is None or global_distance <= distance_limit))
        return valid, expected, pos_residual, yaw_residual, global_distance

    def edge_pose_for_tracking(self, i, j, edge_pose):
        """Return trusted edge transform when metric tracking is enabled."""
        if not self.metric_consistent_tracking:
            return edge_pose
        valid, expected, pos_residual, yaw_residual, global_distance = \
            self.metric_edge_status(i, j, edge_pose)
        if valid:
            self.metric_edge_accept_count += 1
            return expected
        self.metric_edge_reject_count += 1
        print('Reject metric-inconsistent edge {}->{}: xy={:.3f}m yaw={:.2f}deg global={:.3f}m'.format(
            i, j, pos_residual, np.rad2deg(yaw_residual), global_distance))
        return None
    
    def add_edge(self, i, j, x, y, theta):
        if i == j:
            return False
        if j in [x[0] for x in self.adj_lists[i]]:
            return False
        edge_pose = [float(x), float(y), float(theta)]
        if self.metric_consistent_tracking:
            valid, _, pos_residual, yaw_residual, global_distance = \
                self.metric_edge_status(i, j, edge_pose)
            if not valid:
                self.metric_edge_reject_count += 1
                print('Reject new metric-inconsistent edge {}->{}: xy={:.3f}m yaw={:.2f}deg global={:.3f}m'.format(
                    i, j, pos_residual, np.rad2deg(yaw_residual), global_distance))
                return False
            self.metric_edge_accept_count += 1
            edge_pose = self.global_relative_pose(i, j)
        xi, yi, _ = self.vertices[i]['pose_for_visualization']
        xj, yj, _ = self.vertices[j]['pose_for_visualization']
        print('\nAdd edge from ({}, {}) to ({}, {}) with rel pose ({}, {}, {})\n'.format(xi, yi, xj, yj, *edge_pose))
        self.adj_lists[i].append((int(j), edge_pose))
        self.adj_lists[j].append((int(i), self.inverse_transform(*edge_pose)))
        return True

    def get_vertex(self, vertex_id):
        return self.vertices[vertex_id]

    def has_edge(self, u, v):
        for x, rel_pose in self.adj_lists[u]:
            if x == v:
                return True
        return False

    def get_edge(self, u, v):
        for x, rel_pose in self.adj_lists[u]:
            if x == v:
                return rel_pose
        return None

    def get_edges_from(self, u):
        return self.adj_lists[u]

    def get_path_with_length(self, u, v):
        # Initialize distances and previous nodes dictionaries
        start_time = time.time()
        distances = [float('inf')] * len(self.adj_lists)
        prev_nodes = [None] * len(self.adj_lists)
        # Set distance to start node as 0
        distances[u] = 0
        # Create priority queue with initial element (distance to start node, start node)
        heap = [(0, u)]
        # Run Dijkstra's algorithm
        while heap:
            # Pop node with lowest distance from heap
            current_distance, current_node = heapq.heappop(heap)
            if current_node == v:
                path = [current_node]
                cur = current_node
                while cur != u:
                    cur = prev_nodes[cur]
                    path.append(cur)
                path = path[::-1]
                #print('Path planning time:', time.time() - start_time)
                return path, distances[v]
            # If current node has already been visited, skip it
            if current_distance > distances[current_node]:
                continue
            # For each neighbour of current node
            for neighbour, pose in self.adj_lists[current_node]:
                tracked_pose = self.edge_pose_for_tracking(current_node, neighbour, pose)
                if tracked_pose is None:
                    continue
                weight = np.sqrt(tracked_pose[0] ** 2 + tracked_pose[1] ** 2)
                # Calculate tentative distance to neighbour through current node
                tentative_distance = current_distance + weight
                # Update distance and previous node if tentative distance is better than current distance
                if tentative_distance < distances[neighbour]:
                    distances[neighbour] = tentative_distance
                    prev_nodes[neighbour] = current_node
                    # Add neighbour to heap with updated distance
                    heapq.heappush(heap, (tentative_distance, neighbour))
        #print('Path planning time:', time.time() - start_time)
        return None, float('inf')

    def save_to_json(self, output_path):
        print('Start saving graph...')
        if not os.path.exists(output_path):
            os.mkdir(output_path)
        self.vertices = list(self.vertices)
        vertices_to_save = []
        for i in range(len(self.vertices)):
            vertex_dict = self.vertices[i]
            vertex_dict['grid'].save(os.path.join(output_path, str(i)))
            x, y, theta = vertex_dict['pose_for_visualization']
            descriptor = vertex_dict['descriptor']
            descriptor = np.array(descriptor)
            if descriptor.ndim == 2:
                descriptor = descriptor[0]
            vertices_to_save.append({'pose_for_visualization': (x, y, theta), 'descriptor': [float(x) for x in list(descriptor)]})
        j = {'vertices': vertices_to_save, 'edges': self.adj_lists}
        fout = open(os.path.join(output_path, 'graph.json'), 'w')
        json.dump(j, fout)
        fout.close()
        print('Done!')
