import tkinter as tk
from tkinter import filedialog, messagebox, Scale, HORIZONTAL, BooleanVar, Canvas, Scrollbar
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.widgets import RectangleSelector
from skimage.morphology import skeletonize, remove_small_objects, remove_small_holes, closing, disk
from skimage import exposure
from scipy.spatial import cKDTree
import networkx as nx
import traceback
import pandas as pd
import os


# === Core Logic: Generation 3, Version 3.21 (Final - Curve Drawing) ===
class AnalysisCore_G3_21:
    def __init__(self, pixels_per_um=3.06):
        self.scale = pixels_per_um
        self.img_rgb = None
        self.gray = None
        self.roi_coords = None
        self.roi_gray = None
        self.roi_rgb = None

        self.base_mask_cache = None
        self.eraser_layer = None
        self.last_red_mask = None

        self.ignore_regions = []
        self.manual_bridges = []

    def load_image(self, path):
        img_bgr = cv2.imread(path)
        if img_bgr is None: return None
        self.img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        self.gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        self.reset_roi()
        return self.img_rgb

    def set_roi(self, x1, y1, x2, y2):
        if self.gray is None: return
        h, w = self.gray.shape
        ix1, ix2 = sorted([int(x1), int(x2)])
        iy1, iy2 = sorted([int(y1), int(y2)])
        ix1, iy1 = max(0, ix1), max(0, iy1)
        ix2, iy2 = min(w, ix2), min(h, iy2)

        if ix2 <= ix1 or iy2 <= iy1: return

        self.roi_coords = (ix1, ix2, iy1, iy2)
        self.roi_gray = self.gray[iy1:iy2, ix1:ix2]
        self.roi_rgb = self.img_rgb[iy1:iy2, ix1:ix2]

        h_roi = iy2 - iy1
        w_roi = ix2 - ix1
        self.eraser_layer = np.ones((h_roi, w_roi), dtype=np.uint8)

    def reset_roi(self):
        self.roi_coords = None
        self.roi_gray = None
        self.roi_rgb = None
        self.base_mask_cache = None
        self.eraser_layer = None
        self.last_red_mask = None
        self.ignore_regions = []
        self.manual_bridges = []

    def add_manual_bridge(self, x1, y1, x2, y2):
        self.manual_bridges.append(((y1, x1), (y2, x2)))

    def remove_last_bridge(self):
        if self.manual_bridges:
            self.manual_bridges.pop()

    def add_ignore_region(self, x1, y1, x2, y2):
        x_min, x_max = sorted([x1, x2])
        y_min, y_max = sorted([y1, y2])
        self.ignore_regions.append((x_min, y_min, x_max, y_max))

    def apply_brush_eraser(self, local_x, local_y, radius):
        if self.eraser_layer is not None:
            cv2.circle(self.eraser_layer, (int(local_x), int(local_y)), int(radius), 0, -1)

    def reset_eraser(self):
        if self.eraser_layer is not None:
            self.eraser_layer[:] = 1
        self.ignore_regions = []

    def reset_targets(self):
        self.manual_bridges = []
        self.ignore_regions = []

    def adjust_gamma(self, image, gamma=1.0):
        invGamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(image, table)

    def get_red_mask(self):
        if self.roi_rgb is None: return None
        hsv = cv2.cvtColor(self.roi_rgb, cv2.COLOR_RGB2HSV)

        mask1 = cv2.inRange(hsv, np.array([0, 30, 30]), np.array([20, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([160, 30, 30]), np.array([180, 255, 255]))
        mask = mask1 + mask2

        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        return cv2.dilate(mask, kernel_dilate, iterations=4) > 0

    def compute_base_mask(self, block_size, c_value, gamma, use_clahe, remove_red, hole_size):
        if self.roi_gray is None: return None, None
        work_img = self.adjust_gamma(self.roi_gray, gamma)

        if use_clahe:
            work_img = exposure.equalize_adapthist(work_img, clip_limit=0.03)
            work_img = (work_img * 255).astype(np.uint8)

        bs = int(block_size) if int(block_size) % 2 != 0 else int(block_size) + 1
        mask = cv2.adaptiveThreshold(work_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, max(3, bs), -c_value)

        bool_mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0

        if remove_red:
            r_mask = self.get_red_mask()
            if r_mask is not None:
                bool_mask[r_mask] = False
                self.last_red_mask = r_mask
            else:
                self.last_red_mask = None
        else:
            self.last_red_mask = None

        if self.ignore_regions and self.roi_coords:
            rx1, rx2, ry1, ry2 = self.roi_coords
            for (ix1, iy1, ix2, iy2) in self.ignore_regions:
                lx1, lx2 = max(0, int(ix1 - rx1)), min(bool_mask.shape[1], int(ix2 - rx1))
                ly1, ly2 = max(0, int(iy1 - ry1)), min(bool_mask.shape[0], int(iy2 - ry1))
                if lx1 < lx2 and ly1 < ly2: bool_mask[ly1:ly2, lx1:lx2] = False

        try:
            if np.any(bool_mask):
                bool_mask = remove_small_objects(bool_mask, min_size=int(bs / 3))
        except:
            pass

        if hole_size > 0:
            bool_mask = remove_small_holes(bool_mask, area_threshold=hole_size)

        self.base_mask_cache = bool_mask
        return bool_mask, work_img

    def get_current_display_mask(self):
        if self.base_mask_cache is None: return None
        if self.eraser_layer is not None and self.eraser_layer.shape == self.base_mask_cache.shape:
            return self.base_mask_cache & (self.eraser_layer > 0)
        return self.base_mask_cache

    def perform_analysis(self, gap_tolerance=20.0, prune_len=10):
        final_mask = self.get_current_display_mask()
        if final_mask is None or not np.any(final_mask):
            return [], 0.0, None, [], 0, [], []

        try:
            skel = skeletonize(closing(final_mask, disk(1)), method='lee')
            skel_cleaned = self.remove_small_loops(skel, max_loop_size=30)
            skel_cleaned = self.prune_skeleton(skel_cleaned, prune_len)

            num_labels, labels_im = cv2.connectedComponents(skel_cleaned.astype(np.uint8))
            if num_labels <= 1: return [], 0.0, skel_cleaned, [], 0, [], []

            components = {}
            points = np.column_stack(np.where(skel_cleaned))
            for p in points:
                components.setdefault(labels_im[p[0], p[1]], []).append(p)

            valid_components = {lb: np.array(pts) for lb, pts in components.items() if len(pts) >= 5}
            if not valid_components: return [], 0.0, skel_cleaned, [], 0, [], []

            ry1, rx1 = self.roi_coords[2], self.roi_coords[0]

            seed_label = max(valid_components, key=lambda k: len(valid_components[k]))
            final_labels = {seed_label}
            queue = [seed_label]

            while queue:
                curr_lb = queue.pop(0)
                tree = cKDTree(valid_components[curr_lb])
                for cand_lb in [l for l in valid_components if l not in final_labels]:
                    d, idx_neighbors = tree.query(valid_components[cand_lb], k=1)
                    min_d_idx = np.argmin(d)
                    min_d = d[min_d_idx]

                    should_merge = False
                    if min_d < gap_tolerance:
                        should_merge = True
                    elif self.eraser_layer is not None:
                        # Check if the gap is mainly caused by the eraser
                        p_curr = valid_components[curr_lb][idx_neighbors[min_d_idx]]
                        p_cand = valid_components[cand_lb][min_d_idx]

                        num_samples = max(3, int(min_d))
                        ys = np.linspace(p_curr[0], p_cand[0], num_samples)
                        xs = np.linspace(p_curr[1], p_cand[1], num_samples)

                        check_pts = np.column_stack((ys, xs)).astype(int)
                        h_e, w_e = self.eraser_layer.shape

                        valid_mask = (check_pts[:, 0] >= 0) & (check_pts[:, 0] < h_e) & \
                                     (check_pts[:, 1] >= 0) & (check_pts[:, 1] < w_e)
                        check_pts = check_pts[valid_mask]

                        if len(check_pts) > 0:
                            erased_vals = self.eraser_layer[check_pts[:, 0], check_pts[:, 1]]
                            if np.mean(erased_vals == 0) > 0.3:
                                if len(valid_components[cand_lb]) > min_d * 1.0:
                                    should_merge = True

                    if should_merge:
                        final_labels.add(cand_lb)
                        queue.append(cand_lb)

            bridges = []
            bridge_len = 0.0
            active_comps = list(final_labels)

            comp_graph = nx.Graph()
            for lb in final_labels:
                comp_graph.add_node(lb)

            for i, lb1 in enumerate(active_comps):
                tree1 = cKDTree(valid_components[lb1])
                for lb2 in active_comps[i + 1:]:
                    d, _ = tree1.query(valid_components[lb2], k=1)
                    min_d = np.min(d)
                    if min_d < gap_tolerance * 2:
                        comp_graph.add_edge(lb1, lb2, weight=min_d)

            if len(active_comps) > 1:
                groups = list(nx.connected_components(comp_graph.subgraph(active_comps)))
                if len(groups) > 1:
                    group_pts = []
                    for g in groups:
                        pts = []
                        for lb in g: pts.extend(valid_components[lb])
                        group_pts.append(np.array(pts))

                    n = len(group_pts)
                    g_graph = nx.Graph()
                    conns = {}
                    for i in range(n):
                        for j in range(i + 1, n):
                            t_i = cKDTree(group_pts[i])
                            d, idx = t_i.query(group_pts[j], k=1)
                            min_d, idx_j = np.min(d), np.argmin(d)
                            p1, p2 = group_pts[i][idx[idx_j]], group_pts[j][idx_j]
                            g_graph.add_edge(i, j, weight=min_d)
                            conns[(i, j)] = (p1, p2, min_d)
                            conns[(j, i)] = (p2, p1, min_d)

                    for u, v in nx.minimum_spanning_tree(g_graph).edges():
                        p1, p2, w = conns[(u, v)]
                        bridges.append((p1 + [ry1, rx1], p2 + [ry1, rx1]))
                        bridge_len += w

            paths = []
            total_len = bridge_len
            for lb in final_labels:
                pts = valid_components[lb]
                paths.append(pts + [ry1, rx1])
                total_len += self.calc_mst_len(pts)

            auto_bridges = []
            if len(active_comps) > 1:
                sub = comp_graph.subgraph(active_comps)
                for u, v, d in sub.edges(data=True):
                    if 'weight' in d:
                        t1 = cKDTree(valid_components[u])
                        dist, idx = t1.query(valid_components[v], k=1)
                        min_d = np.min(dist)
                        if min_d < gap_tolerance:
                            p1 = valid_components[u][idx[np.argmin(dist)]] + [ry1, rx1]
                            p2 = valid_components[v][np.argmin(dist)] + [ry1, rx1]
                            auto_bridges.append((p1, p2))
                            total_len += min_d

            manual_bridges = []
            for (p1, p2) in self.manual_bridges:
                manual_bridges.append((np.array(p1), np.array(p2)))
                manual_bridge_len = np.linalg.norm(np.array(p1) - np.array(p2))
                total_len += manual_bridge_len

            all_bridges = bridges + auto_bridges + manual_bridges

            return paths, total_len / self.scale, skel_cleaned, all_bridges, 0, manual_bridges, auto_bridges

        except Exception:
            traceback.print_exc()
            return [], 0.0, None, [], 0, [], []

    def remove_small_loops(self, skel, max_loop_size=30):
        if not np.any(skel):
            return skel

        try:
            pts = np.column_stack(np.where(skel))
            if len(pts) < 5:
                return skel

            G = nx.Graph()
            tree = cKDTree(pts)

            for i, j in tree.query_pairs(r=1.5):
                G.add_edge(tuple(pts[i]), tuple(pts[j]))

            try:
                cycles = nx.cycle_basis(G)
            except:
                return skel

            points_to_remove = set()
            for cycle in cycles:
                if len(cycle) <= max_loop_size:
                    cycle_pts = np.array(cycle)
                    if len(cycle_pts) > 2:
                        min_coords = cycle_pts.min(axis=0)
                        max_coords = cycle_pts.max(axis=0)
                        diameter = np.linalg.norm(max_coords - min_coords)
                        perimeter = len(cycle)
                        if diameter < perimeter * 0.5:
                            points_to_remove.update(cycle)

            clean_skel = skel.copy()
            for r, c in points_to_remove:
                clean_skel[r, c] = 0

            return clean_skel

        except Exception:
            return skel

    def prune_skeleton(self, skel, prune_len):
        if prune_len <= 0: return skel
        pts = np.column_stack(np.where(skel))
        if len(pts) < 10: return skel
        try:
            G = nx.Graph()
            t = cKDTree(pts)
            for i, j in t.query_pairs(r=1.5): G.add_edge(tuple(pts[i]), tuple(pts[j]))

            rem = set()
            for ep in [n for n, d in G.degree() if d == 1]:
                path = [ep]
                curr = ep
                while len(path) < prune_len:
                    nbs = list(G.neighbors(curr))
                    nxt = next((n for n in nbs if n not in path), None)
                    if not nxt or G.degree(nxt) > 2: break
                    path.append(nxt)
                    curr = nxt
                if len(path) < prune_len: rem.update(path)

            clean = np.zeros_like(skel)
            for r, c in pts:
                if (r, c) not in rem: clean[r, c] = 1
            return clean
        except:
            return skel

    def calc_mst_len(self, pts):
        if len(pts) < 2: return 0
        try:
            G = nx.Graph()
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    d = np.linalg.norm(pts[i] - pts[j])
                    if d < 10:
                        G.add_edge(i, j, weight=d)
            if len(G.edges()) == 0:
                return 0
            mst = nx.minimum_spanning_tree(G)
            return sum(d['weight'] for _, _, d in mst.edges(data=True))
        except:
            return 0


# === GUI Application ===
class App_G3_21:
    def __init__(self, master):
        self.root = master
        self.root.title("Sperm Analysis Tool v3.21")
        self.root.geometry("1920x1080")
        try:
            self.root.state('zoomed')
        except:
            try:
                self.root.attributes('-zoomed', True)
            except:
                pass

        self.core = AnalysisCore_G3_21()

        self.mode = "ROI"
        self.drawing = False
        self.pan_start = None
        self.eraser_points = []
        self.last_eraser_draw = 0
        self.zoom_factor = 1.0
        self.pan_offset = [0, 0]

        self.line_points = []
        self.temp_lines = []
        self.temp_circles = []
        self.last_click_time = 0

        self.bg_handle = None
        self.mask_handle = None
        self.skel_handle = None
        self.highlight_handle = None
        self.bg_cache = None

        self.current_image_path = None
        self.current_measured_length = 0.0
        self.manual_data = None

        self.build_ui()
        self.auto_load_excel()

    def build_ui(self):
        top_frame = tk.Frame(self.root, bg='#f0f0f0')
        top_frame.pack(side=tk.TOP, fill=tk.X)

        row1_frame = tk.Frame(top_frame, bg='#f0f0f0')
        row1_frame.pack(side=tk.TOP, fill=tk.X, pady=(10, 5))

        file_frame = tk.Frame(row1_frame, bg='#f0f0f0')
        file_frame.pack(side=tk.LEFT, padx=10)

        tk.Button(file_frame, text="📁 Load Image", command=self.load_image,
                  font=('Arial', 10, 'bold'), padx=15, pady=5, relief=tk.RAISED).grid(row=0, column=0, padx=3)
        tk.Button(file_frame, text="📊 Load Excel", command=self.browse_manual_file,
                  font=('Arial', 10, 'bold'), padx=15, pady=5, relief=tk.RAISED).grid(row=0, column=1, padx=3)
        tk.Button(file_frame, text="💾 Save to Excel", command=self.save_to_excel,
                  font=('Arial', 10, 'bold'), padx=15, pady=5, relief=tk.RAISED).grid(row=0, column=2, padx=3)

        mode_frame = tk.Frame(row1_frame, bg='#f0f0f0')
        mode_frame.pack(side=tk.LEFT, padx=20)

        tk.Label(mode_frame, text="Mode:", bg='#f0f0f0', font=('Arial', 10, 'bold')).grid(row=0, column=0, padx=5)
        tk.Button(mode_frame, text="📐 ROI", command=lambda: self.set_mode("ROI"),
                  font=('Arial', 9, 'bold'), width=10, relief=tk.RAISED).grid(row=0, column=1, padx=2)
        tk.Button(mode_frame, text="✏️ Draw", command=lambda: self.set_mode("DRAW_LINE"),
                  font=('Arial', 9, 'bold'), width=10, relief=tk.RAISED).grid(row=0, column=2, padx=2)
        tk.Button(mode_frame, text="🧹 Erase", command=lambda: self.set_mode("ERASE"),
                  font=('Arial', 9, 'bold'), width=10, relief=tk.RAISED).grid(row=0, column=3, padx=2)
        tk.Button(mode_frame, text="🖐️ Brush", command=lambda: self.set_mode("ERASER"),
                  font=('Arial', 9, 'bold'), width=10, relief=tk.RAISED).grid(row=0, column=4, padx=2)
        tk.Button(mode_frame, text="🖐️ Pan", command=lambda: self.set_mode("PAN"),
                  font=('Arial', 9, 'bold'), width=10, relief=tk.RAISED).grid(row=0, column=5, padx=2)

        result_frame = tk.Frame(row1_frame, bg='white', relief=tk.RIDGE, borderwidth=2)
        result_frame.pack(side=tk.RIGHT, padx=20)

        tk.Label(result_frame, text="Measurement:", bg='white',
                 font=('Arial', 10, 'bold')).pack(pady=(3, 0))

        self.txt_res = tk.Text(result_frame, height=4, width=30, font=('Arial', 11, 'bold'),
                               bg='white', fg='blue', relief=tk.FLAT, wrap=tk.WORD,
                               highlightthickness=0, borderwidth=0)
        self.txt_res.pack(padx=10, pady=(0, 5))
        self.txt_res.insert('1.0', "0.00 μm")
        self.txt_res.config(state=tk.DISABLED)

        row2_frame = tk.Frame(top_frame, bg='#f0f0f0')
        row2_frame.pack(side=tk.TOP, fill=tk.X, pady=(5, 10))

        action_frame = tk.Frame(row2_frame, bg='#f0f0f0')
        action_frame.pack(side=tk.LEFT, padx=10)

        tk.Button(action_frame, text="🔄 Reset Eraser", command=self.reset_eraser,
                  font=('Arial', 9, 'bold'), width=12, relief=tk.RAISED).grid(row=0, column=0, padx=3)
        tk.Button(action_frame, text="↩️ Undo Line", command=self.undo_line,
                  font=('Arial', 9, 'bold'), width=12, relief=tk.RAISED).grid(row=0, column=1, padx=3)
        tk.Button(action_frame, text="✂️ Clear Lines", command=self.clear_all_lines,
                  font=('Arial', 9, 'bold'), width=12, relief=tk.RAISED).grid(row=0, column=2, padx=3)
        tk.Button(action_frame, text="🔢 Calculate", command=self.run_analysis,
                  font=('Arial', 10, 'bold'), width=12, height=1, relief=tk.RAISED).grid(row=0, column=3, padx=3)
        tk.Button(action_frame, text="🔄 Reset All", command=self.reset_all,
                  font=('Arial', 9, 'bold'), width=12, relief=tk.RAISED).grid(row=0, column=4, padx=3)

        eraser_frame = tk.Frame(row2_frame, bg='#f0f0f0')
        eraser_frame.pack(side=tk.LEFT, padx=20)

        tk.Label(eraser_frame, text="Eraser Size:", bg='#f0f0f0', font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=5)
        self.sl_sz = Scale(eraser_frame, from_=5, to=100, resolution=5, orient=HORIZONTAL,
                           length=200, bg='#f0f0f0', highlightthickness=0)
        self.sl_sz.set(20)
        self.sl_sz.pack(side=tk.LEFT)

        self.help_label = tk.Label(top_frame, text="📖 Load an image to start", bg='#f0f0f0',
                                   font=('Arial', 10), fg='#555', wraplength=1400, justify=tk.LEFT)
        self.help_label.pack(side=tk.BOTTOM, pady=5, fill=tk.X, padx=20)

        content_frame = tk.Frame(self.root)
        content_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        right_panel = tk.Frame(content_frame, width=600)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, padx=5, pady=5)

        ctrl_frame = tk.Frame(right_panel, bg='#f9f9f9', relief=tk.GROOVE, borderwidth=2)
        ctrl_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=5, pady=10)

        tk.Label(ctrl_frame, text="⚙️ Parameters", bg='#f9f9f9', font=('Arial', 11, 'bold')).grid(
            row=0, column=0, columnspan=2, pady=5)

        self.sl_map = {}
        params = [
            ("Block Size", 51, 5, 101, 2),
            ("Sensitivity", 1, 0, 50, 1),
            ("Gap Tol", 23, 5, 50, 1),
            ("Pruning", 20, 0, 30, 1),
            ("Max Hole", 10, 0, 200, 10)
        ]

        for i, (name, default, from_, to, res) in enumerate(params, 1):
            tk.Label(ctrl_frame, text=name, bg='#f9f9f9', font=('Arial', 9)).grid(row=i, column=0, sticky='w', padx=5)
            sl = Scale(ctrl_frame, from_=from_, to=to, resolution=res, orient=HORIZONTAL,
                       command=self.update_full, length=250)
            sl.set(default)
            sl.grid(row=i, column=1, padx=5, pady=2)
            self.sl_map[name] = sl

        tk.Label(ctrl_frame, text="Gamma", bg='#f9f9f9', font=('Arial', 9)).grid(row=len(params) + 1, column=0,
                                                                                 sticky='w', padx=5)
        self.sl_gm = Scale(ctrl_frame, from_=0.5, to=2.5, resolution=0.1, orient=HORIZONTAL,
                           command=self.update_full, length=250)
        self.sl_gm.set(1.0)
        self.sl_gm.grid(row=len(params) + 1, column=1, padx=5, pady=2)

        self.v_cl = BooleanVar(value=False)
        self.v_nr = BooleanVar(value=True)
        tk.Checkbutton(ctrl_frame, text="Use CLAHE", variable=self.v_cl, bg='#f9f9f9',
                       command=self.update_full, font=('Arial', 9)).grid(row=len(params) + 2, column=0, columnspan=2,
                                                                         sticky='w', padx=5)
        tk.Checkbutton(ctrl_frame, text="Remove Red", variable=self.v_nr, bg='#f9f9f9',
                       command=self.update_full, font=('Arial', 9)).grid(row=len(params) + 3, column=0, columnspan=2,
                                                                         sticky='w', padx=5)

        left_panel = tk.Frame(content_frame)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        tk.Label(left_panel, text="Main View", font=('Arial', 11, 'bold')).pack()

        self.fig_m = plt.Figure(figsize=(8, 6), dpi=100)
        self.ax_m = self.fig_m.add_subplot(111)
        self.ax_m.axis('off')
        self.cvs_m = FigureCanvasTkAgg(self.fig_m, left_panel)
        self.cvs_m.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        preview_container = tk.Frame(right_panel)
        preview_container.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.zoom_label = tk.Label(preview_container,
                                   text="Preview (Zoom: 1.0x) | Scroll to zoom, click to draw curves",
                                   font=('Arial', 10, 'bold'))
        self.zoom_label.pack(side=tk.TOP, fill=tk.X)

        self.fig_p = plt.Figure(figsize=(6, 4), dpi=100)
        self.ax_p = self.fig_p.add_subplot(111)
        self.ax_p.axis('off')
        self.cvs_p = FigureCanvasTkAgg(self.fig_p, preview_container)
        self.cvs_p.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.brush = plt.Circle((0, 0), 20, color='red', fill=False, linewidth=2, visible=False)
        self.ax_p.add_artist(self.brush)

        self.selector = RectangleSelector(self.ax_m, self.on_roi, useblit=True,
                                          button=[1], minspanx=5, minspany=5, spancoords='pixels')
        self.selector.set_active(False)

        self.era_sel = RectangleSelector(self.ax_m, self.on_era_rect, useblit=True,
                                         button=[1], minspanx=5, minspany=5, spancoords='pixels')
        self.era_sel.set_active(False)

        self.cvs_m.mpl_connect('button_press_event', self.on_main_click)
        self.cvs_p.mpl_connect('button_press_event', self.on_prev_click)
        self.cvs_p.mpl_connect('motion_notify_event', self.on_prev_move)
        self.cvs_p.mpl_connect('button_release_event', self.on_prev_release)
        self.cvs_p.mpl_connect('axes_leave_event', self.on_prev_leave)
        self.cvs_p.mpl_connect('scroll_event', self.on_scroll)

    def set_mode(self, mode):
        if self.mode == "DRAW_LINE":
            self.clear_temp_drawing()

        self.mode = mode
        self.selector.set_active(mode == "ROI")
        self.era_sel.set_active(mode == "ERASE")

        if mode == "ERASER":
            self.brush.set_visible(True)
            if self.brush not in self.ax_p.artists:
                self.ax_p.add_artist(self.brush)
        else:
            self.brush.set_visible(False)

        mode_texts = {
            "ROI": "📐 Drag on main view to select ROI",
            "DRAW_LINE": "✏️ Click points on MAIN or PREVIEW to draw curves (double-click to finish, or press Undo)",
            "ERASE": "🧹 Drag red box on main view to erase area",
            "ERASER": "🖐️ Draw on preview to erase (with real-time preview)",
            "PAN": "🖐️ Drag to pan, scroll to zoom in preview"
        }
        self.help_label.config(text=mode_texts.get(mode, ""), fg='#2e7d32')
        self.cvs_p.draw_idle()

    def clear_temp_drawing(self):
        for item in self.temp_lines:
            try:
                if isinstance(item, tuple):
                    view_type, line = item
                    line.remove()
                else:
                    item.remove()
            except:
                pass
        self.temp_lines = []

        for item in self.temp_circles:
            try:
                if isinstance(item, tuple):
                    view_type, circle = item
                    circle.remove()
                else:
                    item.remove()
            except:
                pass
        self.temp_circles = []

        self.line_points = []
        self.cvs_p.draw_idle()
        self.cvs_m.draw_idle()

    def undo_line(self):
        if self.mode == "DRAW_LINE" and len(self.line_points) > 0:
            self.line_points.pop()

            removed_lines = 0
            while len(self.temp_lines) > 0 and removed_lines < 2:
                item = self.temp_lines.pop()
                try:
                    if isinstance(item, tuple):
                        view_type, line = item
                        line.remove()
                    else:
                        item.remove()
                    removed_lines += 1
                except:
                    pass

            removed_circles = 0
            while len(self.temp_circles) > 0 and removed_circles < 2:
                item = self.temp_circles.pop()
                try:
                    if isinstance(item, tuple):
                        view_type, circle = item
                        circle.remove()
                    else:
                        item.remove()
                    removed_circles += 1
                except:
                    pass

            self.cvs_p.draw_idle()
            self.cvs_m.draw_idle()

            if len(self.line_points) > 0:
                self.help_label.config(
                    text=f"↩️ Undo: {len(self.line_points)} point(s) remaining. Continue or double-click to finish.",
                    fg="orange"
                )
            else:
                self.help_label.config(
                    text="↩️ Current curve cleared. Start drawing a new curve.",
                    fg="orange"
                )
        else:
            if len(self.core.manual_bridges) > 0:
                self.core.remove_last_bridge()
                self.redraw(draw_bridges=True)
                self.help_label.config(
                    text=f"↩️ Last curve removed. {len(self.core.manual_bridges)} curve(s) remaining.",
                    fg="orange"
                )
            else:
                self.help_label.config(text="↩️ No curves to undo.", fg="red")

        self.root.after(1500, lambda: self.help_label.config(fg="#2e7d32"))

    def clear_all_lines(self):
        self.clear_temp_drawing()

        self.core.manual_bridges = []
        self.redraw(draw_bridges=True)

        self.help_label.config(text="✂️ All curves cleared.", fg="green")
        self.root.after(1500, lambda: self.help_label.config(fg="#2e7d32"))

    def reset_eraser(self):
        self.core.reset_eraser()
        self.update_full()

    def get_expected_length(self, image_path):
        if self.manual_data is None or image_path is None:
            return None

        try:
            image_id = os.path.splitext(os.path.basename(image_path))[0]

            if 'ImageID' in self.manual_data.columns:
                self.manual_data['ImageID_Str'] = self.manual_data['ImageID'].astype(str).str.strip()
                target_id = str(image_id).strip()

                row = self.manual_data[self.manual_data['ImageID_Str'] == target_id]

                if len(row) > 0 and 'Length.Manual.mm' in row.columns:
                    val = row['Length.Manual.mm'].iloc[0]
                    return float(val)
        except Exception as e:
            print(f"Error getting expected length: {e}")
            pass

        return None

    def save_to_excel(self):
        if self.current_image_path is None:
            messagebox.showwarning("No Image", "Please load an image first")
            return

        if self.current_measured_length <= 0:
            messagebox.showwarning("No Measurement", "Please calculate a measurement first")
            return

        image_id = os.path.splitext(os.path.basename(self.current_image_path))[0]

        excel_path = None
        if self.manual_data is not None:
            response = messagebox.askyesnocancel(
                "Save to Excel",
                f"ImageID: {image_id}\n"
                f"Length: {self.current_measured_length:.2f} μm\n\n"
                f"Yes = Add to existing Excel\n"
                f"No = Save to new file\n"
                f"Cancel = Don't save"
            )

            if response is None:
                return
            elif response:
                possible_paths = [
                    'manual.xlsx',
                    '../manual.xlsx',
                    os.path.join(os.path.dirname(__file__), 'manual.xlsx'),
                    os.path.expanduser('~/manual.xlsx'),
                ]

                for path in possible_paths:
                    if os.path.exists(path):
                        excel_path = path
                        break

                if excel_path is None:
                    excel_path = filedialog.asksaveasfilename(
                        title="Save Excel file",
                        defaultextension=".xlsx",
                        filetypes=[("Excel files", "*.xlsx")]
                    )
            else:
                excel_path = filedialog.asksaveasfilename(
                    title="Save Excel file",
                    defaultextension=".xlsx",
                    filetypes=[("Excel files", "*.xlsx")],
                    initialfile="manual.xlsx"
                )
        else:
            excel_path = filedialog.asksaveasfilename(
                title="Save Excel file",
                defaultextension=".xlsx",
                filetypes=[("Excel files", "*.xlsx")],
                initialfile="manual.xlsx"
            )

        if not excel_path:
            return

        try:
            if os.path.exists(excel_path):
                df = pd.read_excel(excel_path)
            else:
                df = pd.DataFrame(columns=['ImageID', 'Length.Manual.mm'])

            if 'ImageID' in df.columns:
                df['ImageID'] = df['ImageID'].astype(str)
                image_id_str = str(image_id)

                existing_idx = df[df['ImageID'] == image_id_str].index
                if len(existing_idx) > 0:
                    overwrite = messagebox.askyesno(
                        "Overwrite?",
                        f"ImageID '{image_id}' already exists.\n"
                        f"Old value: {df.loc[existing_idx[0], 'Length.Manual.mm']:.2f}\n"
                        f"New value: {self.current_measured_length:.2f}\n\n"
                        f"Overwrite?"
                    )

                    if overwrite:
                        df.loc[existing_idx[0], 'Length.Manual.mm'] = self.current_measured_length
                    else:
                        return
                else:
                    new_row = pd.DataFrame({
                        'ImageID': [image_id_str],
                        'Length.Manual.mm': [self.current_measured_length]
                    })
                    df = pd.concat([df, new_row], ignore_index=True)
            else:
                df = pd.DataFrame({
                    'ImageID': [str(image_id)],
                    'Length.Manual.mm': [self.current_measured_length]
                })

            df.to_excel(excel_path, index=False)
            self.manual_data = df

            messagebox.showinfo(
                "Success",
                f"Saved to Excel!\n\n"
                f"File: {os.path.basename(excel_path)}\n"
                f"ImageID: {image_id}\n"
                f"Length: {self.current_measured_length:.2f} μm"
            )

            self.update_result_label(measured_length=self.current_measured_length)

        except Exception as e:
            messagebox.showerror("Error", f"Failed to save to Excel:\n{e}")
            traceback.print_exc()

    def browse_manual_file(self):
        path = filedialog.askopenfilename(
            title="Select manual.xlsx file",
            filetypes=[("Excel files", "*.xlsx"), ("All files", "*.*")]
        )
        if not path:
            return

        try:
            self.manual_data = pd.read_excel(path)
            messagebox.showinfo("Success", f"Loaded {len(self.manual_data)} rows from:\n{os.path.basename(path)}")
            if self.current_image_path:
                self.update_result_label(
                    measured_length=self.current_measured_length if self.current_measured_length > 0 else None)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load Excel file:\n{e}")

    def auto_load_excel(self):
        search_paths = [
            'manual.xlsx',
            os.path.join(os.getcwd(), 'manual.xlsx'),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), 'manual.xlsx'),
            os.path.join(os.path.expanduser('~'), 'manual.xlsx'),
            os.path.join(os.path.expanduser('~'), 'Desktop', 'manual.xlsx'),
        ]

        for path in search_paths:
            if os.path.exists(path):
                try:
                    self.manual_data = pd.read_excel(path)
                    print(f"✓ Auto-loaded Excel: {path} ({len(self.manual_data)} rows)")
                    if hasattr(self, 'help_label'):
                        current_text = self.help_label.cget('text')
                        self.help_label.config(
                            text=f"✓ Excel auto-loaded ({len(self.manual_data)} rows) | {current_text}"
                        )
                    return True
                except Exception as e:
                    print(f"Failed to auto-load {path}: {e}")
                    continue

        print("ℹ No manual.xlsx found in common locations")
        return False

    def update_result_label(self, measured_length=None):
        expected = self.get_expected_length(self.current_image_path)

        self.txt_res.config(state=tk.NORMAL)
        self.txt_res.delete('1.0', tk.END)

        if measured_length is not None:
            if expected is not None:
                error = measured_length - expected
                error_pct = (error / expected) * 100

                result_text = f"{measured_length:.2f} μm\n"
                result_text += f"Expected: {expected:.2f} μm\n"
                result_text += f"Error: {error:+.2f} μm\n"
                result_text += f"({error_pct:+.1f}%)"

                if abs(error_pct) < 5:
                    color = "green"
                elif abs(error_pct) < 10:
                    color = "orange"
                else:
                    color = "red"

                self.txt_res.insert('1.0', result_text)
                self.txt_res.tag_add("all", "1.0", "end")
                self.txt_res.tag_config("all", foreground=color, justify=tk.CENTER)
            else:
                self.txt_res.insert('1.0', f"{measured_length:.2f} μm")
                self.txt_res.tag_add("all", "1.0", "end")
                self.txt_res.tag_config("all", foreground="blue", justify=tk.CENTER)
        else:
            if expected is not None:
                result_text = f"Expected:\n{expected:.2f} μm"
                self.txt_res.insert('1.0', result_text)
                self.txt_res.tag_add("all", "1.0", "end")
                self.txt_res.tag_config("all", foreground="gray", justify=tk.CENTER)
            else:
                self.txt_res.insert('1.0', "0.00 μm")
                self.txt_res.tag_add("all", "1.0", "end")
                self.txt_res.tag_config("all", foreground="blue", justify=tk.CENTER)

        self.txt_res.config(state=tk.DISABLED)

    def load_image(self):
        path = filedialog.askopenfilename()
        if not path: return
        img = self.core.load_image(path)
        if img is not None:
            self.current_image_path = path
            self.current_measured_length = 0.0
            self.ax_m.clear()
            self.ax_m.imshow(img)
            self.reset_ui_handles()
            self.cvs_m.draw()
            self.cvs_p.draw()
            self.set_mode("ROI")

            if self.manual_data is None:
                self.auto_load_excel()

            self.update_result_label(measured_length=None)

    def reset_ui_handles(self):
        self.bg_handle = None
        self.mask_handle = None
        self.skel_handle = None
        self.highlight_handle = None
        self.ax_p.clear()
        self.ax_p.axis('off')

    def on_roi(self, eclick, erelease):
        self.core.set_roi(eclick.xdata, eclick.ydata, erelease.xdata, erelease.ydata)
        self.reset_ui_handles()
        self.update_full()

    def on_era_rect(self, e1, e2):
        self.core.add_ignore_region(e1.xdata, e1.ydata, e2.xdata, e2.ydata)
        self.redraw(draw_bridges=True)
        self.update_full()

    def on_prev_leave(self, event):
        if self.mode == "ERASER":
            self.brush.set_visible(False)
            self.cvs_p.draw_idle()

    def on_prev_click(self, event):
        if not event.xdata: return

        if self.mode == "PAN":
            self.pan_start = (event.xdata, event.ydata)
            self.drawing = True
        elif self.mode == "ERASER":
            self.drawing = True
            self.eraser_points = [(event.xdata, event.ydata)]
            self.core.apply_brush_eraser(event.xdata, event.ydata, self.sl_sz.get())
            self.last_eraser_draw = 0
        elif self.mode == "DRAW_LINE":
            import time
            current_time = time.time()

            if current_time - self.last_click_time < 0.3 and len(self.line_points) > 0:
                self.finish_curve()
            else:
                if not self.core.roi_coords:
                    return

                rx1, ry1 = self.core.roi_coords[0], self.core.roi_coords[2]
                global_pt = (event.xdata + rx1, event.ydata + ry1)
                local_pt = (event.xdata, event.ydata)

                self.line_points.append(global_pt)

                circle_p = plt.Circle(local_pt, 5, color='cyan', fill=True, zorder=30, alpha=0.8)
                self.ax_p.add_artist(circle_p)
                self.temp_circles.append(('preview', circle_p))

                circle_m = plt.Circle(global_pt, 15, color='cyan', fill=True, zorder=30, alpha=0.8)
                self.ax_m.add_artist(circle_m)
                self.temp_circles.append(('main', circle_m))

                if len(self.line_points) >= 2:
                    prev_global = self.line_points[-2]
                    prev_local = (prev_global[0] - rx1, prev_global[1] - ry1)

                    line_p, = self.ax_p.plot([prev_local[0], local_pt[0]], [prev_local[1], local_pt[1]],
                                             'c-', lw=2, alpha=0.8, zorder=29)
                    self.temp_lines.append(('preview', line_p))

                    line_m, = self.ax_m.plot([prev_global[0], global_pt[0]], [prev_global[1], global_pt[1]],
                                             'c-', lw=3, alpha=0.8, zorder=29)
                    self.temp_lines.append(('main', line_m))

                self.cvs_p.draw_idle()
                self.cvs_m.draw_idle()

                self.help_label.config(
                    text=f"✏️ {len(self.line_points)} point(s). Continue drawing, double-click to finish, or press Undo.",
                    fg="green"
                )

            self.last_click_time = current_time

    def finish_curve(self):
        if len(self.line_points) < 2:
            self.clear_temp_drawing()
            return

        for i in range(len(self.line_points) - 1):
            p1_global = self.line_points[i]
            p2_global = self.line_points[i + 1]

            self.core.add_manual_bridge(p1_global[0], p1_global[1], p2_global[0], p2_global[1])

        self.clear_temp_drawing()

        num_bridges = len(self.core.manual_bridges)
        self.help_label.config(
            text=f"✓ Curve completed! Total: {num_bridges} curve(s). Draw more or press Calculate.",
            fg="green"
        )
        self.redraw(draw_bridges=True)
        self.root.after(1500, lambda: self.help_label.config(fg="#2e7d32"))

    def on_prev_move(self, event):
        if not event.xdata or event.inaxes != self.ax_p:
            return

        if self.mode == "PAN" and self.pan_start and self.drawing:
            dx_data = event.xdata - self.pan_start[0]
            dy_data = event.ydata - self.pan_start[1]

            xlim = self.ax_p.get_xlim()
            ylim = self.ax_p.get_ylim()

            new_xlim = (xlim[0] - dx_data, xlim[1] - dx_data)
            new_ylim = (ylim[0] - dy_data, ylim[1] - dy_data)

            if self.core.roi_gray is not None:
                h, w = self.core.roi_gray.shape
                new_xlim = (max(0, new_xlim[0]), min(w, new_xlim[1]))
                new_ylim = (max(0, new_ylim[0]), min(h, new_ylim[1]))

            self.ax_p.set_xlim(new_xlim)
            self.ax_p.set_ylim(new_ylim)

            self.bg_cache = None
            self.cvs_p.draw_idle()
            return

        if self.mode == "ERASER":
            r = self.sl_sz.get()

            if self.drawing:
                self.eraser_points.append((event.xdata, event.ydata))
                self.core.apply_brush_eraser(event.xdata, event.ydata, r)

                self.last_eraser_draw += 1
                if self.last_eraser_draw >= 3:
                    self.update_fast_mask()
                    self.last_eraser_draw = 0
                    self.cvs_p.draw_idle()
                    return

            self.brush.center = (event.xdata, event.ydata)
            self.brush.set_radius(r)
            self.brush.set_visible(True)
            self.cvs_p.draw_idle()

    def on_prev_release(self, event):
        if self.mode == "ERASER" and self.drawing:
            self.drawing = False
            self.update_fast_mask()
            self.brush.set_visible(False)
            self.cvs_p.draw_idle()
            self.eraser_points = []
            self.bg_cache = None
        elif self.mode == "PAN":
            self.pan_start = None
            self.drawing = False
            self.update_zoom_label()
            self.bg_cache = None

    def on_main_click(self, event):
        if not event.xdata or not event.inaxes:
            return

        if self.mode == "DRAW_LINE":
            import time
            current_time = time.time()

            if current_time - self.last_click_time < 0.3 and len(self.line_points) > 0:
                self.finish_curve()
            else:
                global_pt = (event.xdata, event.ydata)
                self.line_points.append(global_pt)

                circle = plt.Circle(global_pt, 15, color='cyan', fill=True, zorder=30, alpha=0.8)
                self.ax_m.add_artist(circle)
                self.temp_circles.append(('main', circle))

                if self.core.roi_coords:
                    rx1, ry1 = self.core.roi_coords[0], self.core.roi_coords[2]
                    local_pt = (global_pt[0] - rx1, global_pt[1] - ry1)

                    if (0 <= local_pt[0] < self.core.roi_gray.shape[1] and
                            0 <= local_pt[1] < self.core.roi_gray.shape[0]):
                        circle_p = plt.Circle(local_pt, 5, color='cyan', fill=True, zorder=30, alpha=0.8)
                        self.ax_p.add_artist(circle_p)
                        self.temp_circles.append(('preview', circle_p))

                if len(self.line_points) >= 2:
                    prev_pt = self.line_points[-2]
                    line_m, = self.ax_m.plot([prev_pt[0], global_pt[0]], [prev_pt[1], global_pt[1]],
                                             'c-', lw=3, alpha=0.8, zorder=29)
                    self.temp_lines.append(('main', line_m))

                    if self.core.roi_coords:
                        rx1, ry1 = self.core.roi_coords[0], self.core.roi_coords[2]
                        prev_local = (prev_pt[0] - rx1, prev_pt[1] - ry1)
                        curr_local = (global_pt[0] - rx1, global_pt[1] - ry1)
                        line_p, = self.ax_p.plot([prev_local[0], curr_local[0]],
                                                 [prev_local[1], curr_local[1]],
                                                 'c-', lw=2, alpha=0.8, zorder=29)
                        self.temp_lines.append(('preview', line_p))

                self.cvs_m.draw_idle()
                self.cvs_p.draw_idle()

                self.help_label.config(
                    text=f"✏️ {len(self.line_points)} point(s). Continue drawing, double-click to finish, or press Undo.",
                    fg="green"
                )

            self.last_click_time = current_time

    def on_scroll(self, event):
        if self.core.roi_gray is None or event.inaxes != self.ax_p:
            return

        if not event.xdata or not event.ydata:
            return

        xlim = self.ax_p.get_xlim()
        ylim = self.ax_p.get_ylim()

        if event.button == 'up':
            scale_factor = 1.0 / 1.2
        elif event.button == 'down':
            scale_factor = 1.2
        else:
            return

        mouse_x = event.xdata
        mouse_y = event.ydata

        new_width = (xlim[1] - xlim[0]) * scale_factor
        new_height = (ylim[1] - ylim[0]) * scale_factor

        rel_x = (mouse_x - xlim[0]) / (xlim[1] - xlim[0])
        rel_y = (mouse_y - ylim[0]) / (ylim[1] - ylim[0])

        new_xlim = (mouse_x - new_width * rel_x, mouse_x + new_width * (1 - rel_x))
        new_ylim = (mouse_y - new_height * rel_y, mouse_y + new_height * (1 - rel_y))

        h, w = self.core.roi_gray.shape

        if new_xlim[1] - new_xlim[0] > w * 2:
            return

        if new_xlim[1] - new_xlim[0] < 50:
            return

        if new_xlim[0] < 0:
            new_xlim = (0, new_xlim[1] - new_xlim[0])
        if new_xlim[1] > w:
            new_xlim = (w - (new_xlim[1] - new_xlim[0]), w)

        if new_ylim[0] < 0:
            new_ylim = (0, new_ylim[1] - new_ylim[0])
        if new_ylim[1] > h:
            new_ylim = (h - (new_ylim[1] - new_ylim[0]), h)

        self.ax_p.set_xlim(new_xlim)
        self.ax_p.set_ylim(new_ylim)

        self.update_zoom_label()
        self.bg_cache = None
        self.cvs_p.draw_idle()

    def update_zoom_label(self):
        if self.core.roi_gray is None:
            return

        xlim = self.ax_p.get_xlim()
        w = self.core.roi_gray.shape[1]
        actual_zoom = w / (xlim[1] - xlim[0])

        self.zoom_label.config(text=f"Preview (Zoom: {actual_zoom:.1f}x) | Scroll to zoom, click to draw curves")

    def reset_all(self):
        self.core.reset_roi()
        self.core.reset_targets()
        self.reset_ui_handles()
        self.zoom_factor = 1.0
        self.pan_offset = [0, 0]
        self.clear_temp_drawing()
        self.cvs_p.draw()
        self.ax_m.clear()
        if self.core.img_rgb is not None: self.ax_m.imshow(self.core.img_rgb)
        self.cvs_m.draw()
        self.set_mode("ROI")

    def redraw(self, draw_bridges=True):
        for ax in [self.ax_m, self.ax_p]:
            for l in [line for line in ax.lines if line.get_label() == 'manual_bridge']:
                l.remove()

        to_rem = [p for p in self.ax_m.patches if
                  p.get_label() == 'ignore_region' or p.get_edgecolor() == (1., 0., 0., 1.)]
        for p in to_rem: p.remove()

        for (x1, y1, x2, y2) in self.core.ignore_regions:
            self.ax_m.add_patch(
                plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fc=(1, 0, 0, 0.4), ec='red', label='ignore_region'))

        if draw_bridges:
            for (p1, p2) in self.core.manual_bridges:
                self.ax_m.plot([p1[1], p2[1]], [p1[0], p2[0]], 'c-', lw=3, alpha=0.8, zorder=18, label='manual_bridge')

                if self.core.roi_coords:
                    rx1, ry1 = self.core.roi_coords[0], self.core.roi_coords[2]
                    local_p1 = (p1[1] - rx1, p1[0] - ry1)
                    local_p2 = (p2[1] - rx1, p2[0] - ry1)
                    self.ax_p.plot([local_p1[0], local_p2[0]], [local_p1[1], local_p2[1]],
                                   'c-', lw=2, alpha=0.8, zorder=18, label='manual_bridge')

        self.cvs_m.draw()
        self.cvs_p.draw()

    def update_full(self, val=None):
        if self.core.roi_gray is None: return
        mask, img = self.core.compute_base_mask(self.sl_map["Block Size"].get(), self.sl_map["Sensitivity"].get(),
                                                self.sl_gm.get(), self.v_cl.get(), self.v_nr.get(),
                                                self.sl_map["Max Hole"].get())

        if self.bg_handle is None:
            self.ax_p.clear()
            self.ax_p.axis('off')
            self.bg_handle = self.ax_p.imshow(img, cmap='gray')
            self.ax_p.add_artist(self.brush)
            self.brush.set_visible(self.mode == "ERASER")

            h, w = img.shape
            self.ax_p.set_xlim(0, w)
            self.ax_p.set_ylim(h, 0)

            self.zoom_factor = 1.0
            self.pan_offset = [0, 0]
            self.update_zoom_label()
        else:
            self.bg_handle.set_data(img)
            h, w = img.shape
            self.bg_handle.set_extent((0, w, h, 0))
            self.update_zoom_label()

        if self.skel_handle: self.skel_handle.remove(); self.skel_handle = None
        self.update_fast_mask_handle()
        self.redraw(draw_bridges=True)
        self.bg_cache = None

    def update_fast_mask_handle(self):
        mask = self.core.get_current_display_mask()
        if mask is None:
            if self.mask_handle: self.mask_handle.set_visible(False)
            self.cvs_p.draw_idle()
            return

        h, w = mask.shape
        ov = np.zeros((h, w, 4), dtype=np.float32)
        ov[mask > 0] = [0, 1, 0, 0.4]

        if self.core.last_red_mask is not None:
            ov[self.core.last_red_mask] = [1, 0, 0, 0.6]

        if self.mask_handle is None:
            self.mask_handle = self.ax_p.imshow(ov, zorder=10)
        else:
            self.mask_handle.set_data(ov)
            self.mask_handle.set_extent((0, w, h, 0))
            self.mask_handle.set_visible(True)
        self.cvs_p.draw_idle()

    def update_fast_mask(self):
        mask = self.core.get_current_display_mask()
        if mask is None or not self.mask_handle: return
        h, w = mask.shape
        ov = np.zeros((h, w, 4), dtype=np.float32)
        ov[mask > 0] = [0, 1, 0, 0.4]

        if self.core.last_red_mask is not None:
            ov[self.core.last_red_mask] = [1, 0, 0, 0.6]

        self.mask_handle.set_data(ov)

    def run_analysis(self):
        if self.mode == "DRAW_LINE" and len(self.line_points) >= 2:
            self.finish_curve()

        try:
            self.root.config(cursor="watch")
            self.root.update()
            paths, ln, skel, all_br, loops, manual_br, auto_br = self.core.perform_analysis(
                self.sl_map["Gap Tol"].get(),
                self.sl_map["Pruning"].get()
            )
            self.update_full()

            if skel is not None:
                h, w = skel.shape
                sk_ov = np.zeros((h, w, 4), dtype=np.float32)
                sk_ov[skel > 0] = [1, 1, 0, 1.0]
                if not self.skel_handle:
                    self.skel_handle = self.ax_p.imshow(sk_ov, zorder=20)
                else:
                    self.skel_handle.set_data(sk_ov)
                    self.skel_handle.set_extent((0, w, h, 0))
                self.cvs_p.draw()

            for l in self.ax_m.lines:
                if l.get_label() in ['path', 'bridge', 'manual_bridge_final', 'auto_bridge']:
                    l.remove()
            for c in self.ax_m.collections:
                c.remove()

            path_color = 'yellow'
            for i, p in enumerate(paths):
                self.ax_m.scatter(p[:, 1], p[:, 0], s=3.0, c=path_color, label='path',
                                  zorder=15, alpha=0.9, edgecolors='none')

            for (p1, p2) in manual_br:
                self.ax_m.plot([p1[1], p2[1]], [p1[0], p2[0]], c='yellow', ls='-',
                               lw=2.5, label='manual_bridge_final', alpha=0.95, zorder=16)

            for (p1, p2) in auto_br:
                self.ax_m.plot([p1[1], p2[1]], [p1[0], p2[0]], c='white', ls='--',
                               lw=2.0, label='auto_bridge', alpha=0.8, zorder=14)

            self.redraw(draw_bridges=False)
            self.cvs_m.draw()

            self.current_measured_length = ln
            self.update_result_label(measured_length=ln)

        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Error", str(e))
        finally:
            self.root.config(cursor="")


if __name__ == "__main__":
    root = tk.Tk()
    app = App_G3_21(root)
    root.mainloop()