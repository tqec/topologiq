"""3D visualiser.

This file contains functions that can help create full-detail visualisations of how
the pathfinder algorithm goes about resolving specific edges.

Usage:
    Call `draw_blockgraph()` programmatically with an appropriate parameter combination.

AI disclaimer:
    In general, visualisations in Topologiq were developed using AI as coding partner (see CONTRIBUTING.md for details on category).
    model/provider: Gemini, 2.5 Flash | Lumo v2.0.

"""

import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Any, Literal

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib import ticker
from matplotlib.figure import Figure
from matplotlib.offsetbox import AnchoredOffsetbox, AnchoredText, HPacker, TextArea
from matplotlib.widgets import Button, TextBox
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from numpy.typing import NDArray

from topologiq.core.blocks import ZXBlock
from topologiq.core.mgraph import GraphBounds
from topologiq.core.symbolic import rotate_pipe
from topologiq.utils.classes import StandardCoord
from topologiq.utils.vis import node_hex_map
from topologiq.utils.zx import ZXColors

#########
# PATHS #
#########
REPO_ROOT: Path = Path(__file__).resolve().parent.parent.parent.parent
MEDIA_DIR = REPO_ROOT / "output/media"
_ORIGINAL_BACKEND = matplotlib.get_backend()


##################################
# BLOCKGRAPH VISUALISATION STATE #
##################################
@dataclass(frozen=True)
class VisualiserState:
    """Public data API for the visualiser.

    Attributes:
        bgraph: The primary NetworkX graph containing the BlockGraph being built.
        bounds: The graph bounds for the current build.
        infinity_paths: The data about any currently active infinity paths.
        base_graph: The data of the base graph (input ZX after mandatory LS transformations) packed as a dictionary.
        id_correlations: A dictionary containing ID correlations between the build and the display BGRAPHs.
        completed_eddges: The edges of the base ZX graph that have already been completed.
        qubits: The ID to qubit-number relations in the `base_graph`.
        rows:  The ID to qubit-number relations in the `base_graph`.
        phases:  The ID to qubit-number relations in the `base_graph`.
        curr_edge_ids: A list of cube IDs forming part of the last edge processed, empty if final visualisation.
        is_cross_edge: True if the current edge is a cross edge.
        msc_blocks: A dictionary containing IDs of cultivation blocks and their stretch factor.
        is_final_vis (optional): True if the visualisation shows an blockgraph that has been completed successfully.
        iter_fail (optional): True if the visualisation is called to diagnose an unsuccessful build.
        overlay_layout_mode (optional): Style flag to determine 2D overlays' style and positioning strategy.
        pop_visualisation: Setting defining whether to pop 3D visualisation as a window or return it for embedding.
        animate: Settings defining whether to save visualisation as a snapshot (used to produce an animation at the end).

    AI disclaimer:
        category: Coding partner (see CONTRIBUTING.md for details).
        model/provider: Gemini, 2.5 Flash | Lumo v2.0.

    """

    bgraph: nx.Graph
    bounds: GraphBounds
    infinity_paths: dict[int, list[StandardCoord]]
    base_graph: nx.Graph
    id_correlations: dict[int, int]
    completed_edges: set[tuple[int, int]]
    qubits: dict[int, int]
    rows: dict[int, int]
    phases: dict[int, int | Fraction]
    curr_edge_ids: list[int]
    is_cross_edge: bool
    msc_blocks: dict[int, int]
    is_final_vis: bool = True
    iter_fail: bool = False
    overlay_layout_mode: str = "zx"
    pop_visualisation: bool = True
    animate: str = None


#########################
# BLOCKGRAPH VISUALISER #
#########################
class BlockGraphVisualiser:
    """Orchestrates visualiser lifecycle and interaction tracking.

    Consumes an immutable VisualiserState data snapshot to synchronise display assets,
    coordinate search tracking, and delegate cross-panel presentation layouts.

    AI disclaimer:
        category: Coding partner (see CONTRIBUTING.md for details).
        model/provider: Gemini 3.5 Flash | Lumo v2.0.

    """

    CUBE_AXIS_SCALE: tuple[float, float, float] = (1.0, 1.06, 1.0)

    def __init__(self, state: Any):
        """Initialise the orchestration controller."""
        self.state = state

        # Backend selection (headless vs interactive)
        self.is_headless = not self.state.pop_visualisation
        if self.is_headless:
            plt.switch_backend("Agg")
        else:
            if plt.get_backend().lower() == "agg":
                plt.switch_backend(_ORIGINAL_BACKEND)

        # View mode and layer visibility flags
        self.current_view_mode: str = "BGRAPH"  # "BGRAPH" or "ZX"
        self.show_infinity_paths: bool = False

        # Interaction state tracking
        self.active_highlights: set[str] = set()
        self._last_node_click_coord: tuple[float, float] | None = None
        self.edge_box_expanded, self.hud_box_expanded = (False, False)

        # Geometry cache
        base_cube_size = 0.33
        self.cube_size: list[float] = [base_cube_size * s for s in self.CUBE_AXIS_SCALE]

        # Drawing engines
        self.view_3d = View3D(self)
        self.view_2d = View2D(self)

        # Invert ID correlations in case they're needed
        self._inverse_correlations: dict[int, int] = {}
        self._id_correlations_inverse: dict[int, list[int]] = {}
        for k, v in state.id_correlations.items():
            if v in self._id_correlations_inverse:
                self._id_correlations_inverse[v].append(k)
            else:
                self._id_correlations_inverse[v] = [k]

    def build_layout(self):
        """Execute structural visualization pipelines and register event listeners."""
        self.view_3d.render_spatial_scene()
        self.view_3d.initialise_hud()
        self.view_2d.initialise_panels()
        self.view_3d.apply_plot_scaling_themes()
        self.view_3d.bind_interaction_events()

    def show(self):
        """Export frames or display interactive UI windows."""
        if self.state.animate:
            self.view_3d.export_snapshot()

        if not self.is_headless:
            self.view_3d.display_window()
        else:
            self.view_3d.close_resources()

    def request_overlay_toggle(self, overlay_key: str, graph_data: dict[str, Any]):
        """Request the 2D panel view to handle layout updates."""
        self.view_2d.toggle_overlay_view(overlay_key, graph_data)

    def handle_search_submit(self, text_input: str):
        """Parse comma-separated text input and update highlights."""
        target_ids = set()
        if text_input:
            for item in text_input.split(","):
                cleaned = item.strip()
                if cleaned:
                    target_ids.add(cleaned)
        self.update_global_highlights(target_ids)

    def _resolve_correlated_ids(self, target_id: str) -> set[str]:
        """Get all IDs that correlate to this one (foundational + all twins).

        Args:
            target_id: The ID being queried (foundational or derivative).

        Returns:
            Set of all IDs including the target and all correlated twins.

        """
        if not self.state.id_correlations:
            return {target_id}

        try:
            target_int = int(target_id)
        except ValueError:
            return {target_id}

        related = {target_id}

        # If this IS a derivative, find its parent and add parent + all siblings
        if target_int in self.state.id_correlations:
            parent = str(self.state.id_correlations[target_int])
            related.add(parent)
            # Also add all other derivatives of the same parent
            for deriv_id, parent_id in self.state.id_correlations.items():
                if parent_id == parent:
                    related.add(str(deriv_id))
        else:
            # This is foundational; find all derivatives pointing to it
            for deriv_id, parent_id in self.state.id_correlations.items():
                if parent_id == target_int:
                    related.add(str(deriv_id))

        return related

    def _expand_highlights_via_correlations(self, target_ids: set[str]) -> set[str]:
        """Expand highlight set to include all correlated twins."""
        expanded = set()
        for tid in target_ids:
            expanded.update(self._resolve_correlated_ids(tid))
        return expanded

    def update_global_highlights(self, target_ids: set[str]):
        """Update highlights and sync both 3D and 2D views.

        Acts as the application's single source of truth for selection state.
        Expands selections via id_correlations to highlight all twins.
        """
        # Expand to include all correlated twins
        self.active_highlights = self._expand_highlights_via_correlations(target_ids)
        self.view_3d.synchronise_highlights(self.active_highlights)
        self.view_2d.refresh_overlay_highlights(self.active_highlights)

    def _handle_hud_ui_clicks(self, identifier: str, artist: Any):
        """Process HUD widget clicks (identifier can be label or gid)."""
        match identifier:
            case "COLLAPSE_EDGE_BOX":
                self.edge_box_expanded = not self.edge_box_expanded
                self.view_3d.toggle_edge_info_box(self.edge_box_expanded)
            case "COLLAPSE_HUD_BOX":
                self.hud_box_expanded = not self.hud_box_expanded
                self.view_3d.toggle_stats_info_box(self.hud_box_expanded)
            case "VIEW_TOGGLE_BUTTON":
                # Always switch to ZX and hide infinity paths
                self.current_view_mode = "ZX" if self.current_view_mode == "BGRAPH" else "BGRAPH"
                self.show_infinity_paths = False  # Force hide in ZX mode
                self.view_3d.update_infinity_button_color(False)  # Reset button color
                self.view_3d.switch_projection_style(self.current_view_mode, artist)
            case "INFINITY_PATHS_TOGGLE":
                # Always switch to BGRAPH mode first
                self.current_view_mode = "BGRAPH"
                # Then toggle the paths on/off
                self.show_infinity_paths = not self.show_infinity_paths
                self.view_3d.update_infinity_button_color(
                    self.show_infinity_paths
                )  # Update button color
                self.view_3d.switch_projection_style(self.current_view_mode, artist)

    def route_pick_event(self, event: Any):
        """Decode canvas item clicks and dispatch to handlers."""
        artist = event.artist
        label, gid = artist.get_label(), artist.get_gid()
        if "(" in label:
            cut_idx = label.index(" ")
            label = label[:cut_idx]

        # Empty background click -> clear highlights
        if label == "EMPTY_CANVAS_BACKGROUND" or gid == "EMPTY_CANVAS_BACKGROUND":
            self.view_3d.reset_search_input()
            self.update_global_highlights(set())
            return

        # Check if this is a HUD button by GID first
        if gid in [
            "VIEW_TOGGLE_BUTTON",
            "INFINITY_PATHS_TOGGLE",
            "COLLAPSE_EDGE_BOX",
            "COLLAPSE_HUD_BOX",
        ]:
            self._handle_hud_ui_clicks(gid, artist)  # Pass GID as label
            return

        # Determine layer type from gid format
        is_string_gid = isinstance(gid, str)
        is_node_layer = (
            isinstance(gid, list)
            or hasattr(artist, "node_ids")
            or (is_string_gid and gid.startswith("nodes_"))
            or (is_string_gid and gid == "overlay_nodes_layer")
        )
        is_edge_layer = isinstance(gid, tuple) or (is_string_gid and gid.startswith("edge_"))

        # Route based on layer classification
        match (label, is_node_layer, is_edge_layer):
            case (_, True, False):
                node_list = getattr(artist, "node_ids", gid if isinstance(gid, list) else [])
                self._handle_node_pick(event, node_list)
            case (_, False, True):
                edge_tuple = gid
                if is_string_gid and gid.startswith("edge_"):
                    parts = gid.split("_")
                    if len(parts) >= 3:
                        edge_tuple = ("edge", parts[1], parts[2])
                self._handle_edge_pick(event, edge_tuple)
            case (l, False, False) if (
                isinstance(l, str)
                and l
                and not l.endswith("_BUTTON")
                and not l.startswith("COLLAPSE_")
            ):
                self._handle_text_label_pick(l)
            case _:
                self._handle_hud_ui_clicks(label, artist)

    def _handle_node_pick(self, event: Any, gid: list):
        """Handle spider click: toggle selection with correlation matching."""

        artist = getattr(event, "artist", None)
        active_node_sequence = getattr(artist, "node_ids", gid)

        if (
            hasattr(event, "ind")
            and len(event.ind) > 0
            and event.ind[0] < len(active_node_sequence)
        ):
            clicked_id = int(event.ind[0])
            clicked_node = str(active_node_sequence[clicked_id])

            if hasattr(event, "x") and hasattr(event, "y"):
                self._last_node_click_coord = (event.x, event.y)

            is_selected = str(clicked_node) in self.active_highlights

            alt_ids = []
            try:
                if int(clicked_id) in self._id_correlations_inverse:
                    alt_ids = self._id_correlations_inverse[int(clicked_id)]
            except ValueError:
                pass
            clicked_ids = [clicked_node, *[str(i) for i in alt_ids]]

            self.active_highlights.clear()
            if not is_selected:
                for i in clicked_ids:
                    self.active_highlights.add(i)

            self.update_global_highlights(self.active_highlights.copy())

    def _handle_edge_pick(self, event: Any, gid: list | tuple):
        """Handle edge click: clear previous, select both endpoints."""
        # Double-click prevention
        if hasattr(event, "x") and hasattr(event, "y") and self._last_node_click_coord is not None:
            if (event.x, event.y) == self._last_node_click_coord:
                return

        # Extract endpoint IDs
        if len(gid) >= 3 and str(gid[0]) == "edge":
            u, v = gid[1], gid[2]
        elif len(gid) >= 2:
            u, v = gid[0], gid[1]
        else:
            return

        u_key = int(u) if str(u).isdigit() else u
        v_key = int(v) if str(v).isdigit() else v

        self.active_highlights.clear()
        self.active_highlights.update({str(u_key), str(v_key)})
        self.update_global_highlights(self.active_highlights.copy())

    def _handle_text_label_pick(self, label: str):
        """Toggle selection on text label click."""
        # Resolve label via correlations to get the foundational ID
        if str(label) in self.active_highlights:
            self.active_highlights.discard(str(label))
        else:
            self.active_highlights.add(str(label))

        try:
            if int(label) in self._id_correlations_inverse:
                alt_labels = self._id_correlations_inverse[int(label)]
                [self.active_highlights.discard(str(i)) for i in alt_labels]
            if int(label) in self.state.id_correlations:
                alt_label = self.state.id_correlations[int(label)]
                self.active_highlights.discard(str(alt_label))
        except ValueError:
            pass

        self.update_global_highlights(self.active_highlights.copy())

    def request_infinity_toggle(self, button_artist: Any):
        """Public method to toggle infinity paths."""
        self._handle_infinity_paths_toggle(button_artist)

    def route_canvas_click_clear(self, event: Any):
        """Clear highlights on empty space click in 2D overlay."""
        if event.inaxes is None or event.button != 1:
            return

        if self.view_2d.is_axis_member(event.inaxes):
            if not self.view_2d.check_geometry_collisions(event):
                self.view_3d.reset_search_input()
                self.update_global_highlights(set())


###################
# PRIMARY 3D VIEW #
###################
class View3D:
    """Encapsulates the primary 3D visualisation of the BlockGraph.

    Manages Matplotlib 3D projections, text box inputs, and window frames.

    AI disclaimer:
        category: Coding partner (see CONTRIBUTING.md for details).
        model/provider: Gemini 3.5 Flash | Lumo v2.0.
    """

    MIN_Z_DEPTH_FRACTION: float = 0.3

    def __init__(self, controller: BlockGraphVisualiser):
        """Initialise 3D view."""
        self.ctx = controller
        self.fig: Figure = plt.figure(figsize=(12, 8))
        self.ax: matplotlib.axes.Axes = self.fig.add_subplot(projection="3d")
        self.ax.set_proj_type("persp")
        self.fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)

        self.spiders, self.phantom_edges = [], []
        self._toggle_area: TextArea | None = None
        self.toggle_btn: matplotlib.text.Text | None = None
        self._toggle_infinity_btn: matplotlib.text.Text = None
        self.search_ax: plt.Axes | None = None
        self.search_box: TextBox | None = None
        self.edge_box: AnchoredText | None = None
        self.hud_box: AnchoredText | None = None
        self._full_edge_text = ""
        self._full_stats_text = ""

        # Track infinity path line references for proper cleanup
        self._infinity_path_lines: list[Any] = []

    def render_spatial_scene(self):
        """Execute decoupled underlying pipeline render passes."""
        self._render_bounds()
        self._render_infinity_paths()
        self._render_all_blocks()
        self._render_all_pipes()

    def refresh_scene(self):
        """Re-render entire 3D scene (for view mode switches, full resets)."""
        self.ax.clear()
        # Restore axes properties
        self.ax.set_proj_type("persp")
        self.apply_plot_scaling_themes()
        # Recreate HUD
        self.initialise_hud()
        self.bind_interaction_events()
        # Re-render scene
        self.render_spatial_scene()
        self.fig.canvas.draw_idle()

    def refresh_dynamic_elements(self):
        """Refresh only dynamic elements (for toggle/highlight changes without losing HUD)."""
        # Clear only dynamic geometry, preserve HUD
        self._clear_infinity_paths()

        # Redraw blocks and pipes
        self._render_all_blocks()
        self._render_all_pipes()
        self._render_infinity_paths()

        # Sync highlights
        if hasattr(self.ctx, "active_highlights"):
            self.synchronise_highlights(self.ctx.active_highlights)

        self.fig.canvas.draw_idle()

    def apply_plot_scaling_themes(self):
        """Compute bounding constraints, aspect correction, and background aesthetics."""

        bounds = getattr(self.ctx.state, "bounds", None)

        # Get actual graph coordinates for Z calculation
        coords = np.array(
            [c for c in nx.get_node_attributes(self.ctx.state.bgraph, "coords").values() if c]
        )

        # Determine X/Y limits from bounds or fallback
        if bounds:
            x_min, x_max = -0.5, bounds.x + 0.5
            y_min, y_max = -0.5, bounds.y + 0.5
        elif coords.size > 0:
            x_min, x_max = coords[:, 0].min() - 0.5, coords[:, 0].max() + 0.5
            y_min, y_max = coords[:, 1].min() - 0.5, coords[:, 1].max() + 0.5
        else:
            x_min, x_max, y_min, y_max = -5.0, 5.0, -5.0, 5.0

        # Determine Z limits from actual graph data (tighter zoom)
        if coords.size > 0:
            z_min, z_max = coords[:, 2].min() - 0.5, coords[:, 2].max() + 0.5
        else:
            z_min, z_max = -0.5, 0.5

        # Grow the Z limits (never shrink them) until Z spans a usable fraction of
        # the widest horizontal axis. Padding limits rather than faking the box
        # aspect keeps scaling isotropic, so cubes stay cubic.
        min_z_span = self.MIN_Z_DEPTH_FRACTION * max(x_max - x_min, y_max - y_min)
        if (z_max - z_min) < min_z_span:
            pad_z = (min_z_span - (z_max - z_min)) / 2.0
            z_min, z_max = z_min - pad_z, z_max + pad_z

        # Apply limits with minimal padding (0.1)
        pad = 0.1
        self.ax.set_xlim(x_min - pad, x_max + pad)
        self.ax.set_ylim(y_min - pad, y_max + pad)
        self.ax.set_zlim(z_min - pad, z_max + pad)

        # Derive spans from the FINAL limits so the aspect matches what is drawn
        range_x = (x_max + pad) - (x_min - pad)
        range_y = (y_max + pad) - (y_min - pad)
        range_z = (z_max + pad) - (z_min - pad)

        # Isotropic scaling: box_aspect sets the relative side lengths of the axes
        # box, so matching it to the data ranges gives 1 data unit == 1 display
        # length on every axis. Shorthand equivalent: self.ax.set_aspect("equal").
        self.ax.set_box_aspect((range_x, range_y, range_z))

        # Largest half-span, retained for camera positioning elsewhere
        max_range = max(range_x, range_y, range_z) / 2.0

        # Continue with existing axis label formatting
        for name, axis in zip(["X", "Y", "Z"], [self.ax.xaxis, self.ax.yaxis, self.ax.zaxis]):
            getattr(self.ax, f"set_{name.lower()}label")(name)
            axis.set_major_locator(ticker.MultipleLocator(1))
            axis.set_major_formatter(ticker.FormatStrFormatter("%d"))

        bg_col = (
            "#fcbbb8"
            if self.ctx.state.iter_fail
            else ("#5bffa2" if self.ctx.state.is_final_vis else "#bcbfbf")
        )
        self.fig.patch.set_facecolor(bg_col)
        self.ax.patch.set_facecolor(bg_col)
        self.ctx.max_range = max_range

    def initialise_hud(self):
        """Construct control buttons, validation fields, and collapsible boxes."""
        areas = []
        t_props = dict(fontfamily="monospace", fontsize="small", weight="bold", color="white")
        btn_defs = [
            ("toggle_btn", " to ZX ", "VIEW_TOGGLE_BUTTON", "#303030"),
            ("infinity_btn", " ∞ PATHS ", "INFINITY_PATHS_TOGGLE", "#303030"),
        ]

        for attr, text, label, color in btn_defs:
            area = TextArea(text, textprops=t_props)
            btn = area.get_children()[0]
            btn.set_gid(label)  # Use GID instead of label
            btn.set_bbox(dict(facecolor=color, boxstyle="square,pad=0.5"))
            btn.set_picker(True)
            setattr(self, attr, btn)
            if attr == "toggle_btn":
                self._toggle_area = area
            if attr == "infinity_btn":
                self._toggle_infinity_btn = btn
            areas.append(area)

        self.ax.add_artist(
            AnchoredOffsetbox(
                loc="upper right",
                child=HPacker(children=areas, align="baseline", pad=0.1, sep=10),
                pad=0,
                bbox_to_anchor=(0.98, 0.98),
                bbox_transform=self.fig.transFigure,
                frameon=False,
            )
        )

        self.search_ax = self.fig.add_axes([0.08, 0.945, 0.06, 0.035])
        self.search_box = TextBox(self.search_ax, label="ID search: ", initial="")

        for text_obj in [self.search_box.label, self.search_box.text_disp]:
            text_obj.set_fontfamily("monospace")
            text_obj.set_fontsize("small")
        self.search_box.label.set_weight("bold")
        self.search_box.text_disp.set_clip_on(True)

        for patch in self.search_ax.patches:
            if hasattr(patch, "set_boxstyle"):
                patch.set_boxstyle("square,pad=0.0")

        def _handle_overflow(txt):
            is_long = len(txt) >= 5
            self.search_box.text_disp.set_horizontalalignment("right" if is_long else "left")
            self.search_box.text_disp.set_x(0.95 if is_long else 0.05)

        self.search_box.on_text_change(_handle_overflow)
        self.search_box.on_submit(self.ctx.handle_search_submit)

        edges = self.ctx.state.curr_edge_ids or []
        edge_fmt = (
            f"{edges[0]} -> {edges[-1]}" if len(edges) >= 2 else (edges[0] if edges else "None")
        )
        self._full_edge_text = f"Current Edge:\n{edge_fmt}\n\nActive Labels:\nNone"
        self._full_stats_text = "STATS\n\nBlockGraph:\n* Volume: N/A.\n* Overhead: 0.00x.\n"

        box_defs = [
            ("edge_box", "[+ Edge Info]", (0.02, 0.93), "COLLAPSE_EDGE_BOX"),
            ("hud_box", "[+ Stats]", (0.98, 0.93), "COLLAPSE_HUD_BOX"),
        ]

        for attr, text, anchor, label in box_defs:
            box = AnchoredText(
                text,
                loc="upper left" if anchor[0] < 0.5 else "upper right",
                prop=dict(fontfamily="monospace", fontsize="small", color="#ffffff"),
                bbox_to_anchor=anchor,
                bbox_transform=self.fig.transFigure,
                frameon=True,
            )
            for item in [box.patch, box.txt]:
                item.set_picker(5)
                item.set_label(label)
            box.patch.set_facecolor("#2c2c2c")
            box.patch.set_alpha(0.4)
            box.patch.set_boxstyle("square,pad=0.5")
            self.ax.add_artist(box)
            setattr(self, attr, box)

    def bind_interaction_events(self):
        """Attach canvas event callbacks."""

        def _onpick_handler(event):
            self.ctx.route_pick_event(event)

        def _on_button_press(event):
            if event.inaxes is None or event.button != 1:
                return

            if self.ctx.view_2d.is_axis_member(event.inaxes):
                hit_result = self.ctx.view_2d.check_geometry_collisions(event)

                if hit_result["hit"]:
                    if hit_result["element_type"] == "node":
                        self.ctx._handle_node_pick(event, hit_result["element_ids"])
                    elif hit_result["element_type"] == "edge":
                        self.ctx._handle_edge_pick(event, hit_result["element_ids"])
                    return
                else:
                    self.ctx.active_highlights.clear()
                    self.ctx.update_global_highlights(set())
                    return

        self.fig.canvas.mpl_connect("button_press_event", _on_button_press)

        self.fig.canvas.mpl_connect("button_press_event", _on_button_press)
        self.fig.canvas.mpl_connect("pick_event", _onpick_handler)

    def export_snapshot(self):
        """Save canvas frame to temp directory."""
        temp_dir = MEDIA_DIR / "temp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        frame_id = int(time.time_ns())
        self.fig.savefig(temp_dir / f"frame_{frame_id}.png", bbox_inches="tight", dpi=150)

    def display_window(self):
        """Open interactive UI window."""
        plt.show()

    def close_resources(self):
        """Release memory if headless mode."""
        plt.close(self.fig)

    def update_search_field_text(self, text_value: str):
        """Update search box value without triggering submit events."""
        if self.search_box is not None:
            events_muted = self.search_box.eventson
            self.search_box.eventson = False
            self.search_box.set_val(text_value)
            self.search_box.eventson = events_muted

    def reset_search_input(self):
        """Clear search input field."""
        self.update_search_field_text("")

    def toggle_edge_info_box(self, is_expanded: bool):
        """Toggle edge info box visibility."""
        if is_expanded:
            self.edge_box.txt.set_text(self._full_edge_text)
            self.edge_box.patch.set_alpha(0.8)
        else:
            self._full_edge_text = self.edge_box.txt.get_text()
            self.edge_box.txt.set_text("[+ Edge Info]")
            self.edge_box.patch.set_alpha(0.4)
        self.fig.canvas.draw_idle()

    def toggle_stats_info_box(self, is_expanded: bool):
        """Toggle stats box visibility."""
        if is_expanded:
            self.hud_box.txt.set_text(self._full_stats_text)
            self.hud_box.patch.set_alpha(0.8)
        else:
            self.hud_box.txt.set_text("[+ Stats]")
            self.hud_box.patch.set_alpha(0.4)
        self.fig.canvas.draw_idle()

    def update_infinity_button_color(self, is_active: bool):
        """Update infinity paths toggle button appearance."""
        if self._toggle_infinity_btn:
            color = "#27ae60" if is_active else "#2c3e50"
            self._toggle_infinity_btn.get_bbox_patch().set_facecolor(color)
        self.fig.canvas.draw_idle()

    def switch_projection_style(self, mode: str, button_artist: Any):
        """Switch between BGRAPH and ZX projection styles.

        Note: This method handles both view mode switching AND infinity paths visibility.
        """
        show_zx = mode == "ZX"

        if self._toggle_area:
            self._toggle_area.set_text(" to BLOCKGRAPH " if show_zx else " to ZX ")

        # Update button color properly using stored reference
        if self.toggle_btn:
            self.toggle_btn.get_bbox_patch().set_facecolor("#27ae60" if show_zx else "#2c3e50")

        block_alpha, pipe_alpha = (0.1, 0.0) if show_zx else (1.0, 1.0)

        # Apply transparency to all collections (blocks and pipes)
        for child in self.ax.collections:
            if hasattr(child, "_original_alpha"):
                child.set_linewidths(
                    [0] if show_zx else [getattr(child, "_original_linewidth", 0.3)]
                )
                if hasattr(child, "_associated_text"):
                    child.set_alpha(block_alpha)
                    spider_dot = getattr(child, "_associated_spider", None)
                    if spider_dot:
                        spider_dot.set_visible(show_zx)
                        spider_dot.set_alpha(0.8 if show_zx else 0.0)
                else:
                    child.set_alpha(pipe_alpha)

        for wire in self.phantom_edges:
            wire.set_visible(show_zx)

        # Hide/show infinity paths based on view mode
        if not show_zx:  # Switching to BGRAPH
            self._render_infinity_paths()  # Re-render if toggle is ON
        else:  # Switching to ZX
            self._clear_infinity_paths()

        self.fig.canvas.draw_idle()

    def synchronise_highlights(self, target_ids: set[str]):
        """Highlight selected blocks and pipes in 3D scene."""
        target_ints = set(int(x) for x in target_ids if x.isdigit())
        highlighted_bgraph_edges = {
            (u, v) for u, v in self.ctx.state.bgraph.edges if u in target_ints and v in target_ints
        }

        active_entries = []
        for child in self.ax.collections:
            cube_label = child.get_label()
            edge_key = getattr(child, "_edge_key", None)

            child_node_id = getattr(child, "_node_id", None)

            is_target_cube = child_node_id is not None and str(child_node_id) in target_ids
            is_target_pipe = edge_key is not None and edge_key in highlighted_bgraph_edges

            if is_target_cube or is_target_pipe:
                if not hasattr(child, "_prior_edgecolor"):
                    child._prior_edgecolor = child.get_edgecolor()
                if not hasattr(child, "_prior_linewidth"):
                    child._prior_linewidth = child.get_linewidths()
                if not hasattr(child, "_original_alpha"):
                    child._original_alpha = child.get_alpha()

                child.set_edgecolor("red")
                child.set_linewidths([2.5])

                if is_target_cube and self.ctx.current_view_mode == "BGRAPH":
                    child.set_alpha(1.0)
                elif self.ctx.current_view_mode == "BGRAPH":
                    child.set_alpha(0.4)
            else:
                if hasattr(child, "_prior_edgecolor"):
                    child.set_edgecolor(child._prior_edgecolor)
                    del child._prior_edgecolor
                if hasattr(child, "_prior_linewidth"):
                    child.set_linewidths(child._prior_linewidth)
                    del child._prior_linewidth
                if hasattr(child, "_original_alpha"):
                    child.set_alpha(child._original_alpha)
                    del child._original_alpha

            txt = getattr(child, "_associated_text", None)
            spider = getattr(child, "_associated_spider", None)

            if txt:
                txt.set_visible(is_target_cube)
                if is_target_cube:
                    c_type = getattr(child, "_zx_type", "Unknown")
                    coord_str = ""
                    if child_node_id is not None and child_node_id in self.ctx.state.bgraph.nodes:
                        c_coord = self.ctx.state.bgraph.nodes[child_node_id].get("coords")
                        coord_str = f"{c_coord}" if c_coord is not None else ""
                    # Now use the display label for presentation
                    display_label = (
                        self._get_display_id(child_node_id)
                        if child_node_id is not None
                        else cube_label
                    )
                    active_entries.append(f"{display_label}: {c_type} @ {coord_str}")

                if spider:
                    spider.set_visible(is_target_cube and self.ctx.current_view_mode == "ZX")
                    spider.set_alpha(
                        0.8 if is_target_cube and self.ctx.current_view_mode == "ZX" else 0.0
                    )

        if hasattr(self, "edge_box"):
            edge_ids = self.ctx.state.curr_edge_ids
            edge_display = [str(e) for e in edge_ids] if edge_ids else []
            base_heading = (
                f"Current Edge:\n{edge_display[0]} -> {edge_display[-1]}"
                if len(edge_display) >= 2
                else f"Current Edge:\n{edge_display[0]}"
                if edge_display
                else "Current Edge:\nNone"
            )
            self._full_edge_text = "{}\n\nActive Labels:\n{}".format(
                base_heading, "\n".join(active_entries) if active_entries else "None"
            )
            self.edge_box.txt.set_text(
                self._full_edge_text if self.ctx.edge_box_expanded else "[+ Edge Info]"
            )

        self.fig.canvas.draw_idle()

    def _get_display_id(self, node_id: int) -> str:
        """Get display ID for a node, showing correlations as '(parent)' suffix.

        For derivative nodes (those in id_correlations), displays "ID (parent)".
        Foundational nodes display only their ID.
        """
        display_id = str(node_id)

        if not self.ctx.state.id_correlations:
            return display_id

        # If this cube is a derivative, show "(parent)" suffix
        if node_id in self.ctx.state.id_correlations:
            parent_id = self.ctx.state.id_correlations[node_id]
            return f"{display_id} ({parent_id})"

        return display_id

    def _render_all_blocks(self):
        """Draw 3D cubes (nodes) geometries."""
        for cube_id in self.ctx.state.bgraph.nodes():
            cube_coords = self.ctx.state.bgraph.nodes[cube_id]["coords"]
            if not cube_coords:
                continue

            zx_block = self.ctx.state.bgraph.nodes[cube_id]["zx_block"]
            display_id = self._get_display_id(cube_id)
            override_cols = None

            if zx_block.zx_type == "Y":
                neigh_id = list(self.ctx.state.bgraph.neighbors(cube_id))[0]
                if self.ctx.state.bgraph.nodes[neigh_id]["coords"][2] == cube_coords[2]:
                    override_cols = self.ctx.state.bgraph.nodes[neigh_id][
                        "zx_block"
                    ].get_face_colors

            if zx_block:
                pre_count = len(self.ax.collections)
                render_block(
                    self.ax,
                    display_id,
                    cube_coords,
                    self.ctx.cube_size,
                    zx_block,
                    in_curr_edge=cube_id in self.ctx.state.curr_edge_ids,
                    msc_stretch=self.ctx.state.msc_blocks,
                    override_cols=override_cols,
                )

                # Mark newly rendered blocks with attributes for transparency toggle
                for i in range(pre_count, len(self.ax.collections)):
                    child = self.ax.collections[i]
                    if not hasattr(child, "_original_alpha"):
                        child._original_alpha = child.get_alpha()
                    if not hasattr(child, "_original_linewidth"):
                        child._original_linewidth = child.get_linewidths()
                    child._node_id = cube_id

    def _render_all_pipes(self):
        """Draw 3D pipe (edges) geometries."""
        for u_id, v_id in self.ctx.state.bgraph.edges():
            u_coords = self.ctx.state.bgraph.edges[(u_id, v_id)]["head_coords"]
            v_coords = self.ctx.state.bgraph.edges[(u_id, v_id)]["tail_coords"]
            pipe_kind = self.ctx.state.bgraph.edges[(u_id, v_id)]["kind"]

            if not (u_coords and v_coords):
                continue

            is_active_wire = (
                u_id in self.ctx.state.curr_edge_ids and v_id in self.ctx.state.curr_edge_ids
            )
            pre_count = len(self.ax.collections)
            render_pipe(self.ax, u_coords, v_coords, pipe_kind, in_curr_edge=is_active_wire)

            for i in range(pre_count, len(self.ax.collections)):
                self.ax.collections[i]._edge_key = (u_id, v_id)

            wire = render_phantom_edge(
                self.ax, u_coords, v_coords, pipe_kind, alpha=0.7, in_curr_edge=is_active_wire
            )
            wire._edge_key = (u_id, v_id)
            wire.set_visible(False)
            self.phantom_edges.append(wire)

        self.ax._all_phantom_edges = self.phantom_edges

    def _render_infinity_paths(self):
        """Draw infinity paths as gray lines extending from cubes outward."""

        self._clear_infinity_paths()

        infinity_paths = getattr(self.ctx.state, "infinity_paths", {})

        if not infinity_paths or not self.ctx.show_infinity_paths:
            return

        if self.ctx.current_view_mode != "BGRAPH":
            return

        line_props = dict(
            color="#808080",  # Gray
            linewidth=2.5,
            picker=False,
            solid_capstyle="round",
        )

        for coord_sequence in infinity_paths.values():
            try:
                prev_coord = coord_sequence[0]
                for next_coord in coord_sequence[1:]:
                    xs = [prev_coord[0], next_coord[0]]
                    ys = [prev_coord[1], next_coord[1]]
                    zs = [prev_coord[2], next_coord[2]]

                    line = self.ax.plot(xs, ys, zs, **line_props)[0]
                    self._infinity_path_lines.append(line)
                    prev_coord = next_coord
            except IndexError as _:
                pass

    def _render_bounds(self):
        """Draw the GraphBounds box as a single transparent voxel."""

        bounds = getattr(self.ctx.state, "bounds", None)
        if not bounds:
            return

        x_max, y_max, z_max = bounds.x, bounds.y, bounds.z

        # Adjust corners by 0.33 to enclose blocks centered on boundaries
        shift_by = 0.33 / 2
        corners = np.array(
            [
                [-shift_by, -shift_by, -shift_by],
                [x_max + shift_by, -shift_by, -shift_by],
                [-shift_by, y_max + shift_by, -shift_by],
                [x_max + shift_by, y_max + shift_by, -shift_by],
                [-shift_by, -shift_by, z_max + shift_by],
                [x_max + shift_by, -shift_by, z_max + shift_by],
                [-shift_by, y_max + shift_by, z_max + shift_by],
                [x_max + shift_by, y_max + shift_by, z_max + shift_by],
            ]
        )

        faces = [
            [0, 1, 3, 2],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 3, 7, 6],
            [0, 2, 6, 4],
            [1, 3, 7, 5],
        ]

        face_verts = [[corners[i] for i in face] for face in faces]
        bounds_collection = Poly3DCollection(
            face_verts,
            alpha=0.15,
            facecolor="#5D5D5D",
            edgecolor="#FF23D7",
            linewidth=3,
            zorder=-1,
        )

        self.ax.add_collection3d(bounds_collection)

    def _clear_infinity_paths(self):
        """Remove previously drawn infinity path lines."""
        for line in self._infinity_path_lines:
            try:
                line.remove()
            except Exception as _:
                print("Unable to clear infinity paths.")
                pass
        self._infinity_path_lines.clear()


##############
# 2D OVERLAY #
##############
class View2D:
    """Encapsulates the secondary 2D (layover) visualisation of the base graph.

    Manages secondary multi-axis layouts for flat mathematical ZX-graph representations.

    AI disclaimer:
        category: Coding partner (see CONTRIBUTING.md for details).
        model/provider: Gemini 3.5 Flash | Lumo v2.0.

    """

    def __init__(self, controller: BlockGraphVisualiser):
        """Initialise 2D View."""
        self.ctx = controller
        self._overlay_axes: dict[str, plt.Axes | None] = {"base_graph": None}
        self._buttons: list[Button] = []
        self._hl_scatters: dict[str, matplotlib.collections.PathCollection | None] = {
            "base_graph": None,
        }
        self._overlay_expanded: bool = True
        self._overlay_height: float = 0.30
        self._pending_highlights: set[str] = set()

    def initialise_panels(self):
        """Allocate split view layout controls below the primary 3D render box."""
        fig = self.ctx.view_3d.fig
        fig._overlay_axes = self._overlay_axes
        fig._buttons = self._buttons

        self._overlay_expanded = True
        overlay_ax = fig.add_axes([0.0, 0.08, 1.0, self._overlay_height])
        self._overlay_axes["base_graph"] = overlay_ax

        ax_btn_base = fig.add_axes([0.0, 0.0, 1.0, 0.08])
        btn_base = Button(ax_btn_base, "HIDE ZX CANVAS", color="#f2f3fb", hovercolor="#b2b2b2")
        self._toggle_btn = btn_base

        def _toggle_button(e):
            self._overlay_expanded = not self._overlay_expanded
            self.toggle_overlay_view("base_graph", self.ctx.state.base_graph, btn_base)

        btn_base.on_clicked(_toggle_button)
        self._buttons.append(btn_base)

        self.render_overlay_graph_panel(
            overlay_ax,
            self.ctx.state.base_graph,
            draw_style=self.ctx.state.overlay_layout_mode,
            active_highlights=set(),
        )

    def toggle_overlay_view(self, overlay_key: str, graph_data: nx.Graph, button: Button):
        """Show or hide overlay based on _overlay_expanded state."""
        fig = self.ctx.view_3d.fig

        if self._overlay_expanded:
            button.label.set_text("HIDE ZX CANVAS")
            button.color = "#f2f3fb"
            button.hovercolor = "#b2b2b2"

            if self._overlay_axes.get(overlay_key):
                self._overlay_axes[overlay_key].remove()

            overlay_ax = fig.add_axes([0.0, 0.08, 1.0, self._overlay_height])
            self._overlay_axes[overlay_key] = overlay_ax
            actual_graph_data = graph_data or self.ctx.state.base_graph
            self.render_overlay_graph_panel(
                overlay_ax,
                actual_graph_data,
                draw_style=self.ctx.state.overlay_layout_mode,
                active_highlights=set(),
            )
        else:
            button.label.set_text("SHOW ZX CANVAS")

            if self._overlay_axes.get(overlay_key):
                if self._hl_scatters.get(overlay_key):
                    try:
                        self._hl_scatters[overlay_key].remove()
                    except (ValueError, KeyError):
                        pass
                self._overlay_axes[overlay_key].remove()
                self._overlay_axes[overlay_key] = None

        fig.canvas.draw_idle()

    def render_overlay_graph_panel(
        self, ax: plt.Axes, graph_data: nx.Graph, draw_style: str, active_highlights: set[str]
    ):
        """Execute layout rendering routines mapping logical elements into localized axes."""
        highlights_to_use = self._pending_highlights or active_highlights

        ids = list(graph_data.nodes())
        types_map = {n: graph_data.nodes[n]["zx_block"].zx_type for n in graph_data.nodes()}
        e_types = {
            (u, v): graph_data.edges[u, v].get("e_type", "HADAMARD") for u, v in graph_data.edges()
        }
        completed_edges = self.ctx.state.completed_edges
        graph_meta = {
            "ids": ids,
            "types": types_map,
            "e_types": e_types,
            "completed_edges": completed_edges,
        }

        twin_trace = {}

        ax.patch.set_facecolor("#f2f3fb")
        ax.patch.set_alpha(0.7)
        for spine in ax.spines.values():
            spine.set_visible(True)
        ax.set_xticks([])
        ax.set_yticks([])

        positions = self._compute_overlay_layout_from_state(ids, types_map, draw_style)
        if not positions:
            return

        ax._spider_positions = positions
        node_ids = list(positions.keys())
        curr_edge_zx_ids = (
            set(self.ctx.state.curr_edge_ids) if self.ctx.state.curr_edge_ids else set()
        )

        self._render_overlay_edges(ax, graph_meta, positions, twin_trace, curr_edge_zx_ids)
        self._render_overlay_nodes(
            ax, node_ids, positions, types_map, highlights_to_use, curr_edge_zx_ids
        )
        self._render_overlay_labels(ax, node_ids, positions, twin_trace)

        ax.set_xlim(
            min(p[0] for p in positions.values()) - 1, max(p[0] for p in positions.values()) + 1
        )
        ax.set_ylim(
            min(p[1] for p in positions.values()) - 1, max(p[1] for p in positions.values()) + 1
        )

    def is_axis_member(self, axis_obj: Any) -> bool:
        """Check if axis belongs to the 2D panel overlay."""
        return axis_obj in self._overlay_axes.values()

    def check_geometry_collisions(self, event) -> dict:
        """Run point-in-polygon calculations across 2D scatter and line layers.

        Priority: Main nodes > Edges > Highlight rings
        """
        result = {"hit": False, "element_type": None, "element_ids": []}

        # Find the MAIN node collection first (has node_ids attribute)
        main_node_collection = None
        for collection in event.inaxes.collections:
            if hasattr(collection, "node_ids"):
                main_node_collection = collection
                break

        # Check main node collection FIRST
        if main_node_collection is not None:
            if hasattr(main_node_collection, "contains"):
                inside, info = main_node_collection.contains(event)
                if inside and info:
                    result["hit"] = True
                    result["element_type"] = "node"
                    indices = info.get("ind", [])
                    if indices is not None and len(indices) > 0:
                        clicked_idx = int(indices[0])
                        if clicked_idx < len(main_node_collection.node_ids):
                            clicked_id = str(main_node_collection.node_ids[clicked_idx])
                            result["element_ids"] = [clicked_id]
                    return result

        # Then check edges
        for line in event.inaxes.lines:
            if hasattr(line, "contains"):
                inside, _ = line.contains(event)
                if inside:
                    result["hit"] = True
                    result["element_type"] = "edge"
                    gid = line.get_gid()
                    if gid and gid.startswith("edge_"):
                        parts = gid.split("_")
                        if len(parts) >= 3:
                            result["element_ids"] = parts[:3]
                    return result

        return result

    def refresh_overlay_highlights(self, target_ids: set[str]):
        """Redraw red halo rings around selected 2D spiders.

        Receives expanded target_ids (foundational + all cubes/twins) from controller.
        Resolves to ZX spider IDs internally for display without modifying the set.
        """
        self._pending_highlights = target_ids.copy()

        for panel_key, ax_obj in self._overlay_axes.items():
            if ax_obj is None:
                continue

            if self._hl_scatters.get(panel_key):
                try:
                    self._hl_scatters[panel_key].remove()
                except (ValueError, KeyError):
                    pass
                self._hl_scatters[panel_key] = None

            positions_map = getattr(ax_obj, "_spider_positions", None)
            if not positions_map:
                ax_obj.figure.canvas.draw_idle()
                continue

            # Resolve target_ids to ZX spider IDs for highlight placement
            resolved_targets = set()
            for tid in target_ids:
                try:
                    tid_int = int(tid)
                    if self.ctx.state.id_correlations and tid_int in self.ctx.state.id_correlations:
                        parent = self.ctx.state.id_correlations[tid_int]
                        if parent != tid_int:
                            resolved_targets.add(str(parent))
                        else:
                            resolved_targets.add(tid)
                    else:
                        resolved_targets.add(tid)
                except ValueError:
                    resolved_targets.add(tid)

            # Match against available spiders
            available_spider_ids = set(positions_map.keys())
            x_hl, y_hl = [], []
            for rid in resolved_targets:
                if rid in available_spider_ids:
                    x_hl.append(positions_map[rid][0])
                    y_hl.append(positions_map[rid][1])
                else:
                    try:
                        rid_int = int(rid)
                        if rid_int in available_spider_ids:
                            x_hl.append(positions_map[rid_int][0])
                            y_hl.append(positions_map[rid_int][1])
                    except ValueError:
                        pass

            if x_hl and y_hl and len(x_hl) == len(y_hl):
                self._hl_scatters[panel_key] = ax_obj.scatter(
                    x_hl,
                    y_hl,
                    s=550,
                    facecolors="none",
                    edgecolors="#FF0000",
                    linewidths=2.5,
                    zorder=5,
                )
                self._hl_scatters[panel_key].set_picker(None)

            ax_obj.figure.canvas.draw_idle()

    def _compute_overlay_layout_from_state(
        self, subgraph_nodes: list[str], types_map: dict[str, str], draw_style: str
    ) -> dict[str, list[float]]:
        """Calculate spatial arrangements using geometric or force-directed layouts."""
        if "nx" in draw_style and self.ctx.state.bgraph:
            layout_ref_g = nx.Graph()
            layout_ref_g.add_nodes_from(subgraph_nodes)
            layout_ref_g.add_edges_from(self.ctx.state.base_graph.edges())

            layout_funcs = {
                "nx-atlas": nx.forceatlas2_layout,
                "nx-kamada_kawai": nx.kamada_kawai_layout,
                "nx-fruchterman_reingold": lambda g: nx.fruchterman_reingold_layout(g, seed=19),
            }
            if draw_style in layout_funcs:
                return layout_funcs[draw_style](layout_ref_g)
            return nx.spring_layout(layout_ref_g, seed=1, iterations=50)

        # ZX mode: geometry is fully determined by the state's (row, qubit) lattice coords.
        positions: dict[str, list[float]] = {}
        missing: list[str] = []

        for spider_id in subgraph_nodes:
            row = self._lookup_lattice_coord(self.ctx.state.rows, spider_id)
            qubit = self._lookup_lattice_coord(self.ctx.state.qubits, spider_id)

            if row is None or qubit is None:
                missing.append(str(spider_id))
                continue

            # Row runs left->right on x; qubit index increases downwards on y.
            positions[spider_id] = [float(row), float(-qubit)]

        if missing:
            print(
                f"[View2D] {len(missing)} spider(s) absent from state.rows/qubits "
                f"and therefore not drawn: {missing}"
            )

        _ = self._find_lattice_collisions(positions)

        return positions

    @staticmethod
    def _lookup_lattice_coord(mapping: dict[Any, int], spider_id: Any) -> int | None:
        """Resolve a spider ID against a state mapping, tolerating str/int key mismatch."""
        for candidate in (spider_id, str(spider_id)):
            if candidate in mapping:
                return mapping[candidate]
        try:
            return mapping.get(int(spider_id))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _find_lattice_collisions(
        positions: dict[str, list[float]],
    ) -> dict[tuple[float, float], list[str]]:
        """Report spiders mapped onto identical coordinates."""
        slots: dict[tuple[float, float], list[str]] = {}
        for spider_id, (x, y) in positions.items():
            slots.setdefault((x, y), []).append(str(spider_id))
        return {slot: ids for slot, ids in slots.items() if len(ids) > 1}

    def _render_overlay_edges(
        self,
        ax: plt.Axes,
        graph_meta: dict[str, Any],
        positions: dict,
        twin_trace: dict,
        curr_edge_zx_ids: set[int],
    ):
        """Draw connecting graph lines with pick-reactive hitboxes."""

        # Resolve derivative cube IDs to foundational ZX spider IDs
        resolved_curr_edges = set(curr_edge_zx_ids)

        if self.ctx.state.id_correlations:
            for eid in curr_edge_zx_ids:
                try:
                    eid_int = int(eid)
                    if eid_int in self.ctx.state.id_correlations:
                        parent = self.ctx.state.id_correlations[eid_int]
                        if parent != eid_int:
                            resolved_curr_edges.add(parent)
                except ValueError:
                    pass

        for (u, v), e_type_entry in graph_meta["e_types"].items():
            if u not in positions or v not in positions:
                continue

            x_coords, y_coords = (
                [positions[u][0], positions[v][0]],
                [positions[u][1], positions[v][1]],
            )
            e_type = e_type_entry if isinstance(e_type_entry, str) else "HADAMARD"
            col = ZXColors.lookup(e_type) if e_type in ZXColors.__members__ else "black"

            ax.plot(x_coords, y_coords, color="none", linewidth=8.0, picker=True, zorder=1)[
                0
            ].set_gid(f"edge_{u}_{v}")

            is_current = u in resolved_curr_edges and v in resolved_curr_edges
            is_completed = (u, v) in graph_meta["completed_edges"] or (v, u) in graph_meta[
                "completed_edges"
            ]

            ax.plot(
                x_coords,
                y_coords,
                color=col,
                alpha=1.0 if is_completed else 0.3,
                linestyle="--" if is_current else "-",
                zorder=1,
            )

    def _render_overlay_nodes(
        self,
        ax: plt.Axes,
        node_ids: list,
        positions: dict,
        types_map: dict,
        active_highlights: set,
        curr_edge_zx_ids: set,
    ):
        """Draw node points and selection overlays."""
        completed_cubes_set = {
            str(n) for n, d in self.ctx.state.bgraph.nodes(data=True) if d.get("coords")
        }

        # Build set of ONLY ZX spider IDs that are completed
        zx_completed_spiders = set()
        if self.ctx.state.id_correlations:
            for cid in completed_cubes_set:
                try:
                    cid_int = int(cid)
                    # Check if this is a derivative cube
                    if cid_int in self.ctx.state.id_correlations:
                        parent = self.ctx.state.id_correlations[cid_int]
                        # Add the ZX spider ID (parent), not the cube ID
                        if parent != cid_int:  # Not a self-reference
                            zx_completed_spiders.add(str(parent))
                        else:
                            # Self-reference - the cube IS the foundational spider
                            zx_completed_spiders.add(cid)
                    else:
                        # Not in correlations - assume it's a foundational spider/cube
                        zx_completed_spiders.add(cid)
                except ValueError:
                    zx_completed_spiders.add(cid)
        else:
            # No correlations - use cube IDs directly as spider IDs
            zx_completed_spiders = completed_cubes_set

        node_colors, edge_colors, line_widths, line_styles, alpha_list = [], [], [], [], []

        for spider_id in node_ids:
            zx_type = types_map.get(spider_id)
            try:
                node_colors.append(ZXColors.lookup(zx_type))
            except KeyError:
                node_colors.append("#FD1818")

            # Check against ZX spider completion set only
            is_completed = str(spider_id) in zx_completed_spiders
            is_current = spider_id in curr_edge_zx_ids or str(spider_id) in curr_edge_zx_ids
            line_widths.append(1.5 if is_completed else 1)
            edge_colors.append("#000000" if is_completed else "#f2f3fb")
            line_styles.append("dashed" if is_current else "solid")
            alpha_list.append(1.0 if is_completed else 0.7)

        x_nodes = [positions[n][0] for n in node_ids]
        y_nodes = [positions[n][1] for n in node_ids]
        nodes_scatter = ax.scatter(
            x_nodes,
            y_nodes,
            c=node_colors,
            edgecolors=edge_colors,
            s=300,
            linewidths=line_widths,
            linestyles=line_styles,
            alpha=alpha_list,
            picker=True,
            zorder=3,
        )
        nodes_scatter.set_gid("overlay_nodes_layer")
        nodes_scatter.node_ids = list(node_ids)

        if self._hl_scatters.get("base_graph"):
            try:
                self._hl_scatters["base_graph"].remove()
            except (ValueError, KeyError):
                pass
            self._hl_scatters["base_graph"] = None

        # Filter active_highlights to only ZX spiders that exist in this overlay
        x_hl, y_hl = [], []
        available_spider_ids = set(positions.keys())
        for n_id in active_highlights:
            if n_id in available_spider_ids:
                x_hl.append(positions[n_id][0])
                y_hl.append(positions[n_id][1])

        if x_hl and y_hl:
            self._hl_scatters["base_graph"] = ax.scatter(
                x_hl, y_hl, s=550, facecolors="none", edgecolors="#FF0000", linewidths=2.5, zorder=5
            )

    def _render_overlay_labels(
        self, ax: plt.Axes, node_ids: list, positions: dict, twin_trace: dict
    ):
        """Annotate node IDs and phase terms."""
        completed_cubes_set = {
            str(n) for n, d in self.ctx.state.bgraph.nodes(data=True) if d.get("coords")
        }

        # Resolve derivative cube IDs to foundational ZX spider IDs
        resolved_completed = set(completed_cubes_set)
        if self.ctx.state.id_correlations:
            for cid in completed_cubes_set:
                try:
                    cid_int = int(cid)
                    if cid_int in self.ctx.state.id_correlations:
                        parent = self.ctx.state.id_correlations[cid_int]
                        if parent != cid_int:
                            resolved_completed.add(str(parent))
                except ValueError:
                    pass

        for n_id in node_ids:
            x, y = positions[n_id]
            label_alpha = 1.0 if str(n_id) in resolved_completed else 0.5

            # ALWAYS show plain ZX spider ID, never "(parent)" suffix
            ax.text(
                x,
                y,
                str(n_id),  # Use raw ZX spider ID
                alpha=label_alpha,
                fontsize=8,
                ha="center",
                va="center",
                zorder=4,
                color="black",
            )

            phase = self.ctx.state.phases.get(n_id, 0)
            if phase != 0:
                try:
                    num, den = phase.numerator, phase.denominator
                    phase_str = f"π/{den}" if num == 1 else f"{num}π/{den}" if den != 1 else "π"
                except Exception:
                    phase_str = f"{phase}"

                ax.text(
                    x,
                    y - 0.25,
                    phase_str,
                    fontsize=8,
                    ha="center",
                    va="top",
                    zorder=4,
                    color="black",
                    weight="bold",
                )


#############
# RENDERERS #
#############
def render_block(
    ax: matplotlib.axes.Axes,
    node_id: int,
    coords: tuple[int, int, int],
    size: list[float],
    zx_block: ZXBlock,
    alpha: float = 1.0,
    edge_col: str = "#000000",
    border_width: float = 0.3,
    in_curr_edge: bool = False,
    msc_stretch: dict[int, int] = {},
    override_cols: tuple | None = None,
) -> Poly3DCollection:
    """Render a regular (non-Hadamard) block.

    This function creates a 3D cube to an existing Matplotlib ax. It takes the position,
    size and other graphical characteristics as parameters, applies specific face colors
    based on the `node_type`, and, if applicable, attaches invisible labels and direction
    quivers for debugging and interaction.

    Args:
        ax: Matplotlib's 3D subplot object.
        node_id: The ID of the node
        coords: The (x, y, z) coordinates of the block.
        size: The (size_x, size_y, size_z) of the block.
        zx_block: The ZX block at the given coordinates.
        alpha: The transparency for the block
        edge_col: The color for the edges of blocks.
        border_width: The width for borders of block.
        in_curr_edge: True if block is part of edge placed when rendering the parent visualisation.
        msc_stretch: A dictionary containing the stretch factors for all MSC blocks in BlockGraph.
        override_cols: Colours to use as override for the block.

    AI disclaimer:
        category: Coding partner (see CONTRIBUTING.md for details).
        model/provider: Gemini, 2.5 Flash | Lumo v2.0.

    """
    # General dimensions
    x, y, z = coords
    size_x, size_y, size_z = size
    if "(" in node_id:
        bgraph_id = int(node_id[node_id.index("(") + 1 : node_id.index(")")])
    else:
        bgraph_id = node_id
    vertices = get_vertices(
        x,
        y,
        z if zx_block.zx_type != "T" else z - msc_stretch[bgraph_id] / 2 + 0.33 / 2,
        size_x,
        size_y,
        size_z if zx_block.zx_type != "T" else msc_stretch[bgraph_id],
        zx_block.zx_type,
    )
    faces = get_faces(vertices)

    # Color as applicable
    cols = zx_block.get_face_colors
    edge_col = "#ffffff" if in_curr_edge else edge_col
    border_width = 0.7 if in_curr_edge else border_width if zx_block.zx_type != "T" else 3

    if cols[0] == ZXColors.Y:
        if override_cols:
            cols = override_cols
            edge_col = ZXColors.Y
            border_width = 3

    face_cols = [cols[2]] * 2 + [cols[1]] * 2 + [cols[0]] * 2
    edge_style = "--" if in_curr_edge else "-"

    # Join into Poly collection
    poly_collection = Poly3DCollection(
        faces,
        facecolors=face_cols,
        linewidths=border_width,
        edgecolors=edge_col,
        linestyle=edge_style,
        alpha=alpha,
        picker=True,
        label=str(node_id),
    )
    poly_collection._associated_text = None
    poly_collection._original_alpha = alpha
    poly_collection._zx_type = zx_block.zx_type
    poly_collection._original_linewidth = border_width

    # Preflight spider as invisible
    spider_dot = render_phantom_spider(ax, coords, zx_block, alpha=0.8, in_curr_edge=in_curr_edge)
    spider_dot.set_visible(False)
    poly_collection._associated_spider = spider_dot

    # Attach labels if node has ID
    if node_id != "TBD":
        txt_obj = ax.text(
            coords[0],
            coords[1],
            coords[2],
            s=str(node_id),
            color="black",
            visible=False,
            fontsize="small",
            weight="bold",
            horizontalalignment="center",
            verticalalignment="center",
            zorder=100,  # Forces the text to render visibly over the transparent block faces
        )
        poly_collection._associated_text = txt_obj

    # Add to plot
    ax.add_collection3d(poly_collection)

    # Return for usage in show/hide toggle features
    return [poly_collection]


def render_pipe(
    ax: matplotlib.axes.Axes,
    u_coords: StandardCoord,
    v_coords: StandardCoord,
    kind: str,
    edge_col: str = "#000000",
    in_curr_edge: bool = False,
    border_width: float = 0.3,
    alpha: float = 1.0,
) -> list[Poly3DCollection]:
    """Add a pipe to the Matplotlib ax.

    This function adds a pipe (regular or hadamard) to an existing Matplotlib ax.
    It takes the position, size and other graphical characteristics as parameters,
    applies specific face colors based on the `node_type`, and, if applicable,
    attaches invisible labels and direction quivers for debugging and interaction.

    Args:
        ax: Matplotlib's 3D subplot object.
        u_coords: (x, y, z) coordinates of the source cube.
        v_coords: (x, y, z) coordinates of the target cube.
        kind: The type of the pipe block (e.g., 'Xh' for Hadamard).
        edge_col: color of the edges for the edge/pipe.
        in_curr_edge: True if block is part of edge placed when rendering the parent visualisation.
        border_width: width for borders of edge.
        alpha: any desired value for alpha (transparency).

    Returns:
        list[Poly3DCollection]: A list containing the Matplotlib artists for the pipe sections.

    AI disclaimer:
        category: Coding partner (see CONTRIBUTING.md for details).
        model/provider: Gemini, 2.5 Flash | Lumo v2.0.

    """

    # Convert positions to np.arrays
    u_coords = np.array(u_coords)
    v_coords = np.array(v_coords)

    # Establish midpoint and pipe length
    midpoint = (u_coords + v_coords) / 2
    original_length = np.linalg.norm(v_coords - u_coords)
    adjusted_length = original_length - 0.33
    artists = []

    # Process pipe
    if adjusted_length > 0:
        orientation = np.argmax(np.abs(v_coords - u_coords))
        size = [0.33, 0.33, 0.33]
        size[orientation] = float(adjusted_length)
        face_cols = ["gray"] * 6
        col = node_hex_map.get(kind.replace("*", "").lower(), ["gray"] * 3)
        face_cols = [col[2]] * 2 + [col[1]] * 2 + [col[0]] * 2

        edge_style = "--" if in_curr_edge else "-"
        border_width = 0.7 if in_curr_edge else border_width
        edge_col = "#ffffff" if in_curr_edge else edge_col

        # Regular pipes
        if "H" not in kind:
            artists = render_pipe_section(
                ax,
                midpoint,
                size,
                face_cols,
                edge_col,
                alpha,
                edge_style=edge_style,
                border_width=border_width,
            )

        # Hadamard pipes
        elif "H" in kind:
            # Break into three sections
            #   2 * coloured ends
            #   1 * middle yellow ring
            if adjusted_length > 0:
                yellow_length = 0.1 * adjusted_length
                colored_length = 0.45 * adjusted_length

                # Skip if internal lengths are invalid
                if colored_length < 0 or yellow_length < 0:
                    return

                size_col = list(size)
                size_yellow = list(size)
                size_col[orientation] = float(colored_length)
                size_yellow[orientation] = float(yellow_length)

                offset1 = np.zeros(3)
                offset3 = np.zeros(3)

                offset1[orientation] = -(yellow_length / 2 + colored_length / 2)
                offset3[orientation] = yellow_length / 2 + colored_length / 2

                centre1 = midpoint + offset1
                centre2 = midpoint
                centre3 = midpoint + offset3

                # Base of hadamard
                face_cols_1 = list(face_cols)

                # Middle yellow ring
                face_cols_yellow = ["yellow"] * 6

                # Far end of the hadamard
                # Note. Keeping track of the correct rotations proved tricky
                # Keep this bit spread out across lines for comprehensibility
                face_cols_2 = ["gray"] * 6
                rotated_kind = rotate_pipe(
                    kind[:3], tuple([0 if i != max(size) else 1 for i in size])
                )
                col = node_hex_map.get(rotated_kind.lower(), ["gray"] * 3)
                face_cols_2[4] = col[0]  # right (+x)
                face_cols_2[5] = col[0]  # left (-x)
                face_cols_2[2] = col[1]  # front (-y)
                face_cols_2[3] = col[1]  # back (+y)
                face_cols_2[0] = col[2]  # bottom (-z)
                face_cols_2[1] = col[2]  # top (+z)

                artists_1 = render_pipe_section(
                    ax,
                    centre1,
                    size_col,
                    face_cols_1,
                    edge_col,
                    alpha,
                    edge_style=edge_style,
                    border_width=border_width,
                )
                artists_2 = render_pipe_section(
                    ax,
                    centre2,
                    size_yellow,
                    face_cols_yellow,
                    edge_col,
                    alpha,
                    edge_style=edge_style,
                    border_width=border_width,
                )
                artists_3 = render_pipe_section(
                    ax,
                    centre3,
                    size_col,
                    face_cols_2,
                    edge_col,
                    alpha,
                    edge_style=edge_style,
                    border_width=border_width,
                )

                artists = artists_1 + artists_2 + artists_3

        # Add tracking metadata
        for collection in artists:
            collection._original_alpha = alpha
            collection._original_linewidth = border_width

        # Return for usage in show/hide toggle features
        return artists


def render_pipe_section(
    ax: matplotlib.axes.Axes,
    centre: NDArray[np.float64],
    size: list[float],
    face_cols: list[str],
    edge_col: str,
    alpha: float | int,
    edge_style: str = "-",
    border_width: float = 0.3,
) -> Poly3DCollection:
    """Render edges/pipes.

    This function takes care of rendering a section of a 3D pipe/edge. It takes the coordinates
    and size of the pipe alongside other visual formatting parameters and calculates all
    geometric objects needed to render it in 3D.

    Args:
        ax: Matplotlib's 3D subplot object.
        centre: The (x, y, z) coordinates of the edge's centre (midpoint between connecting nodes).
        size: The (size_x, size_y, size_z) of the edge/pipe.
        face_cols: The colour pattern for the edge/pipe.
        edge_col: The color of the edges for the edge/pipe.
        alpha: Any desired value for alpha (transparency)
        edge_style: The style of the border.
        border_width: The width for borders of edge.

    AI disclaimer:
        category: Coding partner (see CONTRIBUTING.md for details).
        model/provider: Gemini, 2.5 Flash | Lumo v2.0.

    """

    # Determine centre and size
    x, y, z = centre
    sx, sy, sz = size

    # Determine vertices
    vertices = np.array(
        [
            [x - sx / 2, y - sy / 2, z - sz / 2],
            [x + sx / 2, y - sy / 2, z - sz / 2],
            [x + sx / 2, y + sy / 2, z - sz / 2],
            [x - sx / 2, y + sy / 2, z - sz / 2],
            [x - sx / 2, y - sy / 2, z + sz / 2],
            [x + sx / 2, y - sy / 2, z + sz / 2],
            [x + sx / 2, y + sy / 2, z + sz / 2],
            [x - sx / 2, y + sy / 2, z + sz / 2],
        ]
    )

    # Add faces
    faces = [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [0, 3, 7, 4],
        [1, 2, 6, 5],
    ]
    face_list = [vertices[face] for face in faces]

    # Turn into a collection
    poly_collection = Poly3DCollection(
        face_list,
        facecolors=face_cols,
        edgecolors=edge_col,
        linewidths=border_width,
        linestyle=edge_style,
        alpha=alpha,
    )

    # Add to plot
    ax.add_collection3d(poly_collection)

    return [poly_collection]


def get_vertices(
    x: int,
    y: int,
    z: int,
    size_x: float,
    size_y: float,
    size_z: float,
    zx_type: str | None = None,
) -> Annotated[NDArray[np.float64], Literal[..., 3]]:
    """Calculate the coordinates of the eight vertices of a cuboid.

    This function calculates the exact position of the vertices of a cuboind based on
    a central position and the desired dimensions for the cuboid.

    Args:
        x: x-coordinate of the centre of the cuboid.
        y: y-coordinate of the centre of the cuboid.
        z: z-coordinate of the centre of the cuboid.
        size_x: length of the cuboid along the x-axis.
        size_y: length of the cuboid along the y-axis.
        size_z: length of the cuboid along the z-axis.
        zx_type (optional): The ZX type of the cube being rendered.

    Returns:
        array: array (numpy) of shape (8, 3) where each row represents the (x, y, z) coordinates of a vertex of the cuboid.

    AI disclaimer:
        category: Coding partner (see CONTRIBUTING.md for details).
        model/provider: Gemini, 2.5 Flash | Lumo v2.0.

    """

    half_size_x = size_x / 2
    half_size_y = size_y / 2
    half_size_z = size_z / 2
    return np.array(
        [
            [
                x - (half_size_x if zx_type != "T" else 0),
                y - (half_size_y if zx_type != "T" else 0),
                z - half_size_z,
            ],
            [
                x + (half_size_x if zx_type != "T" else 0),
                y - (half_size_y if zx_type != "T" else 0),
                z - half_size_z,
            ],
            [
                x + (half_size_x if zx_type != "T" else 0),
                y + (half_size_y if zx_type != "T" else 0),
                z - half_size_z,
            ],
            [
                x - (half_size_x if zx_type != "T" else 0),
                y + (half_size_y if zx_type != "T" else 0),
                z - half_size_z,
            ],
            [x - half_size_x, y - half_size_y, z + half_size_z],
            [x + half_size_x, y - half_size_y, z + half_size_z],
            [x + half_size_x, y + half_size_y, z + half_size_z],
            [x - half_size_x, y + half_size_y, z + half_size_z],
        ]
    )


def get_faces(vertices: Annotated[NDArray[np.float64], Literal[..., 3]]):
    """Define the faces of a cuboid based on its vertices.

    This function takes an array of vertices and returns a list that defines the faces of a
    cuboid to render as part of a 3D visualisation.

    Args:
        vertices: array (numpy) of shape (8, 3) where each row represents the (x, y, z) coordinates of a vertex of a cuboid.

    Returns:
        list: list of lists where each inner list represents a face and contains the coords of the vertices for that face.

    AI disclaimer:
        category: Coding partner (see CONTRIBUTING.md for details).
        model/provider: Gemini, 2.5 Flash | Lumo v2.0.

    """

    return [
        [vertices[0], vertices[1], vertices[2], vertices[3]],
        [vertices[4], vertices[5], vertices[6], vertices[7]],
        [vertices[0], vertices[1], vertices[5], vertices[4]],
        [vertices[2], vertices[3], vertices[7], vertices[6]],
        [vertices[1], vertices[2], vertices[6], vertices[5]],
        [vertices[0], vertices[3], vertices[7], vertices[4]],
    ]


def render_phantom_spider(
    ax: matplotlib.axes.Axes,
    coords: tuple[int, int, int],
    zx_block: ZXBlock,
    alpha: float = 0.5,
    in_curr_edge: bool = False,
) -> Any:
    """Render a clean, lightweight 3D scatter dot representing a ZX-calculus spider."""
    x, y, z = coords
    z_center = z - 1.33 if zx_block.zx_type == "T" else z

    # Map the node type to standard ZX colors
    spider_color = zx_block.get_zx_color

    # Apply golden borders if the spider is part of the current active path
    edge_color = "#ffffff" if in_curr_edge else "black"
    edge_width = 1.5 if in_curr_edge else 0.75

    (spider_dot,) = ax.plot(
        [x],
        [y],
        [z_center],
        marker="o",
        markersize=12,  # Fixed pixel/coordinate boundary balance
        color=spider_color,
        alpha=alpha,
        markeredgecolor=edge_color,
        markeredgewidth=edge_width,
        zorder=150,
    )
    return spider_dot


def render_phantom_edge(
    ax: matplotlib.axes.Axes,
    u_coords: tuple[float, float, float],
    v_coords: tuple[float, float, float],
    pipe_kind: str,
    alpha: float = 0.5,
    in_curr_edge: bool = False,
) -> Any:
    """Render a thin, internal wire line through a pipe to represent a logical ZX-calculus edge."""
    # Split the start and end coordinates into separate spatial vectors
    x_coords = [u_coords[0], v_coords[0]]
    y_coords = [u_coords[1], v_coords[1]]
    z_coords = [u_coords[2], v_coords[2]]

    # Color hadamards and current edges appropriately
    if "h" in str(pipe_kind).lower():
        edge_color = "#FFFF00"
        line_style = "--" if in_curr_edge else "-"
    else:
        edge_color = "#ffffff" if in_curr_edge else "#000000"
        line_style = "--" if in_curr_edge else "-"

    # Draw a crisp, lightweight line through the absolute center of the pipe channel
    (phantom_wire,) = ax.plot(
        x_coords,
        y_coords,
        z_coords,
        color=edge_color,
        linewidth=1.2,
        linestyle=line_style,
        alpha=alpha,
        zorder=140,  # Layered cleanly inside the transparent physical pipe walls
    )

    return phantom_wire
