"""
A Lodos plane surface sits where its plane geom does in its body (`lodos.sim.surface_offsets`).

Run: `pytest tests/test_planes.py` (CUDA, seconds).
"""

import mujoco
import numpy as np
import pytest
import warp as wp

from lodos import sim as lsim
from lodos import step as lstep
from lodos.col.sdf import types as sdf_types

pytestmark = pytest.mark.skipif(not wp.get_cuda_device_count(), reason="needs CUDA")

XML = """
<mujoco>
  <option timestep="0.002" cone="elliptic"/>
  <worldbody>
    <body name="shelf" pos="0 0 0.2">
      <geom name="shelf" type="plane" size="1 1 0.1" pos="0 0 0.3"/>
    </body>
    <body name="box" pos="0 0 1.5"><freejoint/>
      <geom name="box" type="box" size="0.5 0.5 0.5" density="100" contype="0" conaffinity="0"/></body>
  </worldbody>
</mujoco>
"""


def test_plane_offset_in_its_body():
    """
    The shipped 1 m cube surface on a plane geom placed 0.3 m up in a body placed 0.2 m up: it rests at
    0.5 m plus its half edge, 1.0 m (it would fall to 0.7 m on a plane at its body's origin).
    """
    assets = pytest.importorskip("viewer.scenes.assets")
    mjm = mujoco.MjModel.from_xml_string(XML)
    surf = lsim.Surfaces(surfaces=[sdf_types.PlaneSurface(), assets.load_surface("cube")], geoms=[0, 1],
                         pairs=[[1, 0]])
    sim = lsim.make_sim(mjm, 1, surfaces=surf)
    for _ in range(1500):
        lstep.fwd_step(sim)
    z = float(sim.drbd.qpos.numpy()[0, 2])
    assert abs(z - 1.0) < 2e-3, z


def test_surface_offsets_only_move_planes():
    """Baked surfaces keep their body's frame: only planes get their geom's pose."""
    mjm = mujoco.MjModel.from_xml_string(XML)
    surf = lsim.Surfaces(surfaces=[sdf_types.PlaneSurface(), object()], geoms=[0, 1], pairs=[])
    off = lsim.surface_offsets(mjm, surf)
    assert np.allclose(off[0], [0, 0, 0.3, 1, 0, 0, 0])  # the plane geom's pose in its body
    assert np.allclose(off[1], [0, 0, 0, 1, 0, 0, 0])
