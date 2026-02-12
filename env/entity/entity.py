import os

import numpy as np

from dm_control import composer, mjcf
from dm_control.composer.observation import observable


def load_objects(cfg):
    num_objects = cfg.num_objects
    object_scale = cfg.object_scale

    if cfg.object_type == "block":
        object_class = Block
    elif cfg.object_type == "dexnet":
        object_class = Dexnet
    elif cfg.object_type == "daily":
        object_class = Daily
    else:
        raise Exception("Unknown Object Type!")

    objects = []
    if cfg.mesh_id is not None:
        mesh_ids = [cfg.mesh_id] * num_objects
    else:
        mesh_ids = []
        while len(mesh_ids) != num_objects:
            for i in range(object_class.num_types):
                if len(mesh_ids) == num_objects:
                    break
                mesh_ids.append(i)

    for i, mesh_id in enumerate(mesh_ids):
        name = "object_" + str(i)
        entity = object_class(
            name, scale=object_scale, randomize=False, mesh_id=mesh_id
        )
        objects.append(entity)

    return objects


class ObjectObservables(composer.Observables):
    @composer.observable
    def joint_positions(self):
        all_joints = self._entity.mjcf_model.find_all("joint")
        return observable.MJCFFeature("qpos", all_joints)


class Object(composer.Entity):
    def _build(self, name, scale, object_type, randomize, mesh_id) -> None:
        if randomize:
            self._object_id = np.random.randint(self.num_types)
        else:
            if mesh_id == None:
                raise Exception("not using Random mesh but no ID specified")
            self._object_id = mesh_id

        asset_path = os.path.join(os.path.dirname(os.path.realpath(__file__)))
        object_path = os.path.join(object_type, object_type) + f"_{self._object_id}"
        object_path = os.path.join(object_path, "model.xml")
        xml_path = os.path.join(asset_path, object_path)

        self._mjcf_model = mjcf.from_path(xml_path)
        if name:
            self._mjcf_model.model = name

        # set mesh scale
        meshes = self._mjcf_model.find_all("mesh")
        for mesh in meshes:
            mesh._attributes["scale"].value = [scale, scale, scale]

        # set collision geoms
        self.num_collision_geoms = 0
        for geom in self._mjcf_model.find_all("geom"):
            if geom.dclass.dclass == "collision":
                self.num_collision_geoms += 1

    def _build_observables(self):
        return ObjectObservables(self)

    @property
    def mjcf_model(self):
        return self._mjcf_model


class Block(Object):
    num_types = 7

    def _build(
        self,
        name,
        scale=0.2,
        randomize=True,
        mesh_id=None,
    ):
        self._type = "block"
        super()._build(name, scale, self._type, randomize, mesh_id)


class Dexnet(Object):
    num_types = 5

    def _build(
        self,
        name,
        scale=1.0,
        randomize=True,
        mesh_id=None,
    ):
        self._type = "dexnet"
        super()._build(name, scale, self._type, randomize, mesh_id)


class Daily(Object):
    num_types = 10
    scale_mod = [0.25, 0.6, 1.5, 0.77, 0.77, 1.2, 0.5, 0.85, 0.5, 0.9]

    def _build(
        self,
        name,
        scale=0.77,
        randomize=True,
        mesh_id=None,
    ):
        scale = self.scale_mod[mesh_id]
        self._type = "daily"
        super()._build(name, scale, self._type, randomize, mesh_id)
