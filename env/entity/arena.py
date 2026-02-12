import os
from dm_control import composer
import numpy as np


# Inherits `Entity`, so can use Entity callbacks e.g. initialize_episode
class Binpicking(composer.Arena):
    def _build(self, cfg):
        # Arena
        xml_path = os.path.join(
            os.path.dirname(os.path.realpath(__file__)), cfg.name + ".xml"
        )
        super()._build(name=cfg.name, xml_path=xml_path)

        self._range_offset = 0.1
        self._object_altitude = 0.15

        pickup_pos = self.mjcf_model.find("site", "pick_up_site").pos
        pickup_size = self.mjcf_model.find("site", "pick_up_site").size
        self.pick_up_range = (
            (
                pickup_pos[0] - pickup_size[0] + self._range_offset,
                pickup_pos[0] + pickup_size[0] - self._range_offset,
            ),
            (
                pickup_pos[1] - pickup_size[1] + self._range_offset,
                pickup_pos[1] + pickup_size[1] - self._range_offset,
            ),
        )

        dropoff_pos = self.mjcf_model.find("site", "drop_off_site").pos
        dropoff_size = self.mjcf_model.find("site", "drop_off_site").size
        self.drop_off_range = (
            (
                dropoff_pos[0] - dropoff_size[0] + self._range_offset,
                dropoff_pos[0] + dropoff_size[0] - self._range_offset,
            ),
            (
                dropoff_pos[1] - dropoff_size[1] + self._range_offset,
                dropoff_pos[1] + dropoff_size[1] - self._range_offset,
            ),
        )

        # Object Spawn sites
        for i in range(cfg.num_objects):
            position = np.zeros(3)
            position[0] = 1.0
            position[1] = i * 0.1
            position[2] = 0.005
            self.mjcf_model.worldbody.add(
                "site", name=f"spawn_{i}", pos=position, euler=np.zeros(3)
            )

    @property
    def mjcf_model(self):
        return self._mjcf_root
