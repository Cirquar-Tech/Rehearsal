# Copyright 2026 Cirquar Technologies
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Timestamp-exact, past-only LeRobot video reads."""

from pathlib import Path

import numpy as np


def read_video_frames(path: Path, *, timestamps: list[float]) -> list[np.ndarray]:
    """Seek and decode only the requested contiguous past frames as native RGB."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        container.seek(
            int(timestamps[0] / float(stream.time_base)), stream=stream, backward=True
        )
        images = []
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError("LeRobot video has no frame timestamps.")
            time = float(frame.pts * stream.time_base)
            target = timestamps[len(images)]
            if time < target - 1e-4:
                continue
            if abs(time - target) > 1e-4:
                raise ValueError(f"LeRobot video frame missing at {target}: {path}")
            images.append(frame.to_ndarray(format="rgb24"))
            if len(images) == len(timestamps):
                return images
    raise ValueError(f"LeRobot source video ended before the anchor: {path}")
