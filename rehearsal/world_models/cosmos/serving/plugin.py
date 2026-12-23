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

"""SGLang external-model-package entry point for Cosmos3 world models.

SGLang imports the module named by ``SGLANG_EXTERNAL_MODEL_PACKAGE`` in every
scheduler and GPU-worker process. :class:`~rehearsal.world_models.cosmos.serving.CosmosSGLangEngine`
sets it to this module, whose import registers the Cosmos DiT in SGLang's
``ModelRegistry`` and the pipeline in SGLang's pipeline registry.
"""

from .pipeline import register

register()
