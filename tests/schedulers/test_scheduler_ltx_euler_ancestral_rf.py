# Copyright 2026 The HuggingFace Team. All rights reserved.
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

import torch

from diffusers import LTXEulerAncestralRFScheduler


def test_zero_noise_preserves_ancestral_signal_scaling():
    scheduler = LTXEulerAncestralRFScheduler(eta=1.0, s_noise=0.0)
    scheduler.set_timesteps(sigmas=[0.8, 0.4, 0.0])
    sample = torch.ones(1, 1, 1, 1, 1)
    model_output = torch.full_like(sample, 0.25)

    output = scheduler.step(model_output, scheduler.timesteps[0], sample).prev_sample

    torch.testing.assert_close(output, torch.full_like(sample, 0.6375))
