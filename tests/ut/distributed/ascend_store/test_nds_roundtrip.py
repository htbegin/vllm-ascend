#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.e2e.cases.features.kv_pool.nds_roundtrip import generate


@pytest.mark.parametrize("mode", ["baseline", "sync", "async"])
def test_generate_shuts_down_engine(monkeypatch, tmp_path, mode):
    vllm = MagicMock()
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    llm = vllm.LLM.return_value
    llm.generate.return_value = [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[7])])]

    if mode == "baseline":
        generate("model", 1, 1, tmp_path, mode)
        assert (tmp_path / "baseline.json").read_text() == "[7]"
    else:
        (tmp_path / "baseline.json").write_text("[7]")
        llm.reset_prefix_cache.side_effect = RuntimeError("reset failed")
        with pytest.raises(RuntimeError, match="reset failed"):
            generate("model", 1, 1, tmp_path, mode)

    llm.llm_engine.engine_core.shutdown.assert_called_once_with()
