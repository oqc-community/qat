# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Oxford Quantum Circuits Ltd
"""Experimental pulse-level middleend for the Qblox pipeline.

Wraps :class:`~qat.experimental.dialect.pulse.transforms.pipeline.PulsePipelineManager`
— the pulse-level pass pipeline already implemented in ``qat.experimental`` — as a
:class:`~qat.middleend.base.BaseMiddleend` so it can be slotted into a
:class:`~qat.pipelines.pipeline.CompilePipeline`.

.. warning::

    Experimental. This covers pulse-level passes that run before Q1 lowering. Q1 lowering
    and code generation are handled by the experimental Qblox backend.
"""

from compiler_config.config import CompilerConfig
from xdsl.context import Context
from xdsl.dialects.builtin import ModuleOp

from qat.core.metrics_base import MetricsManager
from qat.core.result_base import ResultManager
from qat.experimental.dialect.pulse.transforms.pipeline import PulsePipelineManager
from qat.experimental.system_data.canonical.schema import CanonicalSystemData
from qat.experimental.system_data.view_provider import ViewProvider
from qat.middleend.base import BaseMiddleend


class PulseLevelMiddleend(BaseMiddleend):
    """Runs the default pulse-level pass pipeline ahead of Q1 lowering.

    :param model: Canonical system data or a shared provider for its views.
    """

    # TODO(COMPILER-1443): Replace with new pipeline infrastructure.

    def __init__(self, model: CanonicalSystemData | ViewProvider) -> None:
        views = ViewProvider.of(model)
        super().__init__(model=views.system_data)
        self._pulse_pipeline = PulsePipelineManager.from_canonical_data(
            views
        ).build_default_pipeline()

    def emit(
        self,
        ir: ModuleOp,
        res_mgr: ResultManager | None = None,
        met_mgr: MetricsManager | None = None,
        compiler_config: CompilerConfig | None = None,
        context: Context | None = None,
        **kwargs,
    ) -> ModuleOp:
        """Apply the pulse-level pass pipeline to *ir* in place.

        :param res_mgr: Collection of analysis results with caching and aggregation
            capabilities, defaults to None.
        :param met_mgr: Stores useful intermediary metrics that are generated during
            compilation, defaults to None.
        :param compiler_config: Compiler settings, defaults to None.
        :param context: xdsl context used to aid pass pipelines.
        :param ir: The pulse-level IR emitted by the frontend.
        :returns: The same :class:`ModuleOp`, mutated by the pass pipeline.
        """
        context = Context() if context is None else context
        self._pulse_pipeline.apply(context, ir)
        return ir
