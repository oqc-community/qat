# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026 Oxford Quantum Circuits Ltd
import pytest
from compiler_config.config import (
    CompilerConfig,
    ErrorMitigationConfig,
    QuantumResultsFormat,
)
from qiskit_aer.noise import NoiseModel, ReadoutError

from qat import QAT
from qat.backend import FallthroughBackend
from qat.frontend import AutoFrontend
from qat.middleend import CustomMiddleend
from qat.model.loaders.purr import QiskitModelLoader
from qat.model.validators import MismatchingHardwareModelError
from qat.pipelines.legacy.qiskit import (
    LegacyQiskitCompilePipeline,
    LegacyQiskitExecutePipeline,
    LegacyQiskitPipeline,
    PipelineConfig,
    legacy_qiskit8,
)
from qat.pipelines.pipeline import CompilePipeline, ExecutePipeline, Pipeline
from qat.purr.backends.qiskit_simulator import QiskitEngine
from qat.purr.compiler.hardware_models import ErrorMitigation, ReadoutMitigation
from qat.runtime import LegacyRuntime

from tests.unit.utils.qasm_qir import get_qasm2


class TestQiskitPipelines:
    """Tests legacy qiskit pipelines.

    The tests are not extensive, as most of the testing for qiskit engines and builders are
    found in the `purr` package, and any adapted passes are tested by their respective unit
    tests. These tests are just some sanity checks to ensure the pipelines run smoothly.
    """

    def test_build_pipeline(self):
        """Test the build_pipeline method to ensure it constructs the pipeline correctly."""
        model = QiskitModelLoader(qubit_count=8).load()
        pipeline = LegacyQiskitPipeline._build_pipeline(
            config=PipelineConfig(name="legacy_qiskit"),
            model=model,
            target_data=None,
        )
        assert isinstance(pipeline, Pipeline)
        assert pipeline.name == "legacy_qiskit"
        assert pipeline.model == model
        assert isinstance(pipeline.frontend, AutoFrontend)
        assert isinstance(pipeline.middleend, CustomMiddleend)
        assert isinstance(pipeline.backend, FallthroughBackend)
        assert isinstance(pipeline.runtime, LegacyRuntime)
        assert isinstance(pipeline.engine, QiskitEngine)

    def test_build_compile_pipeline(self):
        """Test the build_pipeline method to ensure it constructs the pipeline correctly."""
        model = QiskitModelLoader(qubit_count=8).load()
        pipeline = LegacyQiskitCompilePipeline._build_pipeline(
            config=PipelineConfig(name="legacy_qiskit_compile"),
            model=model,
            target_data=None,
        )
        assert isinstance(pipeline, CompilePipeline)
        assert pipeline.name == "legacy_qiskit_compile"
        assert pipeline.model == model
        assert isinstance(pipeline.frontend, AutoFrontend)
        assert isinstance(pipeline.middleend, CustomMiddleend)
        assert isinstance(pipeline.backend, FallthroughBackend)

    def test_build_execute_pipeline(self):
        """Test the build_pipeline method to ensure it constructs the pipeline correctly."""
        model = QiskitModelLoader(qubit_count=8).load()
        pipeline = LegacyQiskitExecutePipeline._build_pipeline(
            config=PipelineConfig(name="legacy_qiskit_execute"),
            model=model,
            target_data=None,
        )
        assert isinstance(pipeline, ExecutePipeline)
        assert pipeline.name == "legacy_qiskit_execute"
        assert pipeline.model == model
        assert isinstance(pipeline.runtime, LegacyRuntime)
        assert isinstance(pipeline.engine, QiskitEngine)

    def test_ghz_gives_expected_results(self):
        """Basic execution of a QASM file to test the pipeline works as expected."""

        qasm_str = get_qasm2("ghz.qasm")
        results, _ = QAT().run(qasm_str, pipeline=legacy_qiskit8)
        assert len(results) == 1
        assert "b" in results
        assert len(results["b"]) == 2
        assert "0000" in results["b"]
        assert "1111" in results["b"]

    def test_split_json_execution_preserves_readout_and_uses_pipeline_noise(self):
        noise = NoiseModel()
        noise.add_readout_error(ReadoutError([[0, 1], [1, 0]]), [1])
        model = QiskitModelLoader(qubit_count=2, noise_model=noise).load()
        model.calibration_id = "compiled"
        qat = QAT()
        package, _ = qat.compile(
            get_qasm2("split_measure_assign.qasm"),
            CompilerConfig(repeats=5),
            pipeline=LegacyQiskitCompilePipeline(PipelineConfig(name="compile"), model),
            to_json=True,
        )
        assert "QiskitHardwareModel" not in package
        assert "NoiseModel" not in package
        results, _ = qat.execute(
            package,
            pipeline=LegacyQiskitExecutePipeline(PipelineConfig(name="execute"), model),
        )
        assert results == {"a": {"01": 5}, "b": {"00": 5}}

    def test_split_json_execution_rejects_mismatched_calibration(self):
        compile_model = QiskitModelLoader(qubit_count=2).load()
        compile_model.calibration_id = "a"
        execute_model = QiskitModelLoader(qubit_count=2).load()
        execute_model.calibration_id = "b"
        qat = QAT()
        package, _ = qat.compile(
            get_qasm2("basic.qasm"),
            pipeline=LegacyQiskitCompilePipeline(
                PipelineConfig(name="compile"), compile_model
            ),
            to_json=True,
        )
        with pytest.raises(MismatchingHardwareModelError, match="Hardware id 'a'"):
            qat.execute(
                package,
                pipeline=LegacyQiskitExecutePipeline(
                    PipelineConfig(name="execute"), execute_model
                ),
            )

    @pytest.mark.parametrize("to_json", [False, True])
    def test_execution_applies_readout_mitigation(self, to_json):
        model = QiskitModelLoader(qubit_count=2).load()
        identity = {"0|0": 1, "1|0": 0, "1|1": 1, "0|1": 0}
        model.error_mitigation = ErrorMitigation(
            ReadoutMitigation(linear={str(q.index): identity for q in model.qubits})
        )
        config = CompilerConfig(
            repeats=1000,
            results_format=QuantumResultsFormat().binary_count(),
            error_mitigation=ErrorMitigationConfig.LinearMitigation,
        )
        qat = QAT()
        package, _ = qat.compile(
            get_qasm2("basic.qasm"),
            config,
            pipeline=LegacyQiskitCompilePipeline(PipelineConfig(name="compile"), model),
            to_json=to_json,
        )
        results, _ = qat.execute(
            package,
            config,
            pipeline=LegacyQiskitExecutePipeline(PipelineConfig(name="execute"), model),
        )
        shots = sum(results["c"].values())
        assert results["linear_readout_mitigation"] == pytest.approx(
            {key: count / shots for key, count in results["c"].items()}
        )
