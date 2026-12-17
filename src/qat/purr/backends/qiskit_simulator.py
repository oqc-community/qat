# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Oxford Quantum Circuits Ltd
import base64
import re
from copy import deepcopy
from io import BytesIO
from typing import Self
from warnings import warn

import numpy as np
from compiler_config.config import (
    ErrorMitigationConfig,
    QuantumResultsFormat,
    ResultsFormatting,
)
from qiskit import QiskitError, QuantumCircuit, qpy, transpile
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.passes import CheckGateDirection, CheckMap
from qiskit_aer import AerSimulator
from qiskit_aer.backends.backendconfiguration import AerBackendConfiguration

from qat.core.config.configure import get_config
from qat.purr.backends.echo import (
    Connectivity,
    add_direction_couplings_to_hardware,
    apply_setup_to_hardware,
    generate_connectivity,
)
from qat.purr.compiler.builders import Axis, InstructionBuilder
from qat.purr.compiler.devices import PulseChannel, Qubit
from qat.purr.compiler.error_mitigation.readout_mitigation import get_readout_mitigation
from qat.purr.compiler.execution import InstructionExecutionEngine
from qat.purr.compiler.hardware_models import QuantumHardwareModel
from qat.purr.compiler.instructions import (
    Assign,
    Instruction,
    Return,
    Variable,
    is_generated_name,
)
from qat.purr.compiler.runtime import QuantumRuntime
from qat.purr.utils.logger import get_default_logger

log = get_default_logger()


def get_default_qiskit_hardware(
    qubit_count=20,
    noise_model=None,
    strict_placement=True,
    connectivity: Connectivity | list[tuple[int, int]] | None = None,
) -> "QiskitHardwareModel":
    """Creates a hardware model compatible with the Qiskit simulator.

    If `strict_placement=True`, circuits can only be executed when circuit intructions act
    on adjacent qubits in the coupling map.
    """
    model = QiskitHardwareModel(qubit_count, noise_model)
    model.strict_placement = strict_placement

    if isinstance(connectivity, Connectivity):
        connectivity = generate_connectivity(connectivity, qubit_count)
    connectivity = connectivity or generate_connectivity(Connectivity.Ring, qubit_count)

    model = apply_setup_to_hardware(model, qubit_count, connectivity)
    return add_direction_couplings_to_hardware(model, connectivity)


class QiskitBuilder(InstructionBuilder):
    """Builder around QASM circuits."""

    def __init__(
        self,
        hardware_model: QuantumHardwareModel,
        qubit_count: int,
        instructions: InstructionBuilder = None,
    ):
        super().__init__(hardware_model=hardware_model, instructions=instructions)
        self.circuit = QuantumCircuit(qubit_count, qubit_count)
        self.shot_count = hardware_model.default_repeat_count
        self.bit_count = 0
        self.bit_ordering = {}

    def __copy__(self) -> Self:
        """Copies the full live builder, bypassing :meth:`__getstate__`."""
        result = type(self).__new__(type(self))
        result.__dict__.update(self.__dict__)
        return result

    def __deepcopy__(self, memo: dict[int, object]) -> Self:
        """Deep-copies the full live builder, bypassing :meth:`__getstate__`."""
        result = type(self).__new__(type(self))
        memo[id(self)] = result
        result.__dict__.update(deepcopy(self.__dict__, memo))
        return result

    def __getstate__(self) -> dict:
        """Keeps only what execution needs: the circuit, readout and calibration id.

        The model is dropped, so a restored builder can be executed but adding a gate
        raises :class:`AttributeError`.
        """
        buffer = BytesIO()
        qpy.dump(self.circuit, buffer)
        return vars(self) | {
            "model": None,
            "_entanglement_map": {},
            # Aer executes the circuit; only the classical readout instructions are needed.
            "_instructions": [
                inst for inst in self.instructions if isinstance(inst, Assign | Return)
            ],
            "_calibration_id": self.calibration_id,
            "circuit": base64.b64encode(buffer.getvalue()).decode("ascii"),
        }

    def __setstate__(self, state: dict) -> None:
        """Restores an execute-only builder saved by :meth:`__getstate__`."""
        self.__dict__.update(state)
        self.circuit = qpy.load(BytesIO(base64.b64decode(state["circuit"])))[0]

    @property
    def calibration_id(self) -> str:
        """The model's calibration id, or the stored one if restored from JSON."""
        return self._calibration_id if self.model is None else super().calibration_id

    def measure(self, target: Qubit, *args, **kwargs) -> "InstructionBuilder":
        self.circuit.measure(target.index, self.bit_count)
        # keep track of the ordering of measurements
        if len(args) >= 2:
            self.bit_ordering[args[1]] = self.bit_count
        self.bit_count = self.bit_count + 1
        return self

    def R(self, axis: Axis, target: Qubit | PulseChannel, radii=None):
        qb, _ = self.model.resolve_qb_pulse_channel(target)
        if radii is None:
            radii = np.pi

        if axis == Axis.X:
            self.circuit.rx(radii, qb.index)
        elif axis == Axis.Y:
            self.circuit.ry(radii, qb.index)
        elif axis == Axis.Z:
            self.circuit.rz(radii, qb.index)

        return self

    def Z(self, target: Qubit | PulseChannel, radii=np.pi):
        qb, _ = self.model.resolve_qb_pulse_channel(target)
        self.circuit.rz(radii, qb.index)
        return self

    def X(self, target: Qubit | PulseChannel, radii=np.pi):
        qb, _ = self.model.resolve_qb_pulse_channel(target)
        self.circuit.rx(radii, qb.index)
        return self

    def Y(self, target: Qubit | PulseChannel, radii=np.pi):
        qb, _ = self.model.resolve_qb_pulse_channel(target)
        self.circuit.ry(radii, qb.index)
        return self

    def swap(self, target: Qubit, destination: Qubit):
        self.circuit.swap(target.index, destination.index)
        return self

    def delay(self, target: Qubit | PulseChannel, time: float):
        qb, _ = self.model.resolve_qb_pulse_channel(target)
        self.circuit.delay(time, qb.index)
        return self

    def cR(
        self,
        axis: Axis,
        controllers: Qubit | list[Qubit],
        target: Qubit,
        theta: float,
    ):
        if len(controllers) > 1:
            raise ValueError(
                "Cannot perform generic controlled operation across multiple qubits."
            )

        controllers = controllers[0]

        if axis == Axis.X:
            self.circuit.crx(theta, controllers, target.index)
        elif axis == Axis.Y:
            self.circuit.cry(theta, controllers, target.index)
        elif axis == Axis.Z:
            self.circuit.crz(theta, controllers, target.index)

        return self

    def cnot(self, control: Qubit, target_qubit: Qubit):
        self.circuit.cx(control.index, target_qubit.index)
        return self

    def ccnot(self, cone: Qubit, ctwo: Qubit, target_qubit: Qubit):
        self.circuit.ccx(cone.index, ctwo.index, target_qubit.index)
        return self

    def ECR(self, control: Qubit, target: Qubit):
        self.circuit.ecr(control.index, target.index)
        return self

    def had(self, qubit: Qubit):
        self.circuit.h(qubit.index)
        return self

    def reset(self, qubits: Qubit | list[Qubit]):
        if not isinstance(qubits, list):
            qubits = [qubits]

        for qb in qubits:
            self.circuit.reset(qb.index)

        return self

    def repeat(self, repeat_value: int = None, *args, **kwargs):
        # Compiler config may attempt to pass None
        if repeat_value is not None:
            self.shot_count = repeat_value
        else:
            self.shot_count = self.model.default_repeat_count
        return self

    def clear(self):
        self.circuit.clear()
        self.bit_count = 0
        self.bit_ordering = {}

    def merge_builder(self, other_builder: InstructionBuilder):
        """Overloaded merge_builder Ensure that circuits are copied too As well as the rest
        of the base merging operations."""
        self.circuit.compose(other_builder.circuit, inplace=True)
        self.bit_count = other_builder.bit_count
        self.bit_ordering = other_builder.bit_ordering

        return super().merge_builder(other_builder)


class QiskitHardwareModel(QuantumHardwareModel):
    def __init__(self, qubit_count, noise_model=None, strict_placement=True):
        self.qubit_count = qubit_count
        self.noise_model = noise_model
        self.strict_placement = strict_placement
        super().__init__()

    def create_runtime(self, existing_engine: InstructionExecutionEngine = None):
        # We aren't going to use the engine anyway.
        return QiskitRuntime(existing_engine or self.create_engine())

    def create_builder(self) -> InstructionBuilder:
        return QiskitBuilder(hardware_model=self, qubit_count=self.qubit_count)

    def create_engine(self) -> InstructionExecutionEngine:
        return QiskitEngine(hardware_model=self)


def verify_placement(coupling_map, circuit):
    """Check that the circuit can be directly mapped according to the wire map defined by
    the coupling map.

    Raises if placement cannot happen without swaps
    """

    cmap = CouplingMap(coupling_map)
    checker = CheckMap(cmap)
    checker(circuit)
    if not checker.property_set["is_swap_mapped"]:
        raise RuntimeError(
            f"Cannot achieve placement on set couplings with operation:"
            f" {checker.property_set['check_map_msg']}"
        )

    checker = CheckGateDirection(cmap)
    checker(circuit)
    if not checker.property_set["is_direction_mapped"]:
        warn(
            "Placement would fail on a real QPU with the same topology due to invalid gate "
            "directions. This is currently allowed for the Qiskit simulator, but will be "
            "changed in future versions of QAT.",
            DeprecationWarning,
            stacklevel=2,
        )


class QiskitEngine(InstructionExecutionEngine):
    def __init__(self, hardware_model: QiskitHardwareModel = None):
        super().__init__(hardware_model)

    def run_calibrations(self, qubits_to_calibrate=None):
        pass

    def _run_simulator(self, builder, aer_config, method, coupling_map):
        qasm_sim = AerSimulator(
            aer_config,
            noise_model=self.model.noise_model,
            method=method,
            **get_config().SIMULATION.QISKIT.OPTIONS,
        )
        initial_layout = {qb: i for i, qb in enumerate(builder.circuit.qubits)}
        job = qasm_sim.run(
            transpile(
                builder.circuit,
                initial_layout=initial_layout,
                target=qasm_sim.target,
            ),
            shots=builder.shot_count,
        )
        return job.result()

    def execute(self, builder: QiskitBuilder):
        """Execute a circuit using Qiskit's AerSimulator as a backend. Options for the
        simulator can be provided using qatconfig.SIMULATION.QISKIT.

        For more information, see:
        https://docs.quantum.ibm.com/api/qiskit/0.37/qiskit.providers.aer.AerSimulator
        """
        if not isinstance(builder, QiskitBuilder):
            raise ValueError(
                "Contravariance is not possible with QiskitEngine. "
                "execute input must be a QiskitBuilder"
            )

        coupling_map = None
        if any(self.model.qubit_direction_couplings):
            coupling_map = [
                list(coupling.direction)
                for coupling in self.model.qubit_direction_couplings
            ]

        circuit = builder.circuit
        if self.model.strict_placement:
            verify_placement(coupling_map, circuit)

        # With no coupling map the backend defaults to create couplings for qubit count, which
        # defaults to 30. So we change that.
        aer_config = AerBackendConfiguration.from_dict(
            AerSimulator._DEFAULT_CONFIGURATION
            | {"open_pulse": False, "coupling_map": coupling_map}
        )
        aer_config.n_qubits = self.model.qubit_count

        # AerSimulator can call a range of backends. We allow these to be choosen, along with
        # any relevant arguments.

        qiskitconfig = get_config().SIMULATION.QISKIT
        try:
            # Determine the sequence of backends to try
            method = qiskitconfig.METHOD
            seq = qiskitconfig.FALLBACK_SEQUENCE
            if method in seq:
                seq.remove(method)
            seq.insert(0, method)

            # Run the simulator
            results = {}
            for method in seq:
                results = self._run_simulator(
                    builder,
                    aer_config,
                    method,
                    coupling_map,
                )

                if results.results[0].success:
                    break
                log.warning(f"AerSimulator simulation with method {method} failed.")
            distribution = results.get_counts(circuit)
        except QiskitError as e:
            raise ValueError(f"QiskitError while running Qiskit circuit: {str(e)}")

        # return the measurements in the correct order
        assigns = {}
        returns = []
        for inst in builder.instructions:
            if isinstance(inst, Assign):
                assigns[inst.name] = inst.value
            elif isinstance(inst, Return):
                returns.extend(inst.variables)
        # trim the qiskit returns to the number of measurements and revers the index order
        trimmed = {
            key[-builder.bit_count :][::-1]: value for key, value in distribution.items()
        }
        if len(returns) > 0:
            task_results = {}
            for creg in returns:
                creg_result = {}
                c_indices = [
                    (builder.bit_ordering[ref.name] if isinstance(ref, Variable) else None)
                    for ref in assigns[creg]
                ]
                for key, value in trimmed.items():
                    key_list = list(key)
                    new_key = "".join(
                        [
                            key_list[ind] if isinstance(ind, int) else "0"
                            for ind in c_indices
                        ]
                    )
                    if new_key in creg_result:
                        creg_result[new_key] += value
                    else:
                        creg_result[new_key] = value
                task_results[creg] = creg_result
        else:
            task_results = trimmed

        return (
            (task_results, results.results[0].metadata)
            if qiskitconfig.ENABLE_METADATA
            else task_results
        )

    def optimize(self, instructions: list[Instruction]) -> list[Instruction]:
        log.info("No optimize implemented for QiskitEngine")
        return instructions

    def validate(self, instructions: list[Instruction]):
        pass


cl2qu_index_pattern = re.compile(r"(.*)\[(?P<clbit_index>[0-9]+)\]_(?P<qubit_index>[0-9]+)")


def get_cl2qu_index_mapping(instructions):
    mapping = {}
    for instruction in instructions:
        if not isinstance(instruction, Assign):
            continue
        for value in instruction.value:
            result = cl2qu_index_pattern.match(value.name)
            if result is None:
                raise ValueError(
                    f"Could not extract cl register index from {instruction.output_variable}"
                )
            mapping[result.group("clbit_index")] = int(result.group("qubit_index"))
    return mapping


class QiskitRuntime(QuantumRuntime):
    def _apply_error_mitigation(self, results, instructions, error_mitigation):
        if error_mitigation is None:
            return results

        # TODO: add support for multiple registers
        # TODO: reconsider results length
        if len(results) > 1:
            raise ValueError(
                "Cannot have multiple registers in conjunction with readout error mitigation."
            )

        mapping = get_cl2qu_index_mapping(instructions)

        for mitigator in get_readout_mitigation(error_mitigation):
            new_result = mitigator.apply_error_mitigation(results, mapping, self.model)
            results[mitigator.name] = new_result

        return results  # TODO: new results object

    def execute(
        self,
        builder: QiskitBuilder,
        results_format: ResultsFormatting = None,
        repeats: int = None,
        error_mitigation: ErrorMitigationConfig = None,
    ):
        """Execute a circuit using Qiskit's AerSimulator as a backend. Options for the
        simulator can be provided using qatconfig.SIMULATION.QISKIT.

        For more information, see:
        https://docs.quantum.ibm.com/api/qiskit/0.37/qiskit.providers.aer.AerSimulator
        """
        if not isinstance(builder, QiskitBuilder):
            raise ValueError("Wrong builder type passed to QASM runtime.")
        results = self.engine.execute(builder)

        qiskitconfig = get_config().SIMULATION.QISKIT
        if qiskitconfig.ENABLE_METADATA:
            (results, metadata) = results

        format_flags = (
            results_format.transforms
            if isinstance(results_format, QuantumResultsFormat)
            else results_format
        )
        if format_flags is None or ResultsFormatting.BinaryCount not in format_flags:
            log.warning(
                "The results formatting `BinaryCount` was not found in the formatting "
                "flags. Please note that the Qiskit runtime only currently supports "
                "results returned as a binary count."
            )

        results = self._apply_error_mitigation(
            results, builder.instructions, error_mitigation
        )

        if all(is_generated_name(k) for k in results.keys()):
            if len(results) == 1:
                results = list(results.values())[0]
            else:
                squashed_results = list(results.values())
                if all(isinstance(val, np.ndarray) for val in squashed_results):
                    results = np.array(squashed_results)
                else:
                    results = squashed_results
        return (results, metadata) if qiskitconfig.ENABLE_METADATA else results
