from pathlib import Path

import pytest
import yaml

from zigzag.api import get_hardware_performance_zigzag
from zigzag.cost_model.cost_model import CostModelEvaluation
from zigzag.mapping.data_movement import DataDirection, DataMoveAttr

PARTIAL_SUM_BITS = 32
FINAL_OUTPUT_BITS = 8
OUTPUTS = 16 * 16

WORKLOAD = [
    {
        "id": 0,
        "name": "gemm",
        "operator_type": "Gemm",
        "equation": "O[m][n]+=I[m][k]*W[k][n]",
        "dimension_relations": [],
        "loop_dims": ["M", "N", "K"],
        "loop_sizes": [16, 16, 16],
        "operand_precision": {"W": 8, "I": 8, "O": PARTIAL_SUM_BITS, "O_final": FINAL_OUTPUT_BITS},
        "operand_source": {"I": 0, "W": 0},
    }
]


def memory(size: int, operands: list[str], cost: float, bandwidth: int) -> dict:
    """A memory with one read-write port of `bandwidth` bits a cycle."""
    allocation = [
        f"{op}, {end}" for op in operands for end in (("fh", "tl", "fl", "th") if op == "O" else ("fh", "tl"))
    ]
    return {
        "size": size,
        "r_cost": cost,
        "w_cost": cost,
        "area": 0,
        "latency": 1,
        "operands": operands,
        "ports": [
            {
                "name": "rw_port_1",
                "type": "read_write",
                "bandwidth_min": 8,
                "bandwidth_max": bandwidth,
                "allocation": allocation,
            }
        ],
        "served_dimensions": ["D1"],
    }


def evaluate(folder: Path, accumulator_words: int, temporal_ordering: list[list]) -> CostModelEvaluation:
    """A Gemm on one multiplier whose partial sums live in an accumulator of `accumulator_words` words under a DRAM."""
    hardware = {
        "name": "single_mac_with_accumulator",
        "memories": {
            "accumulator": memory(accumulator_words * PARTIAL_SUM_BITS, ["O"], 1.0, PARTIAL_SUM_BITS),
            "input_buffer": memory(1_000_000, ["I1", "I2"], 1.0, 64),
            "dram": memory(1_000_000_000, ["I1", "I2", "O"], 10.0, 64),
        },
        "operational_array": {"unit_energy": 1.0, "unit_area": 1.0, "dimensions": ["D1"], "sizes": [1]},
    }
    mapping = [
        {
            "name": "default",
            "spatial_mapping": {"D1": ["M, 1"]},
            "memory_operand_links": {"O": "O", "W": "I2", "I": "I1"},
            "temporal_ordering": temporal_ordering,
        }
    ]
    paths = {}
    for name, content in (("workload", WORKLOAD), ("hardware", hardware), ("mapping", mapping)):
        paths[name] = folder / f"{name}.yaml"
        paths[name].write_text(yaml.safe_dump(content))
    _, _, results = get_hardware_performance_zigzag(
        str(paths["workload"]),
        str(paths["hardware"]),
        str(paths["mapping"]),
        dump_folder=str(folder / "out"),
        pickle_filename=str(folder / "out" / "cmes.pickle"),
    )
    return next(result for result, _ in results[0][1] if isinstance(result, CostModelEvaluation))


@pytest.fixture(scope="module")
def four_outputs_at_a_time(tmp_path_factory: pytest.TempPathFactory) -> CostModelEvaluation:
    """The accumulator holds four outputs while they are summed over K, and hands them to the DRAM once final."""
    folder = tmp_path_factory.mktemp("four_outputs_at_a_time")
    return evaluate(folder, accumulator_words=4, temporal_ordering=[["N", 4], ["K", 16], ["M", 16], ["N", 4]])


def test_a_memory_level_that_accumulates_is_sized_at_the_partial_sum_precision(
    four_outputs_at_a_time: CostModelEvaluation,
):
    cme = four_outputs_at_a_time
    output = cme.layer.output_operand
    assert cme.mapping.psum_flag == [True, False, False]
    assert cme.mapping.data_bit_per_level[output][1] == 4 * PARTIAL_SUM_BITS
    assert cme.mem_utili_individual[output][0] == 1.0
    assert cme.double_buffer_true[output][1] is False


def test_the_final_outputs_leave_that_level_at_the_final_precision(four_outputs_at_a_time: CostModelEvaluation):
    cme = four_outputs_at_a_time
    output = cme.layer.output_operand
    accumulator, dram = cme.mapping.unit_mem_data_movement[output]
    assert cme.mapping.data_precision_dict[output] == [PARTIAL_SUM_BITS, FINAL_OUTPUT_BITS, FINAL_OUTPUT_BITS]
    assert accumulator.get_attribute(DataMoveAttr.DATA_PRECISION).get(DataDirection.RD_OUT_TO_HIGH) == FINAL_OUTPUT_BITS
    assert dram.get_attribute(DataMoveAttr.DATA_PRECISION).get(DataDirection.WR_IN_BY_LOW) == FINAL_OUTPUT_BITS
    assert cme.mapping.data_bit_per_level[output][2] == OUTPUTS * FINAL_OUTPUT_BITS


def test_an_accumulator_that_holds_every_output_offloads_them_once_at_the_final_precision(tmp_path: Path):
    cme = evaluate(tmp_path, accumulator_words=OUTPUTS, temporal_ordering=[["K", 16], ["N", 16], ["M", 16]])
    output = cme.layer.output_operand
    assert cme.mem_utili_individual[output][0] == 1.0
    offload_cycles, _ = cme.data_offloading_cc_per_op[output]["O0_rd_out_to_high"]
    assert offload_cycles == OUTPUTS * FINAL_OUTPUT_BITS // PARTIAL_SUM_BITS
