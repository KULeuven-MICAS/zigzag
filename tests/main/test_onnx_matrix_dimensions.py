import pytest
from onnx import TensorProto, checker, helper

from zigzag.parser.onnx.onnx_model_parser import ONNXModelParser


def parse_matrix_workload(op_type, rows):
    left = helper.make_tensor_value_info("input", TensorProto.FLOAT, [rows, 3])
    right = helper.make_tensor("weights", TensorProto.FLOAT, [3, 2], [1.0] * 6)
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [rows, 2])
    node = helper.make_node(op_type, ["input", "weights"], ["output"], name="projection")
    graph = helper.make_graph([node], "projection_workload", [left], [output], initializer=[right])
    model = helper.make_model(graph)
    checker.check_model(model)
    return ONNXModelParser(model, "zigzag/inputs/mapping/default.yaml").run()


@pytest.mark.parametrize("op_type", ["Gemm", "MatMul"])
def test_matrix_parser_reports_unresolved_row_dimension(op_type):
    with pytest.raises(ValueError, match=rf"{op_type} node 'projection'.*positive static matrix dimensions"):
        parse_matrix_workload(op_type, "batch_size")


@pytest.mark.parametrize("op_type", ["Gemm", "MatMul"])
def test_matrix_parser_preserves_static_work(op_type):
    workload = parse_matrix_workload(op_type, 4)
    assert workload.node_list[0].total_mac_count == 24
